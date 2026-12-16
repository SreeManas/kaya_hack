"""Reusable asynchronous OpenAI client with bounded concurrency, retries, and budget reservations."""

from __future__ import annotations

import asyncio
import json
import logging
import random
import re
import threading
from collections.abc import Awaitable, Callable, Mapping
from datetime import datetime, timezone
from typing import Any, Generic, Literal, Self, TypeVar

import openai
from openai import AsyncOpenAI
from pydantic import BaseModel, Field, SerializeAsAny, ValidationError, model_validator

from core.models import Contract, Count, NonBlank
from intelligence.config import IntelligenceConfig
from intelligence.schemas import TokenUsage
from intelligence.store import (
    BudgetExceededError,
    BudgetReservation,
    IntelligenceStore,
    PendingReconciliationPayload,
)

logger = logging.getLogger(__name__)

TModel = TypeVar("TModel", bound=BaseModel)

_SECRET_PATTERN = re.compile(r"(?:sk-[A-Za-z0-9_-]{8,}|Bearer\s+[A-Za-z0-9._-]+)")
_RETRYABLE_STATUS_CODES = frozenset({408, 429})


class OpenAIClientError(RuntimeError):
    """Base exception for OpenAI client configuration, transport, and output errors."""


class OpenAIConfigurationError(OpenAIClientError):
    """Invalid or missing client configuration or event-loop/closed lifecycle error."""


class OpenAIAuthenticationError(OpenAIClientError):
    """Non-retryable authentication or permission failure."""


class OpenAIRateLimitError(OpenAIClientError):
    """Rate limit persisted after exhausting configured retry attempts."""

    def __init__(self, message: str, *, attempts: int) -> None:
        super().__init__(message)
        self.attempts = attempts


class OpenAIRetryExhaustedError(OpenAIClientError):
    """Transient provider, connection, or timeout failure after exhausting retries."""

    def __init__(self, message: str, *, attempts: int) -> None:
        super().__init__(message)
        self.attempts = attempts


class OpenAIStructuredOutputError(OpenAIClientError):
    """Structured JSON output was refused, truncated, missing, or failed validation."""


class OpenAIBudgetExceededError(OpenAIClientError):
    """Collection token or cost budget cannot admit another request."""


class OpenAIProviderError(OpenAIClientError):
    """Permanent provider API error or invalid/empty response."""


class OpenAIAccountingError(OpenAIClientError):
    """Critical failure in reservation state transition or usage persistence."""

    def __init__(
        self,
        message: str,
        *,
        result: ChatGenerationResult[Any] | None = None,
        reservation: BudgetReservation,
    ) -> None:
        super().__init__(message)
        self.result = result
        self.reservation = reservation


class ModelPricing(Contract):
    """Explicit per-1M-token USD pricing for a single model."""

    input_cost_per_1m_tokens: float = Field(ge=0.0, allow_inf_nan=False)
    output_cost_per_1m_tokens: float = Field(ge=0.0, allow_inf_nan=False)


class ChatGenerationResult(Contract, Generic[TModel]):
    """Validated text or structured completion response with accurate token/cost metadata."""

    text: str | None = None
    parsed: dict[str, Any] | SerializeAsAny[TModel] | None = None
    model: NonBlank
    prompt_tokens: Count | None = None
    completion_tokens: Count | None = None
    total_tokens: Count | None = None
    estimated_cost_usd: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    usage_known: bool = True
    cost_known: bool = False
    accounting_status: Literal[
        "untracked",
        "provider_started",
        "reconciled",
        "reconciliation_pending",
    ] = "untracked"

    @model_validator(mode="after")
    def validate_usage_fields(self) -> Self:
        if self.usage_known:
            if (
                self.prompt_tokens is None
                or self.completion_tokens is None
                or self.total_tokens is None
            ):
                raise ValueError("Known usage requires prompt_tokens, completion_tokens, and total_tokens")
            if self.cost_known and self.estimated_cost_usd is None:
                raise ValueError("Known cost requires estimated_cost_usd")
            if not self.cost_known and self.estimated_cost_usd is not None:
                raise ValueError("Unknown cost cannot include estimated_cost_usd")
        else:
            if (
                self.prompt_tokens is not None
                or self.completion_tokens is not None
                or self.total_tokens is not None
                or self.estimated_cost_usd is not None
                or self.cost_known
            ):
                raise ValueError("Unknown usage must leave token counts, cost, and cost_known unset")
        return self

    @property
    def usage(self) -> TokenUsage | None:
        """Return TokenUsage when usage is known, or None when provider usage was omitted."""
        if not self.usage_known:
            return None
        assert self.prompt_tokens is not None
        assert self.completion_tokens is not None
        assert self.total_tokens is not None
        return TokenUsage(
            prompt_tokens=self.prompt_tokens,
            completion_tokens=self.completion_tokens,
            total_tokens=self.total_tokens,
            estimated_cost_usd=self.estimated_cost_usd if self.estimated_cost_usd is not None else 0.0,
            model=self.model,
        )


def _redact(text: str, secret: str) -> str:
    redacted = text.replace(secret, "[REDACTED]") if secret else text
    return _SECRET_PATTERN.sub("[REDACTED]", redacted)


def _extract_retry_after(exc: openai.APIStatusError) -> float | None:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if not headers:
        return None
    raw = headers.get("retry-after")
    if raw is None:
        return None
    try:
        seconds = float(raw)
    except (TypeError, ValueError):
        return None
    return seconds if seconds >= 0 else None


class OpenAIClient:
    """Single-event-loop async OpenAI client with semaphore concurrency, retries, and SQLite budgets."""

    def __init__(
        self,
        config: IntelligenceConfig,
        *,
        store: IntelligenceStore | None = None,
        pricing: Mapping[str, ModelPricing] | None = None,
        client: AsyncOpenAI | Any | None = None,
        sleep_fn: Callable[[float], Awaitable[None]] | None = None,
        jitter_fn: Callable[[float, float], float] | None = None,
    ) -> None:
        if config.core.openai_api_key is None:
            raise OpenAIConfigurationError(
                "OPENAI_API_KEY is required to initialize OpenAIClient."
            )
        api_key = config.core.openai_api_key.get_secret_value()
        if not api_key or not api_key.strip():
            raise OpenAIConfigurationError(
                "OPENAI_API_KEY must be nonblank to initialize OpenAIClient."
            )

        self._config = config
        self._store = store
        self._pricing: dict[str, ModelPricing] = dict(pricing or {})
        self._secret = api_key
        self._sleep_fn = sleep_fn or asyncio.sleep
        self._jitter_fn = jitter_fn or random.uniform
        self._lifecycle_lock = threading.Lock()
        self._closed = False
        self._owns_client = client is None

        try:
            running_loop: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None

        self._owner_loop: asyncio.AbstractEventLoop | None = running_loop
        self._semaphore: asyncio.Semaphore | None = (
            asyncio.Semaphore(config.core.openai_max_concurrency)
            if running_loop is not None
            else None
        )

        self._client = (
            client
            if client is not None
            else AsyncOpenAI(
                api_key=api_key,
                timeout=config.core.openai_timeout_seconds,
                max_retries=0,
            )
        )

    def __repr__(self) -> str:
        return (
            f"OpenAIClient(model={self._config.core.openai_model!r}, "
            f"max_concurrency={self._config.core.openai_max_concurrency}, "
            f"max_retries={self._config.llm_max_retries}, closed={self._closed})"
        )

    @property
    def config(self) -> IntelligenceConfig:
        return self._config

    @property
    def closed(self) -> bool:
        return self._closed

    def _ensure_loop_and_semaphore(self) -> asyncio.Semaphore:
        running_loop = asyncio.get_running_loop()
        with self._lifecycle_lock:
            if self._closed:
                raise OpenAIConfigurationError("OpenAIClient has already been closed.")
            if self._owner_loop is None:
                self._owner_loop = running_loop
                self._semaphore = asyncio.Semaphore(self._config.core.openai_max_concurrency)
            elif self._owner_loop is not running_loop:
                raise OpenAIConfigurationError(
                    "OpenAIClient is bound to a different event loop and cannot be reused across event loops."
                )
            assert self._semaphore is not None
            return self._semaphore

    async def __aenter__(self) -> Self:
        self._ensure_loop_and_semaphore()
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Close the owned AsyncOpenAI transport idempotently on the owning event loop."""
        running_loop = asyncio.get_running_loop()
        with self._lifecycle_lock:
            if self._closed:
                return
            if self._owner_loop is not None and self._owner_loop is not running_loop:
                raise OpenAIConfigurationError(
                    "OpenAIClient must be closed on the event loop that owns it."
                )
            self._closed = True

        if self._owns_client and hasattr(self._client, "close"):
            await self._client.close()

    def _resolve_model(self, model: str | None) -> str:
        chosen = model if model is not None else self._config.core.openai_model
        if chosen is None or not chosen.strip():
            raise OpenAIConfigurationError(
                "No model specified and LEDIS_OPENAI_MODEL is not configured."
            )
        return chosen.strip()

    def _lookup_pricing(self, *models: str) -> ModelPricing | None:
        for model_name in models:
            if model_name in self._pricing:
                return self._pricing[model_name]
        return None

    def _reserve_budget(
        self,
        collection_id: str | None,
        operation: str,
        requested_model: str,
        max_output_tokens: int | None,
    ) -> BudgetReservation | None:
        if self._store is None or collection_id is None:
            return None
        # TODO(Sprint B2+): Estimate/reserve input prompt tokens in addition to max_output_tokens
        # before claiming strict total-token budget enforcement.
        rate = self._lookup_pricing(requested_model)
        output_rate = rate.output_cost_per_1m_tokens if rate is not None else None
        ttl_seconds = max(
            60.0,
            (1 + self._config.llm_max_retries)
            * (self._config.core.openai_timeout_seconds + self._config.llm_max_backoff_seconds)
            + 30.0,
        )
        try:
            return self._store.reserve_budget(
                collection_id,
                operation,
                requested_model,
                requested_max_output_tokens=max_output_tokens,
                output_cost_per_1m_tokens=output_rate,
                max_tokens=self._config.max_tokens_per_collection,
                max_cost_usd=self._config.max_cost_usd_per_collection,
                ttl_seconds=ttl_seconds,
            )
        except BudgetExceededError as exc:
            raise OpenAIBudgetExceededError(str(exc)) from exc

    def _mark_provider_started_or_fail(
        self,
        reservation: BudgetReservation | None,
    ) -> BudgetReservation | None:
        if self._store is None or reservation is None:
            return reservation
        try:
            return self._store.mark_reservation_provider_started(
                reservation.reservation_id,
                reservation.collection_id,
            )
        except Exception as exc:
            self._release_reservation_safely(reservation)
            logger.error(
                "Failed to persist provider_started state for collection=%r operation=%r reservation=%s; "
                "aborted prior to SDK call: %s",
                reservation.collection_id,
                reservation.operation,
                reservation.reservation_id,
                _redact(f"{type(exc).__name__}: {exc}", self._secret),
            )
            raise OpenAIAccountingError(
                f"Failed to persist provider_started state for reservation {reservation.reservation_id}; "
                f"provider call was not invoked.",
                result=None,
                reservation=reservation,
            ) from exc

    def _record_provider_rejected_safely(
        self,
        reservation: BudgetReservation | None,
        *,
        status_code: int,
    ) -> None:
        if self._store is None or reservation is None:
            return
        try:
            self._store.mark_reservation_provider_rejected(
                reservation.reservation_id,
                reservation.collection_id,
                status_code=status_code,
            )
        except Exception as exc:
            logger.warning(
                "Failed to record 4xx provider rejection (status=%s) for reservation %s: %s",
                status_code,
                reservation.reservation_id,
                _redact(f"{type(exc).__name__}: {exc}", self._secret),
            )

    def _record_uncertain_outcome(
        self,
        reservation: BudgetReservation | None,
        requested_model: str,
        *,
        outcome_kind: Literal["uncertain_transport", "cancelled_in_flight"],
    ) -> None:
        if self._store is None or reservation is None:
            return
        payload = PendingReconciliationPayload(
            model=requested_model,
            operation=reservation.operation,
            prompt_tokens=None,
            completion_tokens=None,
            total_tokens=None,
            usage_known=False,
            estimated_cost_usd=None,
            cost_known=False,
            outcome_kind=outcome_kind,
            recorded_at=datetime.now(timezone.utc).isoformat(),
        )
        try:
            self._store.mark_reservation_pending(
                reservation.reservation_id,
                reservation.collection_id,
                payload,
            )
        except Exception as exc:
            logger.error(
                "Failed to mark %s reservation %s pending for collection=%r; "
                "leaving reservation in provider_started state: %s",
                outcome_kind,
                reservation.reservation_id,
                reservation.collection_id,
                _redact(f"{type(exc).__name__}: {exc}", self._secret),
            )

    def _handle_confirmed_4xx_or_uncertain(
        self,
        reservation: BudgetReservation | None,
        exc: Exception,
        *,
        requested_model: str,
    ) -> None:
        status_code = getattr(exc, "status_code", None)
        if isinstance(status_code, int) and 400 <= status_code < 500 and status_code != 408:
            self._record_provider_rejected_safely(reservation, status_code=status_code)
        else:
            self._record_uncertain_outcome(
                reservation,
                requested_model,
                outcome_kind="uncertain_transport",
            )

    def _extract_usage_details(
        self,
        completion: Any,
        *,
        requested_model: str,
    ) -> tuple[str, int | None, int | None, int | None, float | None, bool, bool]:
        model_used_raw = getattr(completion, "model", None)
        model_used = (
            model_used_raw.strip()
            if isinstance(model_used_raw, str) and model_used_raw.strip()
            else requested_model
        )
        usage_obj = getattr(completion, "usage", None)
        raw_prompt = getattr(usage_obj, "prompt_tokens", None) if usage_obj is not None else None
        raw_completion = getattr(usage_obj, "completion_tokens", None) if usage_obj is not None else None

        if usage_obj is None or raw_prompt is None or raw_completion is None:
            return model_used, None, None, None, None, False, False

        prompt_tokens = int(raw_prompt)
        completion_tokens = int(raw_completion)
        raw_total = getattr(usage_obj, "total_tokens", None)
        total_tokens = int(raw_total) if raw_total is not None else prompt_tokens + completion_tokens
        estimated_cost, cost_known = self._compute_cost(
            model_used,
            requested_model,
            prompt_tokens,
            completion_tokens,
        )
        return (
            model_used,
            prompt_tokens,
            completion_tokens,
            total_tokens,
            estimated_cost,
            True,
            cost_known,
        )

    def _reconcile_parse_failure_safely(
        self,
        reservation: BudgetReservation | None,
        completion: Any | None,
        *,
        requested_model: str,
    ) -> None:
        if self._store is None or reservation is None:
            return
        if completion is not None:
            (
                model_used,
                prompt_tokens,
                completion_tokens,
                total_tokens,
                estimated_cost,
                usage_known,
                cost_known,
            ) = self._extract_usage_details(completion, requested_model=requested_model)
        else:
            model_used = requested_model
            prompt_tokens = None
            completion_tokens = None
            total_tokens = None
            estimated_cost = None
            usage_known = False
            cost_known = False

        try:
            self._store.reconcile_reservation(
                reservation.reservation_id,
                reservation.collection_id,
                reservation.operation,
                model_used,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                estimated_cost_usd=estimated_cost,
                usage_known=usage_known,
                cost_known=cost_known,
            )
        except Exception as reconcile_exc:
            logger.warning(
                "Failed to reconcile parse-failed completion for reservation %s: %s",
                reservation.reservation_id,
                _redact(f"{type(reconcile_exc).__name__}: {reconcile_exc}", self._secret),
            )
            payload = PendingReconciliationPayload(
                model=model_used,
                operation=reservation.operation,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                usage_known=usage_known,
                estimated_cost_usd=estimated_cost,
                cost_known=cost_known,
                outcome_kind="completed",
                recorded_at=datetime.now(timezone.utc).isoformat(),
            )
            try:
                self._store.mark_reservation_pending(
                    reservation.reservation_id,
                    reservation.collection_id,
                    payload,
                )
            except Exception as pending_exc:
                logger.error(
                    "CRITICAL: Failed to persist pending state after parse failure for reservation %s; "
                    "leaving provider_started intact: %s",
                    reservation.reservation_id,
                    _redact(f"{type(pending_exc).__name__}: {pending_exc}", self._secret),
                )

    def _reconcile_reservation_safely(
        self,
        reservation: BudgetReservation | None,
        result: ChatGenerationResult[Any],
    ) -> ChatGenerationResult[Any]:
        if self._store is None or reservation is None:
            return result
        try:
            self._store.reconcile_reservation(
                reservation.reservation_id,
                reservation.collection_id,
                reservation.operation,
                result.model,
                prompt_tokens=result.prompt_tokens,
                completion_tokens=result.completion_tokens,
                estimated_cost_usd=result.estimated_cost_usd,
                usage_known=result.usage_known,
                cost_known=result.cost_known,
            )
            return result.model_copy(update={"accounting_status": "reconciled"})
        except Exception as reconcile_exc:
            logger.warning(
                "Failed to reconcile API usage for collection=%r operation=%r reservation=%s: %s",
                reservation.collection_id,
                reservation.operation,
                reservation.reservation_id,
                _redact(f"{type(reconcile_exc).__name__}: {reconcile_exc}", self._secret),
            )
            pending_payload = PendingReconciliationPayload(
                model=result.model,
                operation=reservation.operation,
                prompt_tokens=result.prompt_tokens,
                completion_tokens=result.completion_tokens,
                total_tokens=result.total_tokens,
                usage_known=result.usage_known,
                estimated_cost_usd=result.estimated_cost_usd,
                cost_known=result.cost_known,
                outcome_kind="completed",
                recorded_at=datetime.now(timezone.utc).isoformat(),
            )
            try:
                self._store.mark_reservation_pending(
                    reservation.reservation_id,
                    reservation.collection_id,
                    pending_payload,
                )
                return result.model_copy(update={"accounting_status": "reconciliation_pending"})
            except Exception as pending_exc:
                # Never release a provider-started reservation after a completed provider call.
                logger.error(
                    "CRITICAL: Failed both reconciliation and pending-state persistence for "
                    "collection=%r operation=%r reservation=%s model=%r usage_known=%s "
                    "prompt_tokens=%s completion_tokens=%s: %s",
                    reservation.collection_id,
                    reservation.operation,
                    reservation.reservation_id,
                    result.model,
                    result.usage_known,
                    result.prompt_tokens,
                    result.completion_tokens,
                    _redact(f"{type(pending_exc).__name__}: {pending_exc}", self._secret),
                )
                raise OpenAIAccountingError(
                    f"Provider call succeeded for reservation {reservation.reservation_id}, "
                    f"but both usage reconciliation and pending-state persistence failed.",
                    result=result.model_copy(update={"accounting_status": "provider_started"}),
                    reservation=reservation,
                ) from pending_exc

    def _release_reservation_safely(self, reservation: BudgetReservation | None) -> None:
        if self._store is None or reservation is None:
            return
        try:
            self._store.release_reservation(reservation.reservation_id, reservation.collection_id)
        except Exception as exc:
            logger.warning(
                "Failed to release API budget reservation for collection=%r operation=%r: %s",
                reservation.collection_id,
                reservation.operation,
                _redact(f"{type(exc).__name__}: {exc}", self._secret),
            )

    def _compute_cost(
        self,
        model_used: str,
        requested_model: str,
        prompt_tokens: int,
        completion_tokens: int,
    ) -> tuple[float | None, bool]:
        rate = self._lookup_pricing(model_used, requested_model)
        if rate is None:
            return None, False
        cost = (
            prompt_tokens * rate.input_cost_per_1m_tokens
            + completion_tokens * rate.output_cost_per_1m_tokens
        ) / 1_000_000.0
        return cost, True

    def _compute_delay(self, attempt_index: int, exc: Exception) -> float:
        base = self._config.llm_base_backoff_seconds
        cap = self._config.llm_max_backoff_seconds
        exponential = min(cap, base * (2**attempt_index))
        jitter = float(self._jitter_fn(0.5, 1.0))
        jitter = max(0.0, min(1.0, jitter))
        delay = exponential * jitter
        if isinstance(exc, openai.APIStatusError):
            retry_after = _extract_retry_after(exc)
            if retry_after is not None:
                delay = max(delay, min(cap, retry_after))
        return min(cap, delay)

    async def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        model: str | None = None,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
        response_schema: type[TModel] | None = None,
        json_object: bool = False,
        collection_id: str | None = None,
        operation: str = "chat_completion",
        metadata: Mapping[str, str] | None = None,
    ) -> ChatGenerationResult[Any]:
        """Execute a bounded, retried async chat completion with reservation-backed budgets."""
        semaphore = self._ensure_loop_and_semaphore()
        if not isinstance(system_prompt, str) or not system_prompt.strip():
            raise OpenAIConfigurationError("system_prompt must be a nonblank string.")
        if not isinstance(user_prompt, str) or not user_prompt.strip():
            raise OpenAIConfigurationError("user_prompt must be a nonblank string.")
        if not isinstance(operation, str) or not operation.strip():
            raise OpenAIConfigurationError("operation must be a nonblank string.")
        if collection_id is not None and (not isinstance(collection_id, str) or not collection_id.strip()):
            raise OpenAIConfigurationError("collection_id must be nonblank when provided.")
        if max_output_tokens is not None and (type(max_output_tokens) is not int or max_output_tokens < 1):
            raise OpenAIConfigurationError("max_output_tokens must be a positive integer.")
        if response_schema is not None and json_object:
            raise OpenAIConfigurationError("Specify either response_schema or json_object, not both.")
        if response_schema is not None and not (
            isinstance(response_schema, type) and issubclass(response_schema, BaseModel)
        ):
            raise OpenAIConfigurationError("response_schema must be a Pydantic BaseModel subclass.")

        resolved_model = self._resolve_model(model)

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        kwargs: dict[str, Any] = {
            "model": resolved_model,
            "messages": messages,
            "timeout": self._config.core.openai_timeout_seconds,
        }
        if temperature is not None:
            kwargs["temperature"] = temperature
        if max_output_tokens is not None:
            kwargs["max_completion_tokens"] = max_output_tokens
        if metadata is not None:
            kwargs["metadata"] = {str(k): str(v) for k, v in metadata.items()}

        max_attempts = 1 + self._config.llm_max_retries
        completion: Any = None
        winning_reservation: BudgetReservation | None = None

        for attempt in range(max_attempts):
            attempt_reservation = self._reserve_budget(
                collection_id,
                operation,
                resolved_model,
                max_output_tokens,
            )
            provider_started = False
            try:
                async with semaphore:
                    if self._closed:
                        raise OpenAIConfigurationError("OpenAIClient has been closed.")
                    attempt_reservation = self._mark_provider_started_or_fail(attempt_reservation)
                    provider_started = True
                    if response_schema is not None:
                        completion = await self._client.chat.completions.parse(
                            response_format=response_schema,
                            **kwargs,
                        )
                    elif json_object:
                        completion = await self._client.chat.completions.create(
                            response_format={"type": "json_object"},
                            **kwargs,
                        )
                    else:
                        completion = await self._client.chat.completions.create(**kwargs)
                winning_reservation = attempt_reservation
                break
            except asyncio.CancelledError:
                if provider_started:
                    self._record_uncertain_outcome(
                        attempt_reservation,
                        resolved_model,
                        outcome_kind="cancelled_in_flight",
                    )
                else:
                    self._release_reservation_safely(attempt_reservation)
                raise
            except OpenAIClientError as exc:
                if not provider_started and not isinstance(exc, OpenAIAccountingError):
                    self._release_reservation_safely(attempt_reservation)
                elif provider_started:
                    self._record_uncertain_outcome(
                        attempt_reservation,
                        resolved_model,
                        outcome_kind="uncertain_transport",
                    )
                raise
            except (openai.AuthenticationError, openai.PermissionDeniedError) as exc:
                if provider_started:
                    self._handle_confirmed_4xx_or_uncertain(
                        attempt_reservation,
                        exc,
                        requested_model=resolved_model,
                    )
                else:
                    self._release_reservation_safely(attempt_reservation)
                msg = _redact(f"{type(exc).__name__}: {exc}", self._secret)
                raise OpenAIAuthenticationError(f"OpenAI authentication failed: {msg}") from exc
            except (
                openai.LengthFinishReasonError,
                openai.ContentFilterFinishReasonError,
                openai.APIResponseValidationError,
            ) as exc:
                parse_completion = getattr(exc, "completion", None)
                self._reconcile_parse_failure_safely(
                    attempt_reservation,
                    parse_completion,
                    requested_model=resolved_model,
                )
                msg = _redact(f"{type(exc).__name__}: {exc}", self._secret)
                raise OpenAIStructuredOutputError(f"Invalid structured output from OpenAI: {msg}") from exc
            except (
                openai.BadRequestError,
                openai.NotFoundError,
                openai.UnprocessableEntityError,
                openai.ConflictError,
            ) as exc:
                if provider_started:
                    self._handle_confirmed_4xx_or_uncertain(
                        attempt_reservation,
                        exc,
                        requested_model=resolved_model,
                    )
                else:
                    self._release_reservation_safely(attempt_reservation)
                msg = _redact(f"{type(exc).__name__}: {exc}", self._secret)
                raise OpenAIProviderError(f"Non-retryable OpenAI request error: {msg}") from exc
            except openai.RateLimitError as exc:
                if provider_started:
                    self._handle_confirmed_4xx_or_uncertain(
                        attempt_reservation,
                        exc,
                        requested_model=resolved_model,
                    )
                else:
                    self._release_reservation_safely(attempt_reservation)
                msg = _redact(f"{type(exc).__name__}: {exc}", self._secret)
                if attempt + 1 >= max_attempts:
                    raise OpenAIRateLimitError(
                        f"OpenAI rate limit exhausted after {max_attempts} attempt(s): {msg}",
                        attempts=max_attempts,
                    ) from exc
                delay = self._compute_delay(attempt, exc)
                logger.warning(
                    "OpenAI rate limited (attempt %d/%d); retrying in %.2fs",
                    attempt + 1,
                    max_attempts,
                    delay,
                )
                await self._sleep_fn(delay)
            except (
                openai.APITimeoutError,
                openai.APIConnectionError,
                openai.InternalServerError,
                TimeoutError,
            ) as exc:
                if provider_started:
                    self._record_uncertain_outcome(
                        attempt_reservation,
                        resolved_model,
                        outcome_kind="uncertain_transport",
                    )
                else:
                    self._release_reservation_safely(attempt_reservation)
                msg = _redact(f"{type(exc).__name__}: {exc}", self._secret)
                if attempt + 1 >= max_attempts:
                    raise OpenAIRetryExhaustedError(
                        f"OpenAI transient failure exhausted after {max_attempts} attempt(s): {msg}",
                        attempts=max_attempts,
                    ) from exc
                delay = self._compute_delay(attempt, exc)
                logger.warning(
                    "OpenAI transient error (%s, attempt %d/%d); retrying in %.2fs",
                    type(exc).__name__,
                    attempt + 1,
                    max_attempts,
                    delay,
                )
                await self._sleep_fn(delay)
            except openai.APIStatusError as exc:
                status_code = getattr(exc, "status_code", 0) or 0
                if provider_started:
                    self._handle_confirmed_4xx_or_uncertain(
                        attempt_reservation,
                        exc,
                        requested_model=resolved_model,
                    )
                else:
                    self._release_reservation_safely(attempt_reservation)
                msg = _redact(f"{type(exc).__name__}: {exc}", self._secret)
                if status_code not in _RETRYABLE_STATUS_CODES and status_code < 500:
                    raise OpenAIProviderError(f"OpenAI API error (status {status_code}): {msg}") from exc
                if attempt + 1 >= max_attempts:
                    if status_code == 429:
                        raise OpenAIRateLimitError(
                            f"OpenAI rate limit exhausted after {max_attempts} attempt(s): {msg}",
                            attempts=max_attempts,
                        ) from exc
                    raise OpenAIRetryExhaustedError(
                        f"OpenAI status {status_code} exhausted after {max_attempts} attempt(s): {msg}",
                        attempts=max_attempts,
                    ) from exc
                delay = self._compute_delay(attempt, exc)
                logger.warning(
                    "OpenAI status %s (attempt %d/%d); retrying in %.2fs",
                    status_code,
                    attempt + 1,
                    max_attempts,
                    delay,
                )
                await self._sleep_fn(delay)
            except openai.OpenAIError as exc:
                if provider_started:
                    self._record_uncertain_outcome(
                        attempt_reservation,
                        resolved_model,
                        outcome_kind="uncertain_transport",
                    )
                else:
                    self._release_reservation_safely(attempt_reservation)
                msg = _redact(f"{type(exc).__name__}: {exc}", self._secret)
                raise OpenAIProviderError(f"OpenAI SDK error: {msg}") from exc

        try:
            result = self._parse_completion(
                completion,
                requested_model=resolved_model,
                response_schema=response_schema,
                json_object=json_object,
            )
        except Exception:
            self._reconcile_parse_failure_safely(
                winning_reservation,
                completion,
                requested_model=resolved_model,
            )
            raise

        return self._reconcile_reservation_safely(winning_reservation, result)

    def _parse_completion(
        self,
        completion: Any,
        *,
        requested_model: str,
        response_schema: type[TModel] | None,
        json_object: bool,
    ) -> ChatGenerationResult[Any]:
        choices = getattr(completion, "choices", None)
        if not choices:
            if response_schema is not None or json_object:
                raise OpenAIStructuredOutputError("OpenAI response contained no completion choices.")
            raise OpenAIProviderError("OpenAI response contained no completion choices.")

        choice = choices[0]
        finish_reason = getattr(choice, "finish_reason", None)
        message = getattr(choice, "message", None)
        if message is None:
            if response_schema is not None or json_object:
                raise OpenAIStructuredOutputError("OpenAI completion choice contained no message.")
            raise OpenAIProviderError("OpenAI completion choice contained no message.")

        refusal = getattr(message, "refusal", None)
        if refusal:
            raise OpenAIStructuredOutputError(f"Model refused request: {_redact(str(refusal), self._secret)}")

        if finish_reason == "content_filter":
            if response_schema is not None or json_object:
                raise OpenAIStructuredOutputError("Structured completion stopped by content filter.")
            raise OpenAIProviderError("Completion stopped by content filter.")

        raw_content = getattr(message, "content", None)
        parsed_payload: Any = None

        if response_schema is not None:
            if finish_reason == "length":
                raise OpenAIStructuredOutputError("Structured completion truncated before finishing.")
            sdk_parsed = getattr(message, "parsed", None)
            if sdk_parsed is not None:
                if isinstance(sdk_parsed, response_schema):
                    parsed_payload = sdk_parsed
                else:
                    try:
                        parsed_payload = response_schema.model_validate(sdk_parsed)
                    except ValidationError as exc:
                        raise OpenAIStructuredOutputError(
                            f"Structured output failed schema validation: {exc}"
                        ) from exc
            elif isinstance(raw_content, str) and raw_content.strip():
                try:
                    parsed_payload = response_schema.model_validate_json(raw_content)
                except ValidationError as exc:
                    raise OpenAIStructuredOutputError(
                        f"Malformed JSON or schema mismatch in structured output: {exc}"
                    ) from exc
            else:
                raise OpenAIStructuredOutputError("Structured completion returned empty content.")
        elif json_object:
            if finish_reason == "length":
                raise OpenAIStructuredOutputError("JSON completion truncated before finishing.")
            if not isinstance(raw_content, str) or not raw_content.strip():
                raise OpenAIStructuredOutputError("JSON completion returned empty content.")
            try:
                decoded = json.loads(raw_content)
            except json.JSONDecodeError as exc:
                raise OpenAIStructuredOutputError(f"Malformed JSON output: {exc}") from exc
            if not isinstance(decoded, dict):
                raise OpenAIStructuredOutputError("JSON object response must decode to a JSON object.")
            parsed_payload = decoded
        else:
            if not isinstance(raw_content, str) or not raw_content.strip():
                raise OpenAIProviderError("Completion returned empty text content.")

        (
            model_used,
            prompt_tokens,
            completion_tokens,
            total_tokens,
            estimated_cost,
            usage_known,
            cost_known,
        ) = self._extract_usage_details(completion, requested_model=requested_model)

        if not usage_known:
            logger.warning("OpenAI completion omitted usage metadata; marking usage_known=False.")

        return ChatGenerationResult(
            text=raw_content,
            parsed=parsed_payload,
            model=model_used,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            estimated_cost_usd=estimated_cost,
            usage_known=usage_known,
            cost_known=cost_known,
        )
