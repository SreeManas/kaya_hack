"""Reusable asynchronous OpenAI client with bounded concurrency, retries, and usage accounting."""

from __future__ import annotations

import asyncio
import json
import logging
import random
import re
from collections.abc import Awaitable, Callable, Mapping
from typing import Any, Generic, Self, TypeVar

import openai
from openai import AsyncOpenAI
from pydantic import BaseModel, Field, SerializeAsAny, ValidationError

from core.models import Contract, Count, NonBlank
from intelligence.config import IntelligenceConfig
from intelligence.schemas import TokenUsage
from intelligence.store import IntelligenceStore

logger = logging.getLogger(__name__)

TModel = TypeVar("TModel", bound=BaseModel)

_SECRET_PATTERN = re.compile(r"(?:sk-[A-Za-z0-9_-]{8,}|Bearer\s+[A-Za-z0-9._-]+)")
_RETRYABLE_STATUS_CODES = frozenset({408, 429})


class OpenAIClientError(RuntimeError):
    """Base exception for OpenAI client configuration, transport, and output errors."""


class OpenAIConfigurationError(OpenAIClientError):
    """Invalid or missing client configuration or closed client lifecycle error."""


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
    """Pre-flight collection token or cost budget has already been reached."""


class OpenAIProviderError(OpenAIClientError):
    """Permanent provider API error or invalid/empty response."""


class ModelPricing(Contract):
    """Explicit per-1M-token USD pricing for a single model."""

    input_cost_per_1m_tokens: float = Field(ge=0.0, allow_inf_nan=False)
    output_cost_per_1m_tokens: float = Field(ge=0.0, allow_inf_nan=False)


class ChatGenerationResult(Contract, Generic[TModel]):
    """Validated text or structured completion response with token/cost accounting."""

    text: str | None = None
    parsed: dict[str, Any] | SerializeAsAny[TModel] | None = None
    model: NonBlank
    prompt_tokens: Count
    completion_tokens: Count
    total_tokens: Count
    estimated_cost_usd: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    cost_known: bool = False

    @property
    def usage(self) -> TokenUsage:
        """Return a TokenUsage contract for persistence in IntelligenceStore."""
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
    """Bounded async OpenAI client managing concurrency, retries, and usage tracking."""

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
        self._semaphore = asyncio.Semaphore(config.core.openai_max_concurrency)
        self._closed = False
        self._owns_client = client is None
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

    async def __aenter__(self) -> Self:
        if self._closed:
            raise OpenAIConfigurationError("OpenAIClient has already been closed.")
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Close the underlying AsyncOpenAI HTTP transport if owned by this client."""
        if self._closed:
            return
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

    def _check_budget(self, collection_id: str | None) -> None:
        if self._store is None or collection_id is None:
            return
        totals = self._store.get_api_usage_totals(collection_id)
        if totals.total_tokens >= self._config.max_tokens_per_collection:
            raise OpenAIBudgetExceededError(
                f"Collection {collection_id!r} reached token budget "
                f"({totals.total_tokens}/{self._config.max_tokens_per_collection})."
            )
        max_cost = self._config.max_cost_usd_per_collection
        if max_cost is not None and totals.estimated_cost_usd >= max_cost:
            raise OpenAIBudgetExceededError(
                f"Collection {collection_id!r} reached cost budget "
                f"(${totals.estimated_cost_usd:.4f}/${max_cost:.4f})."
            )

    def _compute_cost(
        self,
        model_used: str,
        requested_model: str,
        prompt_tokens: int,
        completion_tokens: int,
    ) -> tuple[float | None, bool]:
        rate = self._pricing.get(model_used) or self._pricing.get(requested_model)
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

    def _record_usage_safely(
        self,
        collection_id: str | None,
        operation: str,
        result: ChatGenerationResult[Any],
    ) -> None:
        if self._store is None or collection_id is None:
            return
        try:
            self._store.record_api_usage(collection_id, operation, result.usage)
        except Exception as exc:
            logger.warning(
                "Failed to persist API usage for collection=%r operation=%r: %s",
                collection_id,
                operation,
                _redact(f"{type(exc).__name__}: {exc}", self._secret),
            )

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
        """Execute a bounded, retried async chat completion with optional structured JSON output."""
        if self._closed:
            raise OpenAIConfigurationError("OpenAIClient has been closed.")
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
        self._check_budget(collection_id)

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

        for attempt in range(max_attempts):
            try:
                async with self._semaphore:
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
                break
            except asyncio.CancelledError:
                raise
            except (openai.AuthenticationError, openai.PermissionDeniedError) as exc:
                msg = _redact(f"{type(exc).__name__}: {exc}", self._secret)
                raise OpenAIAuthenticationError(f"OpenAI authentication failed: {msg}") from exc
            except (
                openai.LengthFinishReasonError,
                openai.ContentFilterFinishReasonError,
                openai.APIResponseValidationError,
            ) as exc:
                msg = _redact(f"{type(exc).__name__}: {exc}", self._secret)
                raise OpenAIStructuredOutputError(f"Invalid structured output from OpenAI: {msg}") from exc
            except (
                openai.BadRequestError,
                openai.NotFoundError,
                openai.UnprocessableEntityError,
                openai.ConflictError,
            ) as exc:
                msg = _redact(f"{type(exc).__name__}: {exc}", self._secret)
                raise OpenAIProviderError(f"Non-retryable OpenAI request error: {msg}") from exc
            except openai.RateLimitError as exc:
                msg = _redact(f"{type(exc).__name__}: {exc}", self._secret)
                if attempt + 1 >= max_attempts:
                    raise OpenAIRateLimitError(
                        f"OpenAI rate limit exhausted after {max_attempts} attempt(s): {msg}",
                        attempts=max_attempts,
                    ) from exc
                delay = self._compute_delay(attempt, exc)
                logger.warning("OpenAI rate limited (attempt %d/%d); retrying in %.2fs", attempt + 1, max_attempts, delay)
                await self._sleep_fn(delay)
            except (
                openai.APITimeoutError,
                openai.APIConnectionError,
                openai.InternalServerError,
                TimeoutError,
            ) as exc:
                msg = _redact(f"{type(exc).__name__}: {exc}", self._secret)
                if attempt + 1 >= max_attempts:
                    raise OpenAIRetryExhaustedError(
                        f"OpenAI transient failure exhausted after {max_attempts} attempt(s): {msg}",
                        attempts=max_attempts,
                    ) from exc
                delay = self._compute_delay(attempt, exc)
                logger.warning("OpenAI transient error (%s, attempt %d/%d); retrying in %.2fs", type(exc).__name__, attempt + 1, max_attempts, delay)
                await self._sleep_fn(delay)
            except openai.APIStatusError as exc:
                msg = _redact(f"{type(exc).__name__}: {exc}", self._secret)
                status_code = getattr(exc, "status_code", 0) or 0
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
                logger.warning("OpenAI status %s (attempt %d/%d); retrying in %.2fs", status_code, attempt + 1, max_attempts, delay)
                await self._sleep_fn(delay)
            except openai.OpenAIError as exc:
                msg = _redact(f"{type(exc).__name__}: {exc}", self._secret)
                raise OpenAIProviderError(f"OpenAI SDK error: {msg}") from exc

        result = self._parse_completion(
            completion,
            requested_model=resolved_model,
            response_schema=response_schema,
            json_object=json_object,
        )
        self._record_usage_safely(collection_id, operation, result)
        return result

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

        model_used_raw = getattr(completion, "model", None)
        model_used = (
            model_used_raw.strip()
            if isinstance(model_used_raw, str) and model_used_raw.strip()
            else requested_model
        )

        usage_obj = getattr(completion, "usage", None)
        if usage_obj is None:
            logger.warning("OpenAI completion omitted usage metadata; recording 0 tokens.")
            prompt_tokens = 0
            completion_tokens = 0
            total_tokens = 0
        else:
            prompt_tokens = int(getattr(usage_obj, "prompt_tokens", 0) or 0)
            completion_tokens = int(getattr(usage_obj, "completion_tokens", 0) or 0)
            raw_total = getattr(usage_obj, "total_tokens", None)
            total_tokens = int(raw_total) if raw_total is not None else prompt_tokens + completion_tokens

        estimated_cost, cost_known = self._compute_cost(
            model_used,
            requested_model,
            prompt_tokens,
            completion_tokens,
        )

        return ChatGenerationResult(
            text=raw_content,
            parsed=parsed_payload,
            model=model_used,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            estimated_cost_usd=estimated_cost,
            cost_known=cost_known,
        )
