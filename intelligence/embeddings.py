"""Batched asynchronous OpenAI embedding generation with normalization and usage accounting."""

from __future__ import annotations

import asyncio
import logging
import random
import re
import threading
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import islice
from typing import Any, Literal, Protocol, Self

import numpy as np
import openai
from openai import AsyncOpenAI

from core.models import ChunkRecord
from intelligence.config import IntelligenceConfig
from intelligence.llm_client import (
    ModelPricing,
    OpenAIAccountingError,
    OpenAIAuthenticationError,
    OpenAIBudgetExceededError,
    OpenAIClientError,
    OpenAIConfigurationError,
    OpenAIProviderError,
    OpenAIRateLimitError,
    OpenAIRetryExhaustedError,
)
from intelligence.schemas import IndexableUnit, TokenUsage
from intelligence.store import (
    BudgetExceededError,
    BudgetReservation,
    IntelligenceStore,
    PendingReconciliationPayload,
)

logger = logging.getLogger(__name__)

_SECRET_PATTERN = re.compile(r"(?:sk-[A-Za-z0-9_-]{8,}|Bearer\s+[A-Za-z0-9._-]+)")
_RETRYABLE_STATUS_CODES = frozenset({408, 429})

# Documented OpenAI embedding model native dimensions.
# Changing model or configured dimensions invalidates existing FAISS vector indexes.
KNOWN_EMBEDDING_DIMENSIONS: dict[str, int] = {
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
    "text-embedding-ada-002": 1536,
}

# Models that reject an explicit `dimensions` override in the OpenAI Embeddings API.
_FIXED_DIMENSION_MODELS: dict[str, int] = {
    "text-embedding-ada-002": 1536,
}


class OpenAIEmbeddingInputError(OpenAIConfigurationError, ValueError):
    """Invalid text batch passed to the embedding service."""


class OpenAIEmbeddingValidationError(OpenAIProviderError, ValueError):
    """Provider returned malformed, non-finite, zero-norm, or mismatched-dimension vectors."""


def resolve_embedding_dimension(
    model: str,
    configured_dimensions: int | None = None,
) -> int | None:
    """Resolve the expected embedding vector dimension for a model and optional override."""
    if not isinstance(model, str) or not model.strip():
        raise OpenAIConfigurationError("Embedding model name must be a nonblank string.")
    normalized_model = model.strip()
    if configured_dimensions is not None:
        if type(configured_dimensions) is not int or configured_dimensions < 1:
            raise OpenAIConfigurationError("embedding_dimensions must be a positive integer.")
        fixed_dim = _FIXED_DIMENSION_MODELS.get(normalized_model)
        if fixed_dim is not None and configured_dimensions != fixed_dim:
            raise OpenAIConfigurationError(
                f"Model {normalized_model!r} has fixed dimension {fixed_dim} and does not support "
                f"configured dimension {configured_dimensions}."
            )
        return configured_dimensions
    return KNOWN_EMBEDDING_DIMENSIONS.get(normalized_model)


def normalize_embeddings(vectors: np.ndarray | Sequence[Sequence[float]]) -> np.ndarray:
    """Validate finiteness and L2-normalize 1D or 2D vectors to contiguous float32."""
    raw = np.asarray(vectors)
    if raw.dtype == object:
        raise OpenAIEmbeddingValidationError("Embedding batch contains jagged or non-numeric vectors.")
    if raw.ndim == 1:
        if raw.shape[0] == 0:
            raise OpenAIEmbeddingValidationError("Embedding vector must have positive dimension.")
        arr = raw.astype(np.float64, copy=False)
        if not np.all(np.isfinite(arr)):
            raise OpenAIEmbeddingValidationError("Embedding vector contains NaN or infinite values.")
        norm = float(np.linalg.norm(arr))
        if norm <= 0.0:
            raise OpenAIEmbeddingValidationError("Embedding vector cannot be the zero vector.")
        return np.ascontiguousarray((arr / norm).astype(np.float32))

    if raw.ndim != 2:
        raise OpenAIEmbeddingValidationError(
            f"Expected 1D or 2D embedding array, got shape {raw.shape}."
        )
    if raw.shape[1] == 0:
        raise OpenAIEmbeddingValidationError("Embedding vectors must have positive dimension.")
    if raw.shape[0] == 0:
        return np.empty((0, raw.shape[1]), dtype=np.float32)

    arr = raw.astype(np.float64, copy=False)
    if not np.all(np.isfinite(arr)):
        raise OpenAIEmbeddingValidationError("Embedding batch contains NaN or infinite values.")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    if np.any(norms <= 0.0) or not np.all(np.isfinite(norms)):
        raise OpenAIEmbeddingValidationError("Embedding batch contains zero-norm vector(s).")
    return np.ascontiguousarray((arr / norms).astype(np.float32))


@dataclass(frozen=True, slots=True)
class EmbeddingBatchResult:
    """Normalized float32 embeddings paired with provider model, dimension, and usage telemetry."""

    vectors: np.ndarray
    model: str
    dimension: int
    prompt_tokens: int | None
    usage_known: bool
    estimated_cost_usd: float | None
    cost_known: bool
    accounting_status: Literal[
        "untracked",
        "provider_started",
        "reconciled",
        "reconciliation_pending",
    ] = "untracked"

    @property
    def usage(self) -> TokenUsage | None:
        """Return TokenUsage when provider token metadata is available, else None."""
        if not self.usage_known or self.prompt_tokens is None:
            return None
        return TokenUsage(
            prompt_tokens=self.prompt_tokens,
            completion_tokens=0,
            total_tokens=self.prompt_tokens,
            estimated_cost_usd=self.estimated_cost_usd if self.estimated_cost_usd is not None else 0.0,
            model=self.model,
        )


@dataclass(frozen=True, slots=True)
class EmbeddedChunkBatch:
    """A bounded batch of embedded ChunkRecords preserving exact order."""

    chunks: tuple[ChunkRecord, ...]
    vectors: np.ndarray
    model: str
    dimension: int
    prompt_tokens: int | None
    usage_known: bool
    estimated_cost_usd: float | None
    cost_known: bool
    accounting_status: Literal[
        "untracked",
        "provider_started",
        "reconciled",
        "reconciliation_pending",
    ] = "untracked"


class EmbeddingProvider(Protocol):
    """Protocol satisfied by embedding services and test doubles."""

    @property
    def model_name(self) -> str: ...

    @property
    def expected_dimension(self) -> int | None: ...

    async def embed_texts(
        self,
        texts: Sequence[str],
        *,
        collection_id: str | None = None,
        operation: str = "embeddings",
    ) -> EmbeddingBatchResult: ...

    def iter_embed_chunks(
        self,
        chunks: Iterable[ChunkRecord],
        *,
        batch_size: int | None = None,
        collection_id: str | None = None,
        operation: str = "embeddings",
    ) -> AsyncIterator[EmbeddedChunkBatch]: ...


def _redact(text: str, secret: str) -> str:
    redacted = text.replace(secret, "[REDACTED]") if secret else text
    return _SECRET_PATTERN.sub("[REDACTED]", redacted)


def _extract_retry_after(exc: openai.APIStatusError) -> float | None:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers is None:
        return None
    raw = headers.get("retry-after") or headers.get("Retry-After")
    if not raw:
        return None
    try:
        seconds = float(raw)
    except (TypeError, ValueError):
        return None
    return seconds if seconds >= 0 else None


def _batched_iter(iterable: Iterable[Any], size: int) -> Iterable[list[Any]]:
    iterator = iter(iterable)
    while batch := list(islice(iterator, size)):
        yield batch


class OpenAIEmbeddingService:
    """Single-event-loop async embedding client with batching, retries, and cosine normalization."""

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
        if client is None:
            if config.core.openai_api_key is None:
                raise OpenAIConfigurationError(
                    "OPENAI_API_KEY is required to initialize OpenAIEmbeddingService."
                )
            api_key = config.core.openai_api_key.get_secret_value()
            if not api_key or not api_key.strip():
                raise OpenAIConfigurationError(
                    "OPENAI_API_KEY must be nonblank to initialize OpenAIEmbeddingService."
                )
        else:
            api_key = (
                config.core.openai_api_key.get_secret_value()
                if config.core.openai_api_key is not None
                else ""
            )

        # Validate model and optional dimensions eagerly so mismatches fail fast.
        resolve_embedding_dimension(config.embedding_model, config.embedding_dimensions)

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
            f"OpenAIEmbeddingService(model={self._config.embedding_model!r}, "
            f"dimensions={self.expected_dimension!r}, "
            f"batch_size={self._config.embedding_batch_size}, "
            f"max_concurrency={self._config.core.openai_max_concurrency}, "
            f"closed={self._closed})"
        )

    @property
    def config(self) -> IntelligenceConfig:
        return self._config

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def model_name(self) -> str:
        return self._config.embedding_model

    @property
    def expected_dimension(self) -> int | None:
        return resolve_embedding_dimension(
            self._config.embedding_model,
            self._config.embedding_dimensions,
        )

    def _ensure_loop_and_semaphore(self) -> asyncio.Semaphore:
        running_loop = asyncio.get_running_loop()
        with self._lifecycle_lock:
            if self._closed:
                raise OpenAIConfigurationError("OpenAIEmbeddingService has already been closed.")
            if self._owner_loop is None:
                self._owner_loop = running_loop
                self._semaphore = asyncio.Semaphore(self._config.core.openai_max_concurrency)
            elif self._owner_loop is not running_loop:
                raise OpenAIConfigurationError(
                    "OpenAIEmbeddingService is bound to a different event loop and cannot be reused across loops."
                )
            assert self._semaphore is not None
            return self._semaphore

    async def __aenter__(self) -> Self:
        self._ensure_loop_and_semaphore()
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Close owned AsyncOpenAI transport idempotently on the owning event loop."""
        running_loop = asyncio.get_running_loop()
        with self._lifecycle_lock:
            if self._closed:
                return
            if self._owner_loop is not None and self._owner_loop is not running_loop:
                raise OpenAIConfigurationError(
                    "OpenAIEmbeddingService must be closed on the event loop that owns it."
                )
            self._closed = True

        if self._owns_client and hasattr(self._client, "close"):
            await self._client.close()

    def _lookup_pricing(self, *models: str) -> ModelPricing | None:
        for name in models:
            if name in self._pricing:
                return self._pricing[name]
        return None

    def _compute_cost(
        self,
        model_used: str,
        requested_model: str,
        prompt_tokens: int,
    ) -> tuple[float | None, bool]:
        rate = self._lookup_pricing(model_used, requested_model)
        if rate is None:
            return None, False
        return (prompt_tokens * rate.input_cost_per_1m_tokens) / 1_000_000.0, True

    def _compute_delay(self, attempt_index: int, exc: Exception) -> float:
        base = self._config.llm_base_backoff_seconds
        cap = self._config.llm_max_backoff_seconds
        exponential = min(cap, base * (2**attempt_index))
        jitter = max(0.0, min(1.0, float(self._jitter_fn(0.5, 1.0))))
        delay = exponential * jitter
        if isinstance(exc, openai.APIStatusError):
            retry_after = _extract_retry_after(exc)
            if retry_after is not None:
                delay = max(delay, min(cap, retry_after))
        return min(cap, delay)

    def _reserve_budget(
        self,
        collection_id: str | None,
        operation: str,
        requested_model: str,
    ) -> BudgetReservation | None:
        if self._store is None or collection_id is None:
            return None
        # Note: Embeddings consume input prompt tokens and emit 0 completion tokens; input-token
        # estimation is not yet available (no tiktoken), so we reserve a minimal nominal unit
        # subject to persisted totals/unknowns and reconcile exact prompt_tokens post-response.
        rate = self._lookup_pricing(requested_model)
        nominal_rate = rate.input_cost_per_1m_tokens if rate is not None else None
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
                requested_max_output_tokens=1,
                output_cost_per_1m_tokens=nominal_rate,
                max_tokens=self._config.max_tokens_per_collection,
                max_cost_usd=self._config.max_cost_usd_per_collection,
                ttl_seconds=ttl_seconds,
            )
        except BudgetExceededError as exc:
            raise OpenAIBudgetExceededError(str(exc)) from exc

    def _release_reservation_safely(self, reservation: BudgetReservation | None) -> None:
        if self._store is None or reservation is None:
            return
        try:
            self._store.release_reservation(reservation.reservation_id, reservation.collection_id)
        except Exception as exc:
            logger.warning(
                "Failed to release embedding budget reservation for collection=%r: %s",
                reservation.collection_id,
                _redact(f"{type(exc).__name__}: {exc}", self._secret),
            )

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
            raise OpenAIAccountingError(
                f"Failed to persist provider_started state for embedding reservation {reservation.reservation_id}; "
                f"provider call was not invoked.",
                result=None,
                reservation=reservation,
            ) from exc

    def _handle_confirmed_4xx_or_uncertain(
        self,
        reservation: BudgetReservation | None,
        exc: Exception,
        *,
        requested_model: str,
    ) -> None:
        if self._store is None or reservation is None:
            return
        status_code = getattr(exc, "status_code", None)
        if isinstance(status_code, int) and 400 <= status_code < 500 and status_code != 408:
            try:
                self._store.mark_reservation_provider_rejected(
                    reservation.reservation_id,
                    reservation.collection_id,
                    status_code=status_code,
                )
            except Exception as store_exc:
                logger.warning(
                    "Failed to record 4xx embedding rejection (status=%s) for reservation %s: %s",
                    status_code,
                    reservation.reservation_id,
                    _redact(f"{type(store_exc).__name__}: {store_exc}", self._secret),
                )
            return
        self._mark_uncertain_pending_safely(
            reservation,
            requested_model,
            outcome_kind="uncertain_transport",
        )

    def _mark_uncertain_pending_safely(
        self,
        reservation: BudgetReservation | None,
        requested_model: str,
        *,
        outcome_kind: Literal["completed", "uncertain_transport", "cancelled_in_flight"],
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
                "Failed to persist pending state for embedding reservation %s; "
                "leaving reservation in provider_started state: %s",
                reservation.reservation_id,
                _redact(f"{type(exc).__name__}: {exc}", self._secret),
            )

    def _reconcile_embedding_usage(
        self,
        reservation: BudgetReservation | None,
        *,
        model_used: str,
        prompt_tokens: int | None,
        estimated_cost_usd: float | None,
        usage_known: bool,
        cost_known: bool,
    ) -> Literal["untracked", "provider_started", "reconciled", "reconciliation_pending"]:
        if self._store is None or reservation is None:
            return "untracked"
        try:
            self._store.reconcile_reservation(
                reservation.reservation_id,
                reservation.collection_id,
                reservation.operation,
                model_used,
                prompt_tokens=prompt_tokens,
                completion_tokens=(0 if usage_known else None),
                estimated_cost_usd=estimated_cost_usd,
                usage_known=usage_known,
                cost_known=cost_known,
            )
            return "reconciled"
        except Exception as reconcile_exc:
            logger.warning(
                "Failed to reconcile embedding usage for collection=%r reservation=%s: %s",
                reservation.collection_id,
                reservation.reservation_id,
                _redact(f"{type(reconcile_exc).__name__}: {reconcile_exc}", self._secret),
            )
            payload = PendingReconciliationPayload(
                model=model_used,
                operation=reservation.operation,
                prompt_tokens=prompt_tokens,
                completion_tokens=(0 if usage_known else None),
                total_tokens=prompt_tokens,
                usage_known=usage_known,
                estimated_cost_usd=estimated_cost_usd,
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
                return "reconciliation_pending"
            except Exception as pending_exc:
                logger.error(
                    "CRITICAL: Failed both reconciliation and pending persistence for embedding "
                    "reservation %s; keeping provider_started: %s",
                    reservation.reservation_id,
                    _redact(f"{type(pending_exc).__name__}: {pending_exc}", self._secret),
                )
                raise OpenAIAccountingError(
                    f"Embedding call succeeded for reservation {reservation.reservation_id}, "
                    f"but both reconciliation and pending persistence failed.",
                    result=None,
                    reservation=reservation,
                ) from pending_exc

    def _parse_embedding_response(
        self,
        response: Any,
        *,
        expected_count: int,
        requested_model: str,
        expected_dimension: int | None,
    ) -> tuple[np.ndarray, str, int, int | None, float | None, bool, bool]:
        data = getattr(response, "data", None)
        if not isinstance(data, Sequence) or len(data) != expected_count:
            actual = len(data) if isinstance(data, Sequence) else "none"
            raise OpenAIEmbeddingValidationError(
                f"Expected {expected_count} embedding vector(s) from provider, got {actual}."
            )

        raw_indices = [getattr(item, "index", None) for item in data]
        if all(idx is None for idx in raw_indices):
            ordered_items = list(data)
        else:
            if any(type(idx) is not int or idx < 0 or idx >= expected_count for idx in raw_indices):
                raise OpenAIEmbeddingValidationError(
                    "Provider returned invalid or out-of-range embedding item indices."
                )
            ordered_items = [None] * expected_count
            for item, idx in zip(data, raw_indices):
                assert idx is not None
                if ordered_items[idx] is not None:
                    raise OpenAIEmbeddingValidationError(
                        f"Provider returned duplicate embedding index {idx}."
                    )
                ordered_items[idx] = item

        raw_vectors: list[Any] = []
        inferred_dim = expected_dimension
        for item in ordered_items:
            vec = getattr(item, "embedding", None)
            if not isinstance(vec, Sequence) or isinstance(vec, (str, bytes)):
                raise OpenAIEmbeddingValidationError("Provider returned missing or non-sequence embedding.")
            arr_1d = np.asarray(vec, dtype=np.float64)
            if arr_1d.ndim != 1 or arr_1d.shape[0] == 0:
                raise OpenAIEmbeddingValidationError("Provider returned invalid embedding shape.")
            if inferred_dim is None:
                inferred_dim = int(arr_1d.shape[0])
            elif int(arr_1d.shape[0]) != inferred_dim:
                raise OpenAIEmbeddingValidationError(
                    f"Embedding dimension mismatch: expected {inferred_dim}, got {arr_1d.shape[0]}."
                )
            raw_vectors.append(arr_1d)

        assert inferred_dim is not None
        normalized = normalize_embeddings(np.vstack(raw_vectors))

        model_used_raw = getattr(response, "model", None)
        model_used = (
            model_used_raw.strip()
            if isinstance(model_used_raw, str) and model_used_raw.strip()
            else requested_model
        )

        usage_obj = getattr(response, "usage", None)
        raw_prompt = getattr(usage_obj, "prompt_tokens", None) if usage_obj is not None else None
        if raw_prompt is None and usage_obj is not None:
            raw_prompt = getattr(usage_obj, "total_tokens", None)

        if usage_obj is None or raw_prompt is None or isinstance(raw_prompt, bool) or int(raw_prompt) < 0:
            logger.warning("OpenAI embeddings omitted usage metadata; marking usage_known=False.")
            return normalized, model_used, inferred_dim, None, None, False, False

        prompt_tokens = int(raw_prompt)
        estimated_cost, cost_known = self._compute_cost(model_used, requested_model, prompt_tokens)
        return normalized, model_used, inferred_dim, prompt_tokens, estimated_cost, True, cost_known

    async def _embed_single_batch(
        self,
        batch: Sequence[str],
        *,
        requested_model: str,
        requested_dimensions: int | None,
        expected_dimension: int | None,
        collection_id: str | None,
        operation: str,
    ) -> EmbeddingBatchResult:
        semaphore = self._ensure_loop_and_semaphore()
        kwargs: dict[str, Any] = {
            "model": requested_model,
            "input": list(batch),
            "encoding_format": "float",
            "timeout": self._config.core.openai_timeout_seconds,
        }
        if requested_dimensions is not None:
            kwargs["dimensions"] = requested_dimensions

        max_attempts = 1 + self._config.llm_max_retries
        response: Any = None
        winning_reservation: BudgetReservation | None = None

        for attempt in range(max_attempts):
            attempt_reservation = self._reserve_budget(collection_id, operation, requested_model)
            provider_started = False
            try:
                async with semaphore:
                    if self._closed:
                        raise OpenAIConfigurationError("OpenAIEmbeddingService has been closed.")
                    attempt_reservation = self._mark_provider_started_or_fail(attempt_reservation)
                    provider_started = True
                    response = await self._client.embeddings.create(**kwargs)
                winning_reservation = attempt_reservation
                break
            except asyncio.CancelledError:
                if provider_started:
                    self._mark_uncertain_pending_safely(
                        attempt_reservation,
                        requested_model,
                        outcome_kind="cancelled_in_flight",
                    )
                else:
                    self._release_reservation_safely(attempt_reservation)
                raise
            except OpenAIClientError as exc:
                if not provider_started and not isinstance(exc, OpenAIAccountingError):
                    self._release_reservation_safely(attempt_reservation)
                elif provider_started:
                    self._mark_uncertain_pending_safely(
                        attempt_reservation,
                        requested_model,
                        outcome_kind="uncertain_transport",
                    )
                raise
            except (openai.AuthenticationError, openai.PermissionDeniedError) as exc:
                if provider_started:
                    self._handle_confirmed_4xx_or_uncertain(
                        attempt_reservation,
                        exc,
                        requested_model=requested_model,
                    )
                else:
                    self._release_reservation_safely(attempt_reservation)
                msg = _redact(f"{type(exc).__name__}: {exc}", self._secret)
                raise OpenAIAuthenticationError(f"OpenAI authentication failed: {msg}") from exc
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
                        requested_model=requested_model,
                    )
                else:
                    self._release_reservation_safely(attempt_reservation)
                msg = _redact(f"{type(exc).__name__}: {exc}", self._secret)
                raise OpenAIProviderError(f"Non-retryable OpenAI embedding error: {msg}") from exc
            except openai.RateLimitError as exc:
                if provider_started:
                    self._handle_confirmed_4xx_or_uncertain(
                        attempt_reservation,
                        exc,
                        requested_model=requested_model,
                    )
                else:
                    self._release_reservation_safely(attempt_reservation)
                msg = _redact(f"{type(exc).__name__}: {exc}", self._secret)
                if attempt + 1 >= max_attempts:
                    raise OpenAIRateLimitError(
                        f"OpenAI embedding rate limit exhausted after {max_attempts} attempt(s): {msg}",
                        attempts=max_attempts,
                    ) from exc
                delay = self._compute_delay(attempt, exc)
                logger.warning(
                    "OpenAI embeddings rate limited (attempt %d/%d); retrying in %.2fs",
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
                    self._mark_uncertain_pending_safely(
                        attempt_reservation,
                        requested_model,
                        outcome_kind="uncertain_transport",
                    )
                else:
                    self._release_reservation_safely(attempt_reservation)
                msg = _redact(f"{type(exc).__name__}: {exc}", self._secret)
                if attempt + 1 >= max_attempts:
                    raise OpenAIRetryExhaustedError(
                        f"OpenAI embedding transient failure exhausted after {max_attempts} attempt(s): {msg}",
                        attempts=max_attempts,
                    ) from exc
                delay = self._compute_delay(attempt, exc)
                logger.warning(
                    "OpenAI embedding transient error (%s, attempt %d/%d); retrying in %.2fs",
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
                        requested_model=requested_model,
                    )
                else:
                    self._release_reservation_safely(attempt_reservation)
                msg = _redact(f"{type(exc).__name__}: {exc}", self._secret)
                if status_code not in _RETRYABLE_STATUS_CODES and status_code < 500:
                    raise OpenAIProviderError(f"OpenAI API error (status {status_code}): {msg}") from exc
                if attempt + 1 >= max_attempts:
                    if status_code == 429:
                        raise OpenAIRateLimitError(
                            f"OpenAI embedding rate limit exhausted after {max_attempts} attempt(s): {msg}",
                            attempts=max_attempts,
                        ) from exc
                    raise OpenAIRetryExhaustedError(
                        f"OpenAI embedding status {status_code} exhausted after {max_attempts} attempt(s): {msg}",
                        attempts=max_attempts,
                    ) from exc
                delay = self._compute_delay(attempt, exc)
                logger.warning(
                    "OpenAI embedding status %s (attempt %d/%d); retrying in %.2fs",
                    status_code,
                    attempt + 1,
                    max_attempts,
                    delay,
                )
                await self._sleep_fn(delay)
            except openai.OpenAIError as exc:
                if provider_started:
                    self._mark_uncertain_pending_safely(
                        attempt_reservation,
                        requested_model,
                        outcome_kind="uncertain_transport",
                    )
                else:
                    self._release_reservation_safely(attempt_reservation)
                msg = _redact(f"{type(exc).__name__}: {exc}", self._secret)
                raise OpenAIProviderError(f"OpenAI embedding SDK error: {msg}") from exc

        try:
            (
                vectors,
                model_used,
                dimension,
                prompt_tokens,
                estimated_cost,
                usage_known,
                cost_known,
            ) = self._parse_embedding_response(
                response,
                expected_count=len(batch),
                requested_model=requested_model,
                expected_dimension=expected_dimension,
            )
        except Exception:
            if self._store is not None and winning_reservation is not None:
                usage_obj = getattr(response, "usage", None)
                raw_prompt = getattr(usage_obj, "prompt_tokens", None) if usage_obj is not None else None
                if raw_prompt is not None and not isinstance(raw_prompt, bool) and int(raw_prompt) >= 0:
                    p_tokens = int(raw_prompt)
                    cost_val, c_known = self._compute_cost(requested_model, requested_model, p_tokens)
                    u_known = True
                else:
                    p_tokens = None
                    cost_val = None
                    c_known = False
                    u_known = False
                try:
                    self._reconcile_embedding_usage(
                        winning_reservation,
                        model_used=requested_model,
                        prompt_tokens=p_tokens,
                        estimated_cost_usd=cost_val,
                        usage_known=u_known,
                        cost_known=c_known,
                    )
                except Exception as accounting_exc:
                    logger.error(
                        "Failed to reconcile validation-failed embedding reservation %s: %s",
                        winning_reservation.reservation_id,
                        _redact(f"{type(accounting_exc).__name__}: {accounting_exc}", self._secret),
                    )
            raise

        status = self._reconcile_embedding_usage(
            winning_reservation,
            model_used=model_used,
            prompt_tokens=prompt_tokens,
            estimated_cost_usd=estimated_cost,
            usage_known=usage_known,
            cost_known=cost_known,
        )
        return EmbeddingBatchResult(
            vectors=vectors,
            model=model_used,
            dimension=dimension,
            prompt_tokens=prompt_tokens,
            usage_known=usage_known,
            estimated_cost_usd=estimated_cost,
            cost_known=cost_known,
            accounting_status=status,
        )

    async def embed_texts(
        self,
        texts: Sequence[str],
        *,
        model: str | None = None,
        dimensions: int | None = None,
        collection_id: str | None = None,
        operation: str = "embeddings",
    ) -> EmbeddingBatchResult:
        """Embed non-empty strings in bounded batches, returning L2-normalized float32 vectors in input order."""
        self._ensure_loop_and_semaphore()
        if isinstance(texts, (str, bytes)) or not isinstance(texts, Sequence):
            raise OpenAIEmbeddingInputError("texts must be a sequence of nonblank strings, not a single string.")
        if not isinstance(operation, str) or not operation.strip():
            raise OpenAIConfigurationError("operation must be a nonblank string.")
        if collection_id is not None and (not isinstance(collection_id, str) or not collection_id.strip()):
            raise OpenAIConfigurationError("collection_id must be nonblank when provided.")

        for idx, item in enumerate(texts):
            if not isinstance(item, str) or not item.strip():
                raise OpenAIEmbeddingInputError(
                    f"Input text at index {idx} must be a nonblank string."
                )

        requested_model = (model if model is not None else self._config.embedding_model).strip()
        if not requested_model:
            raise OpenAIConfigurationError("Embedding model must be a nonblank string.")
        requested_dimensions = dimensions if dimensions is not None else self._config.embedding_dimensions
        expected_dim = resolve_embedding_dimension(requested_model, requested_dimensions)

        if len(texts) == 0:
            zero_cost_known = requested_model in self._pricing
            return EmbeddingBatchResult(
                vectors=np.empty((0, expected_dim or 0), dtype=np.float32),
                model=requested_model,
                dimension=expected_dim or 0,
                prompt_tokens=0,
                usage_known=True,
                estimated_cost_usd=(0.0 if zero_cost_known else None),
                cost_known=zero_cost_known,
                accounting_status=("untracked" if self._store is None or collection_id is None else "reconciled"),
            )

        batch_size = self._config.embedding_batch_size
        slices = [texts[start : start + batch_size] for start in range(0, len(texts), batch_size)]

        batch_results = await asyncio.gather(
            *[
                self._embed_single_batch(
                    chunk_batch,
                    requested_model=requested_model,
                    requested_dimensions=requested_dimensions,
                    expected_dimension=expected_dim,
                    collection_id=collection_id,
                    operation=operation,
                )
                for chunk_batch in slices
            ]
        )

        # Ensure consistent vector dimension across all batches.
        resolved_dim = batch_results[0].dimension
        for batch_result in batch_results[1:]:
            if batch_result.dimension != resolved_dim:
                raise OpenAIEmbeddingValidationError(
                    f"Inconsistent embedding dimension across batches: "
                    f"expected {resolved_dim}, got {batch_result.dimension}."
                )

        combined_vectors = (
            batch_results[0].vectors
            if len(batch_results) == 1
            else np.ascontiguousarray(np.vstack([b.vectors for b in batch_results]))
        )
        all_usage_known = all(b.usage_known and b.prompt_tokens is not None for b in batch_results)
        all_cost_known = all_usage_known and all(
            b.cost_known and b.estimated_cost_usd is not None for b in batch_results
        )
        total_prompt_tokens = (
            sum(int(b.prompt_tokens) for b in batch_results if b.prompt_tokens is not None)
            if all_usage_known
            else None
        )
        total_cost = (
            sum(float(b.estimated_cost_usd) for b in batch_results if b.estimated_cost_usd is not None)
            if all_cost_known
            else None
        )
        statuses = {b.accounting_status for b in batch_results}
        if "reconciliation_pending" in statuses:
            combined_status: Literal[
                "untracked",
                "provider_started",
                "reconciled",
                "reconciliation_pending",
            ] = "reconciliation_pending"
        elif "reconciled" in statuses:
            combined_status = "reconciled"
        else:
            combined_status = "untracked"

        return EmbeddingBatchResult(
            vectors=combined_vectors,
            model=batch_results[0].model,
            dimension=resolved_dim,
            prompt_tokens=total_prompt_tokens,
            usage_known=all_usage_known,
            estimated_cost_usd=total_cost,
            cost_known=all_cost_known,
            accounting_status=combined_status,
        )

    async def embed_query(
        self,
        text: str,
        *,
        model: str | None = None,
        dimensions: int | None = None,
        collection_id: str | None = None,
        operation: str = "embedding_query",
    ) -> np.ndarray:
        """Embed one non-empty query string and return a normalized 1D float32 vector."""
        if not isinstance(text, str) or not text.strip():
            raise OpenAIEmbeddingInputError("Query text must be a nonblank string.")
        result = await self.embed_texts(
            [text],
            model=model,
            dimensions=dimensions,
            collection_id=collection_id,
            operation=operation,
        )
        return np.ascontiguousarray(result.vectors[0])

    async def iter_embed_chunks(
        self,
        chunks: Iterable[ChunkRecord],
        *,
        model: str | None = None,
        dimensions: int | None = None,
        batch_size: int | None = None,
        collection_id: str | None = None,
        operation: str = "embeddings",
    ) -> AsyncIterator[EmbeddedChunkBatch]:
        """Lazily embed a stream of ChunkRecords in bounded batches without full materialization."""
        self._ensure_loop_and_semaphore()
        effective_batch_size = batch_size if batch_size is not None else self._config.embedding_batch_size
        if type(effective_batch_size) is not int or effective_batch_size < 1:
            raise OpenAIConfigurationError("batch_size must be a positive integer.")

        expected_dim = resolve_embedding_dimension(
            (model if model is not None else self._config.embedding_model).strip(),
            dimensions if dimensions is not None else self._config.embedding_dimensions,
        )
        observed_dim = expected_dim

        for batch in _batched_iter(chunks, effective_batch_size):
            chunk_tuple = tuple(batch)
            texts = [chunk.text for chunk in chunk_tuple]
            result = await self.embed_texts(
                texts,
                model=model,
                dimensions=dimensions,
                collection_id=collection_id,
                operation=operation,
            )
            if observed_dim is None:
                observed_dim = result.dimension
            elif result.dimension != observed_dim:
                raise OpenAIEmbeddingValidationError(
                    f"Inconsistent chunk embedding dimension across stream: "
                    f"expected {observed_dim}, got {result.dimension}."
                )
            yield EmbeddedChunkBatch(
                chunks=chunk_tuple,
                vectors=result.vectors,
                model=result.model,
                dimension=result.dimension,
                prompt_tokens=result.prompt_tokens,
                usage_known=result.usage_known,
                estimated_cost_usd=result.estimated_cost_usd,
                cost_known=result.cost_known,
                accounting_status=result.accounting_status,
            )


async def generate_embeddings(
    items: Sequence[IndexableUnit] | Iterable[ChunkRecord],
    service: EmbeddingProvider,
    *,
    collection_id: str | None = None,
    operation: str = "embeddings",
) -> tuple[np.ndarray, TokenUsage | None]:
    """Convenience helper to embed a sequence of IndexableUnit or ChunkRecord values in order."""
    if isinstance(items, Sequence):
        texts = [item.text for item in items]
    else:
        # Fallback for small iterables; callers processing huge corpora should use iter_embed_chunks.
        texts = [item.text for item in items]
    result = await service.embed_texts(
        texts,
        collection_id=collection_id,
        operation=operation,
    )
    return result.vectors, result.usage
