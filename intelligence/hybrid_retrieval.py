"""Hybrid retrieval engine combining FAISS vector search, SQLite FTS5 BM25, and page hydration."""

from __future__ import annotations

import asyncio
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from core.models import ChunkRecord, PageRecord
from intelligence.bm25_index import (
    BM25CollectionIndex,
    BM25IndexCompatibilityError,
    BM25IndexConflictError,
)
from intelligence.config import IntelligenceConfig
from intelligence.embeddings import EmbeddingProvider
from intelligence.schemas import (
    BM25SearchHit,
    RetrievalFilter,
    RetrievalResult,
    RetrievedEvidence,
    VectorSearchHit,
)
from intelligence.vector_index import (
    VectorCollectionIndex,
    VectorIndexCompatibilityError,
    VectorIndexConflictError,
    compute_corpus_fingerprint,
)
from repository.contracts import CollectionReader

RetrievalMode = Literal["hybrid", "vector", "bm25"]

_SECRET_RE = re.compile(
    r"(sk-[A-Za-z0-9_\-]+|Bearer\s+\S+|api[_-]?key\s*[=:]\s*\S+)",
    re.IGNORECASE,
)


class HybridRetrievalError(RuntimeError):
    """Raised when hybrid, vector, or BM25 retrieval cannot complete."""


@dataclass(frozen=True, slots=True)
class FusedCandidate:
    """Single deduplicated candidate produced by Reciprocal Rank Fusion."""

    collection_id: str
    document_id: str
    page_number: int
    chunk_id: str
    chunk_index: int
    source_id: str
    source_type: Literal["chunk", "table"]
    snippet: str
    rrf_score: float
    vector_rank: int | None
    bm25_rank: int | None
    extraction_method: str | None
    is_partial_page: bool
    page_status: Literal["processed", "failed", "missing"]


@dataclass(slots=True)
class _MutableFusedCandidate:
    collection_id: str
    document_id: str
    page_number: int
    chunk_id: str
    chunk_index: int
    source_id: str
    source_type: Literal["chunk", "table"]
    snippet: str
    rrf_score: float
    vector_rank: int | None
    bm25_rank: int | None
    extraction_method: str | None
    is_partial_page: bool
    page_status: Literal["processed", "failed", "missing"]


def _redact_error(exc: BaseException) -> str:
    cleaned = _SECRET_RE.sub("[REDACTED]", f"{type(exc).__name__}: {exc}")
    collapsed = " ".join(cleaned.split())
    if len(collapsed) > 240:
        return collapsed[:237] + "..."
    return collapsed


def _validate_positive_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be an integer >= 1")
    return value


def _validate_mode(mode: str) -> RetrievalMode:
    if mode not in ("hybrid", "vector", "bm25"):
        raise ValueError(f"mode must be 'hybrid', 'vector', or 'bm25', got {mode!r}")
    return mode


def _validate_weights(
    mode: RetrievalMode,
    vector_weight: float,
    bm25_weight: float,
) -> tuple[float, float]:
    if isinstance(vector_weight, bool) or not isinstance(vector_weight, (int, float)):
        raise ValueError("vector_weight must be a finite number >= 0")
    if isinstance(bm25_weight, bool) or not isinstance(bm25_weight, (int, float)):
        raise ValueError("bm25_weight must be a finite number >= 0")
    v_w = float(vector_weight)
    b_w = float(bm25_weight)
    if not math.isfinite(v_w) or v_w < 0.0:
        raise ValueError("vector_weight must be finite and >= 0.0")
    if not math.isfinite(b_w) or b_w < 0.0:
        raise ValueError("bm25_weight must be finite and >= 0.0")
    if mode == "hybrid" and (v_w + b_w) <= 0.0:
        raise ValueError("vector_weight + bm25_weight must be > 0.0 in hybrid mode")
    if mode == "vector" and v_w <= 0.0:
        raise ValueError("vector_weight must be > 0.0 in vector mode")
    if mode == "bm25" and b_w <= 0.0:
        raise ValueError("bm25_weight must be > 0.0 in bm25 mode")
    return v_w, b_w


def _merge_page_status(
    first: Literal["processed", "failed", "missing"],
    second: Literal["processed", "failed", "missing"],
) -> Literal["processed", "failed", "missing"]:
    if first == "failed" or second == "failed":
        return "failed"
    if first == "missing" or second == "missing":
        return "missing"
    return "processed"


def _append_unique(target: list[str], message: str) -> None:
    if message not in target:
        target.append(message)


def _same_coordinates(
    existing: _MutableFusedCandidate,
    hit: VectorSearchHit | BM25SearchHit,
) -> bool:
    return (
        existing.document_id == hit.document_id
        and existing.page_number == hit.page_number
        and existing.chunk_index == hit.chunk_index
        and existing.source_type == hit.source_type
    )


def fuse_ranked_hits(
    *,
    collection_id: str,
    vector_hits: Sequence[VectorSearchHit] = (),
    bm25_hits: Sequence[BM25SearchHit] = (),
    rrf_k: int = 60,
    vector_weight: float = 1.0,
    bm25_weight: float = 1.0,
    mode: RetrievalMode = "hybrid",
) -> tuple[FusedCandidate, ...]:
    """Combine vector and BM25 search hits with Reciprocal Rank Fusion.

    Deduplication is keyed strictly by permanent ``chunk_id``. Each engine's
    original 1-based rank (``vector_rank`` and ``bm25_rank``) is preserved
    independently, and final candidates are ordered deterministically by
    descending fused score.
    """
    if not isinstance(collection_id, str) or not collection_id.strip():
        raise ValueError("collection_id must be a nonblank string")
    validated_mode = _validate_mode(mode)
    validated_k = _validate_positive_int("rrf_k", rrf_k)
    v_weight, b_weight = _validate_weights(validated_mode, vector_weight, bm25_weight)

    active_vector_hits: Sequence[VectorSearchHit] = () if validated_mode == "bm25" else vector_hits
    active_bm25_hits: Sequence[BM25SearchHit] = () if validated_mode == "vector" else bm25_hits

    merged: dict[str, _MutableFusedCandidate] = {}
    seen_in_vector: set[str] = set()
    seen_in_bm25: set[str] = set()

    for hit in active_vector_hits:
        if hit.collection_id != collection_id:
            raise ValueError(
                f"Vector hit collection_id mismatch: expected {collection_id!r}, got {hit.collection_id!r}"
            )
        if hit.chunk_id in seen_in_vector:
            existing = merged[hit.chunk_id]
            if not _same_coordinates(existing, hit):
                raise HybridRetrievalError(
                    f"Conflicting duplicate vector hit coordinates for chunk_id {hit.chunk_id!r}"
                )
            continue
        seen_in_vector.add(hit.chunk_id)

        contribution = v_weight / float(validated_k + hit.rank)
        merged[hit.chunk_id] = _MutableFusedCandidate(
            collection_id=collection_id,
            document_id=hit.document_id,
            page_number=hit.page_number,
            chunk_id=hit.chunk_id,
            chunk_index=hit.chunk_index,
            source_id=hit.source_id,
            source_type=hit.source_type,
            snippet=hit.snippet,
            rrf_score=contribution,
            vector_rank=hit.rank,
            bm25_rank=None,
            extraction_method=hit.extraction_method,
            is_partial_page=hit.is_partial_page,
            page_status=hit.page_status,
        )

    for hit in active_bm25_hits:
        if hit.collection_id != collection_id:
            raise ValueError(
                f"BM25 hit collection_id mismatch: expected {collection_id!r}, got {hit.collection_id!r}"
            )
        if hit.chunk_id in seen_in_bm25:
            existing = merged[hit.chunk_id]
            if not _same_coordinates(existing, hit):
                raise HybridRetrievalError(
                    f"Conflicting duplicate BM25 hit coordinates for chunk_id {hit.chunk_id!r}"
                )
            continue
        seen_in_bm25.add(hit.chunk_id)

        contribution = b_weight / float(validated_k + hit.rank)
        existing = merged.get(hit.chunk_id)
        if existing is None:
            merged[hit.chunk_id] = _MutableFusedCandidate(
                collection_id=collection_id,
                document_id=hit.document_id,
                page_number=hit.page_number,
                chunk_id=hit.chunk_id,
                chunk_index=hit.chunk_index,
                source_id=hit.source_id,
                source_type=hit.source_type,
                snippet=hit.snippet,
                rrf_score=contribution,
                vector_rank=None,
                bm25_rank=hit.rank,
                extraction_method=hit.extraction_method,
                is_partial_page=hit.is_partial_page,
                page_status=hit.page_status,
            )
            continue

        if not _same_coordinates(existing, hit):
            raise HybridRetrievalError(
                f"Conflicting metadata between vector and BM25 hits for chunk_id {hit.chunk_id!r}"
            )
        existing.rrf_score += contribution
        existing.bm25_rank = hit.rank
        existing.is_partial_page = existing.is_partial_page or hit.is_partial_page
        existing.extraction_method = existing.extraction_method or hit.extraction_method
        existing.page_status = _merge_page_status(existing.page_status, hit.page_status)

    ordered = sorted(
        merged.values(),
        key=lambda c: (
            -c.rrf_score,
            min(r for r in (c.vector_rank, c.bm25_rank) if r is not None),
            c.vector_rank if c.vector_rank is not None else 10**9,
            c.bm25_rank if c.bm25_rank is not None else 10**9,
            c.document_id,
            c.page_number,
            c.chunk_index,
            c.chunk_id,
        ),
    )
    return tuple(
        FusedCandidate(
            collection_id=c.collection_id,
            document_id=c.document_id,
            page_number=c.page_number,
            chunk_id=c.chunk_id,
            chunk_index=c.chunk_index,
            source_id=c.source_id,
            source_type=c.source_type,
            snippet=c.snippet,
            rrf_score=c.rrf_score,
            vector_rank=c.vector_rank,
            bm25_rank=c.bm25_rank,
            extraction_method=c.extraction_method,
            is_partial_page=c.is_partial_page,
            page_status=c.page_status,
        )
        for c in ordered
    )


def hydrate_fused_candidates(
    reader: CollectionReader,
    candidates: Sequence[FusedCandidate],
    *,
    top_k: int,
) -> tuple[tuple[RetrievedEvidence, ...], tuple[str, ...]]:
    """Hydrate fused retrieval candidates with authoritative source pages from ``CollectionReader``.

    Each distinct ``(document_id, page_number)`` across the final ``top_k`` hits
    is fetched once. Missing or failed pages are preserved honestly with
    ``source_page_verified=False`` and explicit warnings.
    """
    validated_top_k = _validate_positive_int("top_k", top_k)
    collection_id = reader.collection_id
    selected = list(candidates[:validated_top_k])

    page_cache: dict[tuple[str, int], PageRecord | None] = {}
    wanted_pages_by_doc: dict[str, set[int]] = {}
    for candidate in selected:
        if candidate.collection_id != collection_id:
            raise HybridRetrievalError(
                f"Candidate collection_id mismatch: expected {collection_id!r}, got {candidate.collection_id!r}"
            )
        key = (candidate.document_id, candidate.page_number)
        if key in page_cache:
            continue
        try:
            page = reader.get_page(candidate.document_id, candidate.page_number)
        except KeyError:
            page_cache[key] = None
        else:
            if (page.collection_id, page.document_id, page.page_number) != (
                collection_id,
                candidate.document_id,
                candidate.page_number,
            ):
                raise HybridRetrievalError(
                    f"Repository returned mismatched page coordinates for {key!r}"
                )
            page_cache[key] = page
            if page.status == "processed":
                wanted_pages_by_doc.setdefault(candidate.document_id, set()).add(
                    candidate.page_number
                )

    live_chunks_by_page: dict[tuple[str, int], dict[str, ChunkRecord]] = {}
    for doc_id, wanted_pages in wanted_pages_by_doc.items():
        for live_chunk in reader.iter_chunks(document_id=doc_id):
            if live_chunk.collection_id != collection_id:
                raise HybridRetrievalError(
                    f"Repository returned chunk from collection {live_chunk.collection_id!r}, "
                    f"expected {collection_id!r}"
                )
            if live_chunk.page_number in wanted_pages:
                live_chunks_by_page.setdefault((doc_id, live_chunk.page_number), {})[
                    live_chunk.chunk_id
                ] = live_chunk

    evidences: list[RetrievedEvidence] = []
    warnings: list[str] = []

    for candidate in selected:
        key = (candidate.document_id, candidate.page_number)
        page = page_cache[key]

        if page is None:
            page_text = ""
            page_status: Literal["processed", "failed", "missing"] = "missing"
            extraction_method = candidate.extraction_method
            is_partial_page = candidate.is_partial_page
            source_page_verified = False
            _append_unique(
                warnings,
                f"Missing source page for {candidate.document_id} p.{candidate.page_number}; evidence cannot be verified.",
            )
        else:
            page_text = page.text
            page_status = page.status
            extraction_method = page.extraction_method or candidate.extraction_method
            is_partial_page = candidate.is_partial_page or (
                page.status == "processed"
                and bool(page.extraction_method and "partial" in page.extraction_method.lower())
            )
            if page.status == "failed":
                source_page_verified = False
                _append_unique(
                    warnings,
                    f"Source page failed processing for {candidate.document_id} p.{candidate.page_number}; evidence is unverified.",
                )
            else:
                live_chunk = live_chunks_by_page.get(key, {}).get(candidate.source_id)
                if candidate.source_type == "chunk" and (
                    live_chunk is None
                    or live_chunk.chunk_index != candidate.chunk_index
                    or live_chunk.text != candidate.snippet
                ):
                    source_page_verified = False
                    _append_unique(
                        warnings,
                        f"Indexed chunk {candidate.source_id} on {candidate.document_id} p.{candidate.page_number} is missing or modified in current repository; stale evidence cannot be verified.",
                    )
                else:
                    source_page_verified = True
                if is_partial_page:
                    _append_unique(
                        warnings,
                        f"Source page partially extracted for {candidate.document_id} p.{candidate.page_number}; verify full context.",
                    )

        evidences.append(
            RetrievedEvidence(
                collection_id=collection_id,
                document_id=candidate.document_id,
                page_number=candidate.page_number,
                source_id=candidate.source_id,
                source_type=candidate.source_type,
                chunk_index=candidate.chunk_index,
                snippet=candidate.snippet,
                page_text=page_text,
                rrf_score=candidate.rrf_score,
                vector_rank=candidate.vector_rank,
                bm25_rank=candidate.bm25_rank,
                extraction_method=extraction_method,
                is_partial_page=is_partial_page,
                page_status=page_status,
                source_page_verified=source_page_verified,
            )
        )

    return tuple(evidences), tuple(warnings)


class HybridRetriever:
    """Orchestrates vector similarity search, BM25 keyword search, RRF fusion, and page hydration."""

    def __init__(
        self,
        config: IntelligenceConfig,
        *,
        embedding_service: EmbeddingProvider | None = None,
        vector_index: VectorCollectionIndex | None = None,
        bm25_index: BM25CollectionIndex | None = None,
        vector_weight: float | None = None,
        bm25_weight: float | None = None,
        rrf_k: int | None = None,
    ) -> None:
        self._config = config
        self._embedding_service = embedding_service
        self._vector_index = vector_index
        self._bm25_index = bm25_index
        self._default_vector_weight = (
            float(vector_weight) if vector_weight is not None else config.vector_rrf_weight
        )
        self._default_bm25_weight = (
            float(bm25_weight) if bm25_weight is not None else config.bm25_rrf_weight
        )
        self._default_rrf_k = rrf_k if rrf_k is not None else config.rrf_k
        _validate_positive_int("rrf_k", self._default_rrf_k)
        _validate_weights("hybrid", self._default_vector_weight, self._default_bm25_weight)

    async def retrieve(
        self,
        reader: CollectionReader,
        query: str,
        *,
        top_k: int | None = None,
        candidate_k: int | None = None,
        filters: RetrievalFilter | None = None,
        mode: RetrievalMode = "hybrid",
        vector_index: VectorCollectionIndex | None = None,
        bm25_index: BM25CollectionIndex | None = None,
        embedding_service: EmbeddingProvider | None = None,
        vector_weight: float | None = None,
        bm25_weight: float | None = None,
        rrf_k: int | None = None,
        allow_degraded: bool = True,
        check_staleness: bool = True,
    ) -> RetrievalResult:
        """Retrieve ranked, page-hydrated evidence for a collection query."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a nonblank string")
        if filters is not None and not isinstance(filters, RetrievalFilter):
            raise TypeError("filters must be a RetrievalFilter instance or None")

        collection_id = reader.collection_id
        if not isinstance(collection_id, str) or not collection_id.strip():
            raise ValueError("reader.collection_id must be a nonblank string")

        validated_mode = _validate_mode(mode)
        effective_top_k = _validate_positive_int(
            "top_k",
            top_k if top_k is not None else self._config.default_top_k,
        )
        effective_candidate_k = _validate_positive_int(
            "candidate_k",
            candidate_k if candidate_k is not None else max(effective_top_k * 4, 40),
        )
        effective_rrf_k = _validate_positive_int(
            "rrf_k",
            rrf_k if rrf_k is not None else self._default_rrf_k,
        )
        eff_v_weight, eff_b_weight = _validate_weights(
            validated_mode,
            vector_weight if vector_weight is not None else self._default_vector_weight,
            bm25_weight if bm25_weight is not None else self._default_bm25_weight,
        )

        caller_vector = vector_index if vector_index is not None else self._vector_index
        caller_bm25 = bm25_index if bm25_index is not None else self._bm25_index
        active_embedder = (
            embedding_service if embedding_service is not None else self._embedding_service
        )

        # Always fail immediately on cross-collection or configuration mismatches.
        if caller_vector is not None and caller_vector.collection_id != collection_id:
            raise VectorIndexCompatibilityError(
                f"Vector index belongs to collection {caller_vector.collection_id!r}, "
                f"expected {collection_id!r}"
            )
        if caller_bm25 is not None and caller_bm25.collection_id != collection_id:
            raise BM25IndexCompatibilityError(
                f"BM25 index belongs to collection {caller_bm25.collection_id!r}, "
                f"expected {collection_id!r}"
            )
        if validated_mode in ("hybrid", "vector") and caller_vector is not None and active_embedder is not None:
            if caller_vector.embedding_model != active_embedder.model_name:
                raise VectorIndexCompatibilityError(
                    f"Vector index model {caller_vector.embedding_model!r} does not match "
                    f"embedding service model {active_embedder.model_name!r}"
                )
            if (
                caller_vector.dimension > 0
                and caller_vector.dimension != active_embedder.expected_dimension
            ):
                raise VectorIndexCompatibilityError(
                    f"Vector index dimension {caller_vector.dimension} does not match "
                    f"embedding service dimension {active_embedder.expected_dimension}"
                )

        owned_vector: VectorCollectionIndex | None = None
        owned_bm25: BM25CollectionIndex | None = None
        vector_hits: tuple[VectorSearchHit, ...] = ()
        bm25_hits: tuple[BM25SearchHit, ...] = ()
        vector_exc: Exception | None = None
        bm25_exc: Exception | None = None
        vector_fp: str | None = None
        bm25_fp: str | None = None
        warnings: list[str] = []
        engine_errors: list[str] = []

        try:
            if validated_mode in ("hybrid", "vector"):
                try:
                    if active_embedder is None:
                        raise HybridRetrievalError(
                            "Embedding service is required for vector retrieval"
                        )
                    active_vector = caller_vector
                    if active_vector is None:
                        owned_vector = VectorCollectionIndex.load(
                            self._config,
                            collection_id,
                            expected_embedding_model=active_embedder.model_name,
                            expected_dimension=active_embedder.expected_dimension,
                        )
                        active_vector = owned_vector
                    vector_fp = active_vector.corpus_fingerprint
                    if active_vector.unit_count == 0:
                        _append_unique(warnings, "Vector index contains 0 indexed chunks.")
                        vector_hits = ()
                    else:
                        batch = await active_embedder.embed_texts(
                            [query],
                            collection_id=collection_id,
                            operation="embedding_query",
                        )
                        if batch.vectors.ndim != 2 or batch.vectors.shape[0] != 1:
                            raise HybridRetrievalError(
                                f"Expected a single query embedding vector, got shape {batch.vectors.shape!r}"
                            )
                        query_vec = batch.vectors[0]
                        if active_vector.dimension > 0 and query_vec.shape[0] != active_vector.dimension:
                            raise VectorIndexCompatibilityError(
                                f"Query embedding dimension {query_vec.shape[0]} does not match "
                                f"vector index dimension {active_vector.dimension}"
                            )
                        vector_hits = active_vector.search(
                            query_vec,
                            top_k=effective_candidate_k,
                            filters=filters,
                        )
                except asyncio.CancelledError:
                    raise
                except (
                    VectorIndexCompatibilityError,
                    VectorIndexConflictError,
                    BM25IndexCompatibilityError,
                    BM25IndexConflictError,
                ):
                    raise
                except Exception as exc:
                    vector_exc = exc

            if validated_mode in ("hybrid", "bm25"):
                try:
                    active_bm25 = caller_bm25
                    if active_bm25 is None:
                        owned_bm25 = BM25CollectionIndex.load(self._config, collection_id)
                        active_bm25 = owned_bm25
                    bm25_fp = active_bm25.corpus_fingerprint
                    if active_bm25.unit_count == 0:
                        _append_unique(warnings, "BM25 index contains 0 indexed chunks.")
                        bm25_hits = ()
                    else:
                        bm25_hits = active_bm25.search(
                            query,
                            top_k=effective_candidate_k,
                            filters=filters,
                        )
                except asyncio.CancelledError:
                    raise
                except (
                    VectorIndexCompatibilityError,
                    VectorIndexConflictError,
                    BM25IndexCompatibilityError,
                    BM25IndexConflictError,
                ):
                    raise
                except Exception as exc:
                    bm25_exc = exc
        finally:
            if owned_vector is not None:
                owned_vector.close()
            if owned_bm25 is not None:
                owned_bm25.close()

        degraded = False
        if validated_mode == "vector" and vector_exc is not None:
            raise HybridRetrievalError(
                f"Vector retrieval failed for collection {collection_id!r}: {_redact_error(vector_exc)}"
            ) from vector_exc
        if validated_mode == "bm25" and bm25_exc is not None:
            raise HybridRetrievalError(
                f"BM25 retrieval failed for collection {collection_id!r}: {_redact_error(bm25_exc)}"
            ) from bm25_exc
        if validated_mode == "hybrid":
            if vector_exc is not None and bm25_exc is not None:
                raise HybridRetrievalError(
                    f"Both vector and BM25 retrieval failed for collection {collection_id!r}: "
                    f"vector=({_redact_error(vector_exc)}); bm25=({_redact_error(bm25_exc)})"
                ) from vector_exc
            if vector_exc is not None:
                if not allow_degraded:
                    raise HybridRetrievalError(
                        f"Vector retrieval failed in strict hybrid mode for {collection_id!r}: "
                        f"{_redact_error(vector_exc)}"
                    ) from vector_exc
                degraded = True
                engine_errors.append(f"vector: {_redact_error(vector_exc)}")
                _append_unique(
                    warnings,
                    "Vector retrieval failed; returning BM25-only degraded results.",
                )
            elif bm25_exc is not None:
                if not allow_degraded:
                    raise HybridRetrievalError(
                        f"BM25 retrieval failed in strict hybrid mode for {collection_id!r}: "
                        f"{_redact_error(bm25_exc)}"
                    ) from bm25_exc
                degraded = True
                engine_errors.append(f"bm25: {_redact_error(bm25_exc)}")
                _append_unique(
                    warnings,
                    "BM25 retrieval failed; returning vector-only degraded results.",
                )

        fused = fuse_ranked_hits(
            collection_id=collection_id,
            vector_hits=vector_hits,
            bm25_hits=bm25_hits,
            rrf_k=effective_rrf_k,
            vector_weight=eff_v_weight,
            bm25_weight=eff_b_weight,
            mode=validated_mode,
        )
        hydrated_hits, hydration_warnings = hydrate_fused_candidates(
            reader,
            fused,
            top_k=effective_top_k,
        )
        for warning in hydration_warnings:
            _append_unique(warnings, warning)

        index_stale = False
        if vector_fp is not None and bm25_fp is not None and vector_fp != bm25_fp:
            index_stale = True
            _append_unique(
                warnings,
                "Vector and BM25 indexes have differing corpus fingerprints.",
            )

        if check_staleness:
            corpus_fingerprint = compute_corpus_fingerprint(reader)
            if vector_fp is not None and vector_fp != corpus_fingerprint:
                index_stale = True
                _append_unique(
                    warnings,
                    "Vector index is stale relative to the current collection corpus.",
                )
            if bm25_fp is not None and bm25_fp != corpus_fingerprint:
                index_stale = True
                _append_unique(
                    warnings,
                    "BM25 index is stale relative to the current collection corpus.",
                )
        else:
            corpus_fingerprint = vector_fp or bm25_fp or compute_corpus_fingerprint(reader)

        if index_stale and hydrated_hits:
            downgraded: list[RetrievedEvidence] = []
            downgraded_any = False
            for hit in hydrated_hits:
                if hit.source_page_verified:
                    downgraded.append(hit.model_copy(update={"source_page_verified": False}))
                    downgraded_any = True
                else:
                    downgraded.append(hit)
            hydrated_hits = tuple(downgraded)
            if downgraded_any:
                _append_unique(
                    warnings,
                    "Retrieval indexes are stale; returned evidence is marked unverified against current corpus state.",
                )

        return RetrievalResult(
            collection_id=collection_id,
            query=query,
            hits=hydrated_hits,
            index_stale=index_stale,
            corpus_fingerprint=corpus_fingerprint,
            mode=validated_mode,
            degraded=degraded,
            engine_errors=tuple(engine_errors),
            warnings=tuple(warnings),
        )


async def retrieve_evidence(
    reader: CollectionReader,
    config: IntelligenceConfig,
    query: str,
    *,
    embedding_service: EmbeddingProvider | None = None,
    vector_index: VectorCollectionIndex | None = None,
    bm25_index: BM25CollectionIndex | None = None,
    top_k: int | None = None,
    candidate_k: int | None = None,
    filters: RetrievalFilter | None = None,
    mode: RetrievalMode = "hybrid",
    vector_weight: float | None = None,
    bm25_weight: float | None = None,
    rrf_k: int | None = None,
    allow_degraded: bool = True,
    check_staleness: bool = True,
) -> RetrievalResult:
    """Convenience function to execute hybrid, vector, or BM25 retrieval for a collection."""
    retriever = HybridRetriever(
        config,
        embedding_service=embedding_service,
        vector_index=vector_index,
        bm25_index=bm25_index,
        vector_weight=vector_weight,
        bm25_weight=bm25_weight,
        rrf_k=rrf_k,
    )
    return await retriever.retrieve(
        reader,
        query,
        top_k=top_k,
        candidate_k=candidate_k,
        filters=filters,
        mode=mode,
        allow_degraded=allow_degraded,
        check_staleness=check_staleness,
    )
