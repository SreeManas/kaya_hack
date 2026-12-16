"""Tests for Sprint B2.3 RRF hybrid retrieval and page-level evidence hydration."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Literal

import numpy as np
import pytest

from core.config import Config
from core.models import (
    ChunkRecord,
    DocumentRecord,
    FactRecord,
    PageRecord,
    ProcessingCoverage,
    ProcessingError,
    TableRecord,
)
from intelligence.bm25_index import (
    BM25CollectionIndex,
    BM25IndexCompatibilityError,
)
from intelligence.config import IntelligenceConfig
from intelligence.embeddings import EmbeddingBatchResult, normalize_embeddings
from intelligence.hybrid_retrieval import (
    HybridRetrievalError,
    HybridRetriever,
    fuse_ranked_hits,
    retrieve_evidence,
)
from intelligence.schemas import BM25SearchHit, RetrievalFilter, VectorSearchHit
from intelligence.vector_index import (
    VectorCollectionIndex,
    VectorIndexCompatibilityError,
)
from repository.sqlite import PageBundle, SqliteCollectionReader, SqliteRepository


def _make_config(
    tmp_path: Path,
    *,
    rrf_k: int = 60,
    vector_rrf_weight: float = 1.0,
    bm25_rrf_weight: float = 1.0,
) -> IntelligenceConfig:
    core = Config(
        database_path=tmp_path / "ledis.sqlite3",
        upload_dir=tmp_path / "uploads",
        processed_dir=tmp_path / "processed",
        index_dir=tmp_path / "indexes",
        openai_api_key=None,
        openai_model="gpt-4.1-mini",
    )
    return IntelligenceConfig(
        core=core,
        embedding_model="text-embedding-3-small",
        embedding_dimensions=4,
        rrf_k=rrf_k,
        vector_rrf_weight=vector_rrf_weight,
        bm25_rrf_weight=bm25_rrf_weight,
        default_top_k=5,
    )


class _MappingEmbeddingService:
    """Deterministic local embedding stub keyed by exact text substrings."""

    def __init__(
        self,
        *,
        vectors_by_substring: dict[str, list[float]] | None = None,
        model_name: str = "text-embedding-3-small",
        dimension: int = 4,
        fail_with: BaseException | None = None,
    ) -> None:
        self.model_name = model_name
        self.expected_dimension = dimension
        self._mapping = dict(vectors_by_substring or {})
        self._fail_with = fail_with
        self.calls: list[list[str]] = []

    def _vector_for(self, text: str) -> list[float]:
        for needle, raw_vec in self._mapping.items():
            if needle.lower() in text.lower():
                return raw_vec
        # Neutral orthogonal fallback vector
        vec = [0.0] * self.expected_dimension
        vec[-1] = 1.0
        return vec

    async def embed_texts(
        self,
        texts: Sequence[str],
        *,
        model: str | None = None,
        dimensions: int | None = None,
        collection_id: str | None = None,
        operation: str = "embeddings",
    ) -> EmbeddingBatchResult:
        del model, dimensions, collection_id, operation
        text_list = list(texts)
        self.calls.append(text_list)
        if self._fail_with is not None:
            raise self._fail_with
        if not text_list:
            return EmbeddingBatchResult(
                vectors=np.empty((0, self.expected_dimension), dtype=np.float32),
                model=self.model_name,
                dimension=self.expected_dimension,
                prompt_tokens=0,
                usage_known=True,
                estimated_cost_usd=0.0,
                cost_known=True,
            )
        raw = np.asarray([self._vector_for(t) for t in text_list], dtype=np.float32)
        normed = normalize_embeddings(raw)
        return EmbeddingBatchResult(
            vectors=normed,
            model=self.model_name,
            dimension=self.expected_dimension,
            prompt_tokens=len(text_list) * 4,
            usage_known=True,
            estimated_cost_usd=0.0,
            cost_known=True,
        )


def _bundle(
    collection_id: str,
    doc_id: str,
    page_number: int,
    chunks: list[tuple[str, int, str]],
    *,
    status: Literal["processed", "failed"] = "processed",
    extraction_method: str | None = "pymupdf",
    page_text: str | None = None,
    errors: list[ProcessingError] | None = None,
) -> PageBundle:
    return PageBundle(
        page=PageRecord(
            collection_id=collection_id,
            document_id=doc_id,
            page_number=page_number,
            status=status,
            text=page_text if page_text is not None else "\n".join(c[2] for c in chunks),
            extraction_method=extraction_method,
        ),
        chunks=tuple(
            ChunkRecord(
                collection_id=collection_id,
                document_id=doc_id,
                page_number=page_number,
                chunk_id=chunk_id,
                chunk_index=chunk_index,
                text=text,
            )
            for chunk_id, chunk_index, text in chunks
        ),
        errors=tuple(errors or ()),
    )


def _seed(
    repo: SqliteRepository,
    collection_id: str,
    bundles: list[PageBundle],
    errors: list[ProcessingError] | None = None,
) -> None:
    doc_ids = sorted({b.page.document_id for b in bundles})
    docs = [
        DocumentRecord(
            collection_id=collection_id,
            document_id=doc_id,
            source_path=f"/tmp/{doc_id}.pdf",
            page_count=max(b.page.page_number for b in bundles if b.page.document_id == doc_id),
        )
        for doc_id in doc_ids
    ]
    repo.register_collection(collection_id, documents=docs, errors=errors or ())
    if bundles:
        repo.replace_page_bundles(bundles)


class _SpyReader:
    """Wraps a CollectionReader or static data to count get_page lookups and test missing/failed pages."""

    def __init__(
        self,
        collection_id: str,
        *,
        chunks: list[ChunkRecord],
        pages: dict[tuple[str, int], PageRecord] | None = None,
        errors: list[ProcessingError] | None = None,
    ) -> None:
        self._collection_id = collection_id
        self._chunks = list(chunks)
        self._pages = dict(pages or {})
        self._errors = list(errors or [])
        self.get_page_calls: list[tuple[str, int]] = []

    @property
    def collection_id(self) -> str:
        return self._collection_id

    def iter_documents(self) -> Iterator[DocumentRecord]:
        return iter(())

    def iter_pages(self, document_id: str | None = None) -> Iterator[PageRecord]:
        return iter(
            p for p in self._pages.values() if document_id is None or p.document_id == document_id
        )

    def get_page(self, document_id: str, page_number: int) -> PageRecord:
        self.get_page_calls.append((document_id, page_number))
        key = (document_id, page_number)
        if key not in self._pages:
            raise KeyError(key)
        return self._pages[key]

    def iter_tables(self, document_id: str | None = None, page_number: int | None = None) -> Iterator[TableRecord]:
        return iter(())

    def iter_facts(self, document_id: str | None = None, page_number: int | None = None) -> Iterator[FactRecord]:
        return iter(())

    def iter_chunks(self, document_id: str | None = None, page_number: int | None = None) -> Iterator[ChunkRecord]:
        for c in self._chunks:
            if document_id is not None and c.document_id != document_id:
                continue
            if page_number is not None and c.page_number != page_number:
                continue
            yield c

    def iter_errors(self, document_id: str | None = None) -> Iterator[ProcessingError]:
        for e in self._errors:
            if document_id is not None and e.document_id != document_id:
                continue
            yield e

    def get_coverage(self) -> ProcessingCoverage:
        return ProcessingCoverage(collection_id=self._collection_id)


def test_rrf_hand_calculated_scores_dedup_by_chunk_id_and_independent_ranks() -> None:
    """Verify exact RRF formula, deduplication by chunk_id (never snippet text), and rank preservation."""
    col = "col-rrf"
    v_hits = (
        VectorSearchHit(
            collection_id=col,
            document_id="doc-1",
            page_number=1,
            chunk_id="shared-top",
            chunk_index=0,
            source_id="shared-top",
            score=0.95,
            rank=1,
            snippet="Revenue increased cleanly.",
        ),
        VectorSearchHit(
            collection_id=col,
            document_id="doc-1",
            page_number=2,
            chunk_id="vec-only",
            chunk_index=0,
            source_id="vec-only",
            score=0.80,
            rank=2,
            snippet="Identical boilerplate note.",
        ),
        VectorSearchHit(
            collection_id=col,
            document_id="doc-2",
            page_number=1,
            chunk_id="same-snippet-different-id",
            chunk_index=1,
            source_id="same-snippet-different-id",
            score=0.70,
            rank=3,
            snippet="Identical boilerplate note.",
        ),
    )
    b_hits = (
        BM25SearchHit(
            collection_id=col,
            document_id="doc-2",
            page_number=3,
            chunk_id="bm25-only",
            chunk_index=0,
            source_id="bm25-only",
            bm25_score=-4.5,
            score=4.5,
            rank=1,
            snippet="Covenant default trigger clause.",
        ),
        BM25SearchHit(
            collection_id=col,
            document_id="doc-1",
            page_number=1,
            chunk_id="shared-top",
            chunk_index=0,
            source_id="shared-top",
            bm25_score=-3.1,
            score=3.1,
            rank=2,
            snippet="Revenue increased cleanly.",
        ),
    )

    fused = fuse_ranked_hits(
        collection_id=col,
        vector_hits=v_hits,
        bm25_hits=b_hits,
        rrf_k=60,
        vector_weight=1.0,
        bm25_weight=1.0,
    )

    # 4 unique chunk_ids even though 2 distinct chunk_ids share identical snippet text!
    assert [c.chunk_id for c in fused] == [
        "shared-top",
        "bm25-only",
        "vec-only",
        "same-snippet-different-id",
    ]

    by_id = {c.chunk_id: c for c in fused}
    assert by_id["shared-top"].vector_rank == 1
    assert by_id["shared-top"].bm25_rank == 2
    assert by_id["shared-top"].rrf_score == pytest.approx((1.0 / 61.0) + (1.0 / 62.0))

    assert by_id["bm25-only"].vector_rank is None
    assert by_id["bm25-only"].bm25_rank == 1
    assert by_id["bm25-only"].rrf_score == pytest.approx(1.0 / 61.0)

    assert by_id["vec-only"].vector_rank == 2
    assert by_id["vec-only"].bm25_rank is None
    assert by_id["vec-only"].rrf_score == pytest.approx(1.0 / 62.0)

    assert by_id["same-snippet-different-id"].vector_rank == 3
    assert by_id["same-snippet-different-id"].bm25_rank is None
    assert by_id["same-snippet-different-id"].rrf_score == pytest.approx(1.0 / 63.0)


def test_rrf_deterministic_tie_breaking() -> None:
    col = "col-tie"
    v_hits = (
        VectorSearchHit(
            collection_id=col,
            document_id="doc-b",
            page_number=2,
            chunk_id="chunk-z",
            chunk_index=0,
            source_id="chunk-z",
            score=0.9,
            rank=1,
            snippet="Vector top hit.",
        ),
    )
    b_hits = (
        BM25SearchHit(
            collection_id=col,
            document_id="doc-a",
            page_number=1,
            chunk_id="chunk-a",
            chunk_index=0,
            source_id="chunk-a",
            bm25_score=-2.0,
            score=2.0,
            rank=1,
            snippet="BM25 top hit.",
        ),
    )

    # Equal weights + equal rank=1 => exact tie on rrf_score and min_component_rank (1).
    # Deterministic tie-break favors vector_rank first, consistently across reversed call order.
    fused_a = fuse_ranked_hits(collection_id=col, vector_hits=v_hits, bm25_hits=b_hits, rrf_k=60)
    assert [c.chunk_id for c in fused_a] == ["chunk-z", "chunk-a"]

    # Weighted RRF flips winner cleanly.
    fused_weighted = fuse_ranked_hits(
        collection_id=col,
        vector_hits=v_hits,
        bm25_hits=b_hits,
        rrf_k=20,
        vector_weight=0.5,
        bm25_weight=1.5,
    )
    assert [c.chunk_id for c in fused_weighted] == ["chunk-a", "chunk-z"]
    assert fused_weighted[0].rrf_score == pytest.approx(1.5 / 21.0)
    assert fused_weighted[1].rrf_score == pytest.approx(0.5 / 21.0)


def test_hybrid_modes_autoload_and_evidence_hydration(tmp_path: Path) -> None:
    config = _make_config(tmp_path, rrf_k=60, vector_rrf_weight=1.0, bm25_rrf_weight=1.0)
    repo = SqliteRepository(config.core)
    _seed(
        repo,
        "col-mix",
        [
            _bundle(
                "col-mix",
                "doc-10k",
                1,
                [
                    ("c-overlap", 0, "Liquidity covenant compliance $1,250.50 on 2025-03-31."),
                    ("c-vec-bias", 1, "Cash flow management narrative commentary."),
                ],
                page_text="Full audited page 1 text: Liquidity covenant compliance $1,250.50 on 2025-03-31.",
            ),
            _bundle(
                "col-mix",
                "doc-note",
                2,
                [
                    ("c-num", 0, "Exact penalty schedule 250bps applies after 2025-03-31."),
                ],
                page_text="Full audited page 2 text: Exact penalty schedule 250bps applies after 2025-03-31.",
            ),
        ],
    )

    embedder = _MappingEmbeddingService(
        vectors_by_substring={
            "liquidity covenant compliance": [1.0, 0.0, 0.0, 0.0],
            "cash flow management": [0.95, 0.1, 0.0, 0.0],
            "250bps": [0.2, 0.9, 0.0, 0.0],
            "liquidity": [1.0, 0.0, 0.0, 0.0],
        }
    )
    reader = SqliteCollectionReader("col-mix", config=config.core)

    with asyncio.run(VectorCollectionIndex.build_from_reader(reader, embedder, config)):
        pass
    with BM25CollectionIndex.build_from_reader(reader, config):
        pass

    embedder.calls.clear()

    # 1. BM25-only mode: zero embedding API calls and preserves exact numerical hits.
    bm25_res = asyncio.run(
        retrieve_evidence(
            reader,
            config,
            "250bps 2025-03-31",
            embedding_service=embedder,
            mode="bm25",
            top_k=2,
        )
    )
    assert embedder.calls == []
    assert bm25_res.mode == "bm25"
    assert bm25_res.degraded is False
    assert [h.source_id for h in bm25_res.hits] == ["c-num", "c-overlap"]
    assert all(h.vector_rank is None for h in bm25_res.hits)
    assert bm25_res.hits[0].bm25_rank == 1
    assert bm25_res.hits[0].page_text == "Full audited page 2 text: Exact penalty schedule 250bps applies after 2025-03-31."
    assert bm25_res.hits[0].source_page_verified is True

    # 2. Vector-only mode: ignores BM25 and ranks semantic similarity.
    vec_res = asyncio.run(
        retrieve_evidence(
            reader,
            config,
            "liquidity",
            embedding_service=embedder,
            mode="vector",
            top_k=2,
        )
    )
    assert len(embedder.calls) == 1
    assert vec_res.mode == "vector"
    assert [h.source_id for h in vec_res.hits] == ["c-overlap", "c-vec-bias"]
    assert all(h.bm25_rank is None for h in vec_res.hits)
    assert [h.vector_rank for h in vec_res.hits] == [1, 2]

    # 3. Hybrid auto-loaded mode: overlaps merged once with both ranks & exact RRF math.
    hyb_res = asyncio.run(
        retrieve_evidence(
            reader,
            config,
            "liquidity",
            embedding_service=embedder,
            mode="hybrid",
            top_k=5,
        )
    )
    assert hyb_res.mode == "hybrid"
    assert hyb_res.degraded is False
    assert hyb_res.index_stale is False
    assert hyb_res.hits[0].source_id == "c-overlap"
    assert hyb_res.hits[0].vector_rank == 1
    assert hyb_res.hits[0].bm25_rank == 1
    assert hyb_res.hits[0].rrf_score == pytest.approx(2.0 / 61.0)
    assert hyb_res.hits[0].source_page_verified is True
    assert len({h.source_id for h in hyb_res.hits}) == len(hyb_res.hits)


def test_hybrid_numerical_query_rescued_by_bm25_and_metadata_filtering(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    repo = SqliteRepository(config.core)
    _seed(
        repo,
        "col-sec",
        [
            _bundle(
                "col-sec",
                "doc-1",
                1,
                [("c-semantic", 0, "General financial accounting methodology overview")],
                extraction_method="pymupdf",
            ),
            _bundle(
                "col-sec",
                "doc-2",
                4,
                [("c-code", 0, "Contract schedule ID ASC-606-B cap $1,250.50 rate 14.5%")],
                extraction_method="tesseract",
            ),
        ],
    )
    embedder = _MappingEmbeddingService(
        vectors_by_substring={
            "general financial": [1.0, 0.0, 0.0, 0.0],
            "asc-606-b": [0.0, 1.0, 0.0, 0.0],
            "contract": [0.9, 0.1, 0.0, 0.0],
        }
    )
    reader = SqliteCollectionReader("col-sec", config=config.core)
    vec_idx = asyncio.run(VectorCollectionIndex.build_from_reader(reader, embedder, config))
    bm25_idx = BM25CollectionIndex.build_from_reader(reader, config)
    try:
        # Query vector points closer to c-semantic while exact ID/dollar amount only matches c-code in BM25.
        res = asyncio.run(
            retrieve_evidence(
                reader,
                config,
                "ASC-606-B $1,250.50 14.5%",
                embedding_service=_MappingEmbeddingService(
                    vectors_by_substring={"asc-606-b": [1.0, 0.0, 0.0, 0.0]}
                ),
                vector_index=vec_idx,
                bm25_index=bm25_idx,
                bm25_weight=1.5,
                vector_weight=1.0,
                top_k=5,
            )
        )
        assert res.hits[0].source_id == "c-code"
        assert res.hits[0].bm25_rank == 1

        # Consistent RetrievalFilter across both engines limits to doc-1 / pymupdf.
        filtered = asyncio.run(
            retrieve_evidence(
                reader,
                config,
                "financial ASC-606-B",
                embedding_service=embedder,
                vector_index=vec_idx,
                bm25_index=bm25_idx,
                filters=RetrievalFilter(
                    document_ids=("doc-1",),
                    min_page=1,
                    max_page=2,
                    extraction_methods=("pymupdf",),
                ),
                top_k=5,
            )
        )
        assert [h.source_id for h in filtered.hits] == ["c-semantic"]
    finally:
        vec_idx.close()
        bm25_idx.close()


def test_hybrid_collection_isolation_and_strict_compatibility_errors(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    repo = SqliteRepository(config.core)
    _seed(repo, "col-a", [_bundle("col-a", "d1", 1, [("a1", 0, "Alpha covenant note")])])
    _seed(repo, "col-b", [_bundle("col-b", "d1", 1, [("b1", 0, "Beta covenant note")])])

    embedder = _MappingEmbeddingService(vectors_by_substring={"covenant": [1.0, 0.0, 0.0, 0.0]})
    reader_a = SqliteCollectionReader("col-a", config=config.core)
    reader_b = SqliteCollectionReader("col-b", config=config.core)

    vec_a = asyncio.run(VectorCollectionIndex.build_from_reader(reader_a, embedder, config))
    bm25_b = BM25CollectionIndex.build_from_reader(reader_b, config)
    try:
        # Cross-collection BM25 index passed to col-a MUST fail loudly even with allow_degraded=True.
        with pytest.raises(BM25IndexCompatibilityError):
            asyncio.run(
                retrieve_evidence(
                    reader_a,
                    config,
                    "covenant",
                    embedding_service=embedder,
                    vector_index=vec_a,
                    bm25_index=bm25_b,
                    allow_degraded=True,
                )
            )

        # Cross-collection Vector index passed to col-b MUST fail loudly even with allow_degraded=True.
        with pytest.raises(VectorIndexCompatibilityError):
            asyncio.run(
                retrieve_evidence(
                    reader_b,
                    config,
                    "covenant",
                    embedding_service=embedder,
                    vector_index=vec_a,
                    bm25_index=bm25_b,
                    allow_degraded=True,
                )
            )

        # Incompatible embedding model MUST raise VectorIndexCompatibilityError cleanly.
        wrong_model_embedder = _MappingEmbeddingService(
            model_name="text-embedding-3-large",
            dimension=4,
        )
        with pytest.raises(VectorIndexCompatibilityError):
            asyncio.run(
                retrieve_evidence(
                    reader_a,
                    config,
                    "covenant",
                    embedding_service=wrong_model_embedder,
                    vector_index=vec_a,
                    allow_degraded=True,
                )
            )
    finally:
        vec_a.close()
        bm25_b.close()


def test_hybrid_partial_failure_degraded_vs_strict_and_cancellation(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    repo = SqliteRepository(config.core)
    _seed(
        repo,
        "col-fail",
        [_bundle("col-fail", "doc-1", 1, [("c1", 0, "Covenant compliance liquidity reserve")])],
    )
    reader = SqliteCollectionReader("col-fail", config=config.core)
    good_embedder = _MappingEmbeddingService(vectors_by_substring={"covenant": [1.0, 0.0, 0.0, 0.0]})
    vec_idx = asyncio.run(VectorCollectionIndex.build_from_reader(reader, good_embedder, config))
    bm25_idx = BM25CollectionIndex.build_from_reader(reader, config)

    try:
        # 1. Vector embedding fails with leaked key in exception -> degraded mode redacts secret and falls back to BM25.
        failing_embedder = _MappingEmbeddingService(
            fail_with=RuntimeError("Upstream HTTP 503 for sk-supersecretkey123 Bearer tok_abc")
        )
        degraded_res = asyncio.run(
            retrieve_evidence(
                reader,
                config,
                "covenant",
                embedding_service=failing_embedder,
                vector_index=vec_idx,
                bm25_index=bm25_idx,
                allow_degraded=True,
            )
        )
        assert degraded_res.degraded is True
        assert degraded_res.mode == "hybrid"
        assert [h.source_id for h in degraded_res.hits] == ["c1"]
        assert degraded_res.hits[0].vector_rank is None
        assert degraded_res.hits[0].bm25_rank == 1
        assert len(degraded_res.engine_errors) == 1
        assert "vector:" in degraded_res.engine_errors[0]
        assert "sk-supersecretkey123" not in degraded_res.engine_errors[0]
        assert "tok_abc" not in degraded_res.engine_errors[0]
        assert "[REDACTED]" in degraded_res.engine_errors[0]

        # 2. Strict mode rejects single-engine failure.
        with pytest.raises(HybridRetrievalError):
            asyncio.run(
                retrieve_evidence(
                    reader,
                    config,
                    "covenant",
                    embedding_service=failing_embedder,
                    vector_index=vec_idx,
                    bm25_index=bm25_idx,
                    allow_degraded=False,
                )
            )

        # 3. Single-engine vector mode raises HybridRetrievalError when vector fails.
        with pytest.raises(HybridRetrievalError):
            asyncio.run(
                retrieve_evidence(
                    reader,
                    config,
                    "covenant",
                    embedding_service=failing_embedder,
                    vector_index=vec_idx,
                    mode="vector",
                    allow_degraded=True,
                )
            )

        # 4. BM25 missing index -> hybrid degraded falls back to vector cleanly; both missing raises.
        degraded_vec = asyncio.run(
            retrieve_evidence(
                reader,
                config,
                "covenant",
                embedding_service=good_embedder,
                vector_index=vec_idx,
                bm25_index=None,
                allow_degraded=True,
            )
        )
        # Wait: bm25_index exists on disk because we built it; verify missing on a collection without BM25 on disk!
        assert degraded_vec.degraded is False  # auto-loaded bm25_index from disk succeeded!

        _seed(repo, "col-vec-only-disk", [_bundle("col-vec-only-disk", "d1", 1, [("v1", 0, "Liquidity covenant text")])])
        reader_v = SqliteCollectionReader("col-vec-only-disk", config=config.core)
        with asyncio.run(VectorCollectionIndex.build_from_reader(reader_v, good_embedder, config)) as vv:
            degraded_from_missing_bm25 = asyncio.run(
                retrieve_evidence(
                    reader_v,
                    config,
                    "covenant",
                    embedding_service=good_embedder,
                    vector_index=vv,
                    allow_degraded=True,
                )
            )
            assert degraded_from_missing_bm25.degraded is True
            assert [h.source_id for h in degraded_from_missing_bm25.hits] == ["v1"]
            assert any("bm25:" in e for e in degraded_from_missing_bm25.engine_errors)

        # 5. Both fail -> HybridRetrievalError.
        with pytest.raises(HybridRetrievalError):
            asyncio.run(
                retrieve_evidence(
                    reader_v,
                    config,
                    "covenant",
                    embedding_service=failing_embedder,
                    allow_degraded=True,
                )
            )

        # 6. Cancellation must propagate immediately and never be downgraded.
        cancelling_embedder = _MappingEmbeddingService(fail_with=asyncio.CancelledError())
        with pytest.raises(asyncio.CancelledError):
            asyncio.run(
                retrieve_evidence(
                    reader,
                    config,
                    "covenant",
                    embedding_service=cancelling_embedder,
                    vector_index=vec_idx,
                    bm25_index=bm25_idx,
                    allow_degraded=True,
                )
            )
    finally:
        vec_idx.close()
        bm25_idx.close()


def test_hybrid_hydration_dedups_get_page_and_handles_missing_failed_partial_pages(
    tmp_path: Path,
) -> None:
    config = _make_config(tmp_path)
    chunks = [
        ChunkRecord(
            collection_id="col-hyd",
            document_id="doc-1",
            page_number=1,
            chunk_id="c-same-page-1",
            chunk_index=0,
            text="Processed partial equity covenant section A",
        ),
        ChunkRecord(
            collection_id="col-hyd",
            document_id="doc-1",
            page_number=1,
            chunk_id="c-same-page-2",
            chunk_index=1,
            text="Processed partial equity covenant section B",
        ),
        ChunkRecord(
            collection_id="col-hyd",
            document_id="doc-1",
            page_number=2,
            chunk_id="c-failed-page",
            chunk_index=0,
            text="Failed OCR equity covenant note",
        ),
        ChunkRecord(
            collection_id="col-hyd",
            document_id="doc-1",
            page_number=3,
            chunk_id="c-missing-page",
            chunk_index=0,
            text="Orphan chunk equity covenant without page",
        ),
    ]
    pages = {
        ("doc-1", 1): PageRecord(
            collection_id="col-hyd",
            document_id="doc-1",
            page_number=1,
            status="processed",
            text="Authoritative Page 1 Text",
            extraction_method="pymupdf+ocr_partial",
        ),
        ("doc-1", 2): PageRecord(
            collection_id="col-hyd",
            document_id="doc-1",
            page_number=2,
            status="failed",
            text="Corrupt OCR text",
            extraction_method="tesseract",
        ),
    }
    errors = [
        ProcessingError(
            collection_id="col-hyd",
            error_id="err-partial",
            document_id="doc-1",
            page_number=1,
            stage="ocr",
            message="Partial OCR warning",
        )
    ]
    spy_reader = _SpyReader("col-hyd", chunks=chunks, pages=pages, errors=errors)

    bm25_idx = BM25CollectionIndex.build_from_reader(spy_reader, config)
    try:
        # Build step above also inspected pages; clear call trace before retrieval!
        spy_reader.get_page_calls.clear()
        res = asyncio.run(
            retrieve_evidence(
                spy_reader,
                config,
                "equity covenant",
                bm25_index=bm25_idx,
                mode="bm25",
                top_k=10,
                check_staleness=False,
            )
        )
        # Page 1 has 2 matching chunks, yet get_page(('doc-1', 1)) is called only ONCE during hydration!
        assert spy_reader.get_page_calls.count(("doc-1", 1)) == 1
        assert len(res.hits) == 4

        by_id = {h.source_id: h for h in res.hits}
        assert by_id["c-same-page-1"].page_status == "processed"
        assert by_id["c-same-page-1"].source_page_verified is True
        assert by_id["c-same-page-1"].is_partial_page is True
        assert by_id["c-same-page-1"].page_text == "Authoritative Page 1 Text"

        assert by_id["c-failed-page"].page_status == "failed"
        assert by_id["c-failed-page"].source_page_verified is False

        assert by_id["c-missing-page"].page_status == "missing"
        assert by_id["c-missing-page"].page_text == ""
        assert by_id["c-missing-page"].source_page_verified is False

        joined_warnings = " | ".join(res.warnings).lower()
        assert "partially extracted" in joined_warnings
        assert "failed processing" in joined_warnings
        assert "missing source page" in joined_warnings
    finally:
        bm25_idx.close()


def test_hybrid_empty_indexes_no_results_and_staleness_detection(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    repo = SqliteRepository(config.core)
    _seed(repo, "col-empty-h", [])
    empty_reader = SqliteCollectionReader("col-empty-h", config=config.core)
    embedder = _MappingEmbeddingService(vectors_by_substring={"alpha": [1.0, 0.0, 0.0, 0.0]})

    vec_empty = asyncio.run(VectorCollectionIndex.build_from_reader(empty_reader, embedder, config))
    bm25_empty = BM25CollectionIndex.build_from_reader(empty_reader, config)
    try:
        empty_res = asyncio.run(
            retrieve_evidence(
                empty_reader,
                config,
                "alpha",
                embedding_service=embedder,
                vector_index=vec_empty,
                bm25_index=bm25_empty,
            )
        )
        # Empty vector index does not make unnecessary query embedding API calls.
        assert embedder.calls == []
        assert empty_res.hits == ()
        assert empty_res.degraded is False
        assert empty_res.index_stale is False
    finally:
        vec_empty.close()
        bm25_empty.close()

    # Non-empty index staleness detection when repository mutates after indexing.
    _seed(repo, "col-stale", [_bundle("col-stale", "d1", 1, [("s1", 0, "Initial liquidity baseline")])])
    reader_stale = SqliteCollectionReader("col-stale", config=config.core)
    retriever = HybridRetriever(config, embedding_service=embedder)

    with (
        asyncio.run(VectorCollectionIndex.build_from_reader(reader_stale, embedder, config)),
        BM25CollectionIndex.build_from_reader(reader_stale, config),
    ):
        pass

    repo.replace_page_bundles(
        [_bundle("col-stale", "d1", 1, [("s1-v2", 0, "Updated liquidity amendment")])]
    )
    stale_bm25_none = asyncio.run(
        retriever.retrieve(reader_stale, "unmatchedterm", mode="bm25", top_k=5)
    )
    assert stale_bm25_none.hits == ()
    assert stale_bm25_none.degraded is False
    assert stale_bm25_none.index_stale is True
    assert any("stale" in w.lower() for w in stale_bm25_none.warnings)

    stale_hybrid = asyncio.run(retriever.retrieve(reader_stale, "liquidity", top_k=5))
    assert stale_hybrid.index_stale is True
    assert stale_hybrid.degraded is False
    assert all(not h.source_page_verified for h in stale_hybrid.hits)
    assert any("stale" in w.lower() for w in stale_hybrid.warnings)

    with pytest.raises(ValueError, match="nonblank"):
        asyncio.run(retriever.retrieve(reader_stale, "   "))


def test_hybrid_stale_index_never_marks_results_verified_and_detects_disagreement(
    tmp_path: Path,
) -> None:
    config = _make_config(tmp_path)
    repo = SqliteRepository(config.core)
    _seed(
        repo,
        "col-disagree",
        [
            _bundle(
                "col-disagree",
                "doc-1",
                1,
                [("c-v1", 0, "Initial debt covenant $100M ratio clause")],
                page_text="Initial debt covenant $100M ratio clause",
            )
        ],
    )
    embedder = _MappingEmbeddingService(
        vectors_by_substring={
            "covenant": [1.0, 0.0, 0.0, 0.0],
            "debt": [0.95, 0.05, 0.0, 0.0],
            "equity": [0.9, 0.1, 0.0, 0.0],
        }
    )
    reader = SqliteCollectionReader("col-disagree", config=config.core)

    with (
        asyncio.run(VectorCollectionIndex.build_from_reader(reader, embedder, config)),
        BM25CollectionIndex.build_from_reader(reader, config),
    ):
        pass

    # Add doc-2 and update ONLY BM25 index -> vector and BM25 fingerprints now disagree!
    repo.upsert_documents(
        [
            DocumentRecord(
                collection_id="col-disagree",
                document_id="doc-2",
                source_path="/tmp/doc-2.pdf",
                page_count=1,
            )
        ]
    )
    repo.replace_page_bundle(
        _bundle(
            "col-disagree",
            "doc-2",
            1,
            [("c-v2", 0, "Incremental equity covenant $200M threshold")],
            page_text="Incremental equity covenant $200M threshold",
        )
    )
    with BM25CollectionIndex.update_from_reader(reader, config):
        pass

    # 1. check_staleness=True detects both fingerprint disagreement and vector staleness against reader.
    res_checked = asyncio.run(
        retrieve_evidence(
            reader,
            config,
            "covenant",
            embedding_service=embedder,
            mode="hybrid",
            top_k=5,
            check_staleness=True,
        )
    )
    assert res_checked.index_stale is True
    assert len(res_checked.hits) == 2
    assert all(not h.source_page_verified for h in res_checked.hits)
    joined_warnings = " | ".join(res_checked.warnings).lower()
    assert "differing corpus fingerprints" in joined_warnings
    assert "vector index is stale" in joined_warnings

    # 2. check_staleness=False still catches differing vector/BM25 fingerprints and refuses verified status.
    res_unchecked = asyncio.run(
        retrieve_evidence(
            reader,
            config,
            "covenant",
            embedding_service=embedder,
            mode="hybrid",
            top_k=5,
            check_staleness=False,
        )
    )
    assert res_unchecked.index_stale is True
    assert len(res_unchecked.hits) == 2
    assert all(not h.source_page_verified for h in res_unchecked.hits)
    assert any("differing corpus fingerprints" in w.lower() for w in res_unchecked.warnings)

    # 3. Direct replacement of page chunk without rebuilding either index renders stale snippet unverified.
    repo.replace_page_bundle(
        _bundle(
            "col-disagree",
            "doc-1",
            1,
            [("c-v1-new", 0, "Restated debt covenant $900M ratio clause")],
            page_text="Restated debt covenant $900M ratio clause",
        )
    )
    with BM25CollectionIndex.update_from_reader(reader, config):
        pass
    # Query vector-only using stale vector index whose chunk c-v1 no longer exists in doc-1.
    stale_vec = asyncio.run(
        retrieve_evidence(
            reader,
            config,
            "debt",
            embedding_service=embedder,
            mode="vector",
            top_k=5,
            check_staleness=True,
        )
    )
    assert stale_vec.index_stale is True
    assert len(stale_vec.hits) == 1
    assert stale_vec.hits[0].source_id == "c-v1"
    assert stale_vec.hits[0].source_page_verified is False
    assert any("missing or modified" in w.lower() for w in stale_vec.warnings)


def test_config_rrf_weights_schema_validation_and_package_exports() -> None:
    import intelligence
    from pydantic import ValidationError
    from intelligence.schemas import RetrievedEvidence

    assert "BM25CollectionIndex" in intelligence.__all__
    assert "HybridRetriever" in intelligence.__all__
    assert "retrieve_evidence" in intelligence.__all__
    assert hasattr(intelligence, "BM25SearchHit")

    default_cfg = IntelligenceConfig()
    assert default_cfg.vector_rrf_weight == 1.0
    assert default_cfg.bm25_rrf_weight == 1.0

    env_cfg = IntelligenceConfig.from_env(
        {"LEDIS_VECTOR_RRF_WEIGHT": "1.25", "LEDIS_BM25_RRF_WEIGHT": "0.75"}
    )
    assert env_cfg.vector_rrf_weight == 1.25
    assert env_cfg.bm25_rrf_weight == 0.75

    for bad_kwargs in (
        {"vector_rrf_weight": -0.1},
        {"bm25_rrf_weight": -1.0},
        {"vector_rrf_weight": 0.0, "bm25_rrf_weight": 0.0},
        {"vector_rrf_weight": float("nan")},
    ):
        with pytest.raises(ValidationError):
            IntelligenceConfig(**bad_kwargs)

    for bad_status in ("missing", "failed"):
        with pytest.raises(ValidationError):
            RetrievedEvidence(
                collection_id="c1",
                document_id="d1",
                page_number=1,
                source_id="ch1",
                source_type="chunk",
                snippet="Revenue 100",
                rrf_score=0.01,
                page_status=bad_status,  # type: ignore[arg-type]
                source_page_verified=True,
            )

    with pytest.raises(ValueError, match="rrf_k"):
        fuse_ranked_hits(collection_id="c1", rrf_k=0)
    with pytest.raises(ValueError, match="mode"):
        fuse_ranked_hits(collection_id="c1", mode="invalid")  # type: ignore[arg-type]

