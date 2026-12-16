"""Comprehensive deterministic tests for Developer B FAISS VectorCollectionIndex."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import multiprocessing
import os
import shutil
import sqlite3
import tracemalloc
from collections.abc import Iterable, Iterator
from dataclasses import dataclass

import faiss
import numpy as np
import pytest

from core.config import Config
from core.models import ChunkRecord, DocumentRecord, PageRecord, ProcessingError
from intelligence.config import IntelligenceConfig
from intelligence.embeddings import EmbeddedChunkBatch, EmbeddingBatchResult, OpenAIEmbeddingService
from intelligence.schemas import RetrievalFilter, VectorSearchHit
from intelligence.vector_index import (
    LEGACY_VECTOR_INDEX_FORMAT_VERSION,
    VECTOR_INDEX_FORMAT_VERSION,
    ActiveGenerationPointer,
    CorruptVectorIndexError,
    StaleVectorIndexWriteError,
    VectorChunkMetadata,
    VectorCollectionIndex,
    VectorIndexCompatibilityError,
    VectorIndexConflictError,
    VectorIndexError,
    VectorIndexManifest,
    VectorIndexNotFoundError,
    build_or_load_vector_index,
    collection_vector_index_dir,
    compute_corpus_fingerprint,
    fetch_source_page,
    search_vector_index,
)
from repository.sqlite import PageBundle, SqliteCollectionReader, SqliteRepository


def _make_config(
    tmp_path,
    *,
    embedding_model: str = "test-embed-4d",
    embedding_dimensions: int | None = 4,
    batch_size: int = 2,
) -> IntelligenceConfig:
    core = Config(
        database_path=tmp_path / "db" / "ledis.sqlite3",
        processed_dir=tmp_path / "processed",
        index_dir=tmp_path / "indexes",
        openai_api_key="sk-test-vector-index",  # type: ignore[arg-type]
        openai_model="gpt-4o-mini",
    )
    return IntelligenceConfig(
        core=core,
        embedding_model=embedding_model,
        embedding_dimensions=embedding_dimensions,
        embedding_batch_size=batch_size,
    )


def _deterministic_vec(text: str, dim: int = 4) -> np.ndarray:
    lowered = text.lower()
    if "revenue" in lowered or "ebitda" in lowered:
        raw = np.array([1.0, 0.1, 0.0, 0.0], dtype=np.float64)
    elif "covenant" in lowered or "debt" in lowered:
        raw = np.array([0.1, 1.0, 0.0, 0.0], dtype=np.float64)
    elif "litigation" in lowered:
        raw = np.array([0.0, 0.1, 1.0, 0.0], dtype=np.float64)
    else:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        raw = np.array([1.0 + digest[0] / 255.0, 1.0 + digest[1] / 255.0, 0.5, 0.5], dtype=np.float64)
    if dim > 4:
        raw = np.concatenate([raw, np.zeros(dim - 4, dtype=np.float64)])
    raw = raw[:dim]
    return (raw / np.linalg.norm(raw)).astype(np.float32)


class _StubEmbeddingService:
    def __init__(self, model_name: str = "test-embed-4d", expected_dimension: int | None = 4) -> None:
        self._model_name = model_name
        self._expected_dimension = expected_dimension
        self.calls: list[list[str]] = []

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def expected_dimension(self) -> int | None:
        return self._expected_dimension

    async def embed_texts(
        self,
        texts,
        *,
        collection_id: str | None = None,
        operation: str = "embeddings",
    ) -> EmbeddingBatchResult:
        batch = list(texts)
        self.calls.append(batch)
        dim = self._expected_dimension or 4
        if not batch:
            return EmbeddingBatchResult(
                vectors=np.empty((0, dim), dtype=np.float32),
                model=self._model_name,
                dimension=dim,
                prompt_tokens=0,
                usage_known=True,
                estimated_cost_usd=None,
                cost_known=False,
            )
        arr = np.vstack([_deterministic_vec(t, dim=dim) for t in batch])
        return EmbeddingBatchResult(
            vectors=arr,
            model=self._model_name,
            dimension=dim,
            prompt_tokens=len(batch) * 10,
            usage_known=True,
            estimated_cost_usd=None,
            cost_known=False,
        )

    async def iter_embed_chunks(
        self,
        chunks: Iterable[ChunkRecord],
        *,
        batch_size: int | None = None,
        collection_id: str | None = None,
        operation: str = "embeddings",
    ):
        yield  # pragma: no cover


def _chunk(col: str, doc: str, page: int, cid: str, idx: int, text: str) -> ChunkRecord:
    return ChunkRecord(
        collection_id=col,
        document_id=doc,
        page_number=page,
        chunk_id=cid,
        chunk_index=idx,
        text=text,
    )


def test_faiss_index_add_search_filters_and_vector_validation(tmp_path):
    cfg = _make_config(tmp_path)
    idx = VectorCollectionIndex.create_empty(cfg, "col_alpha")

    chunks = [
        _chunk("col_alpha", "doc_fin", 3, "chk_rev_p3", 2, "FY2024 revenue reached INR 1,250 crore."),
        _chunk("col_alpha", "doc_legal", 1, "chk_cov_p1", 0, "Debt service coverage ratio covenant >= 1.25x."),
        _chunk("col_alpha", "doc_legal", 5, "chk_lit_p5", 4, "Pending tax litigation disclosed in annexure."),
    ]
    vecs = np.vstack([_deterministic_vec(c.text) for c in chunks])
    add_res = idx.add_embeddings(
        chunks,
        vecs,
        page_statuses={("doc_fin", 3): "processed", ("doc_legal", 1): "processed", ("doc_legal", 5): "processed"},
        extraction_methods={("doc_fin", 3): "native", ("doc_legal", 1): "ocr", ("doc_legal", 5): "native"},
        partial_pages={("doc_legal", 5)},
    )
    assert add_res.added == 3
    assert add_res.skipped_duplicates == 0
    assert idx.unit_count == 3

    # Exact cosine search ranks revenue query hit first with permanent chunk_id & chunk_index
    hits = search_vector_index(idx, _deterministic_vec("revenue growth"), top_k=3)
    assert len(hits) == 3
    assert isinstance(hits[0], VectorSearchHit)
    assert hits[0].chunk_id == "chk_rev_p3"
    assert hits[0].chunk_index == 2
    assert hits[0].page_number == 3
    assert hits[0].document_id == "doc_fin"
    assert hits[0].collection_id == "col_alpha"
    assert hits[0].rank == 1
    assert hits[0].score == pytest.approx(1.0, abs=1e-4)

    # Filtered search (document_id / page range / extraction_method) works via IDSelectorBatch
    filtered = idx.search(
        _deterministic_vec("litigation"),
        top_k=5,
        filters=RetrievalFilter(document_ids=("doc_legal",), min_page=2, extraction_methods=("native",)),
    )
    assert [h.chunk_id for h in filtered] == ["chk_lit_p5"]
    assert filtered[0].is_partial_page is True
    assert filtered[0].extraction_method == "native"

    assert idx.search(_deterministic_vec("revenue"), filters=RetrievalFilter(document_ids=("missing_doc",))) == ()

    # Malformed vector rejections
    for bad_q in (
        [1.0, 2.0],  # wrong dim
        [float("nan"), 1.0, 0.0, 0.0],
        [float("inf"), 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
    ):
        with pytest.raises(Exception):
            idx.search(bad_q)

    with pytest.raises(ValueError, match="top_k"):
        idx.search([1.0, 0.0, 0.0, 0.0], top_k=0)

    with pytest.raises(VectorIndexCompatibilityError, match="dimension"):
        idx.add_embeddings(
            [_chunk("col_alpha", "doc_fin", 4, "chk_bad_dim", 0, "Wrong dim text")],
            [[1.0, 0.0, 0.0]],
        )


def test_duplicate_chunks_and_conflicting_chunk_id(tmp_path):
    cfg = _make_config(tmp_path)
    idx = VectorCollectionIndex.create_empty(cfg, "col_dup")
    c1 = _chunk("col_dup", "d1", 1, "chk_1", 0, "Unique paragraph")
    v1 = _deterministic_vec(c1.text)

    # Duplicate within same batch is skipped cleanly
    res1 = idx.add_embeddings([c1, c1], np.vstack([v1, v1]))
    assert res1.added == 1
    assert res1.skipped_duplicates == 1

    # Re-adding identical chunk later is also skipped
    res2 = idx.add_embeddings([c1], np.vstack([v1]))
    assert res2.added == 0
    assert res2.skipped_duplicates == 1
    assert idx.unit_count == 1

    # Same chunk_id with different content raises conflict rather than creating duplicate vectors
    c1_modified = _chunk("col_dup", "d1", 1, "chk_1", 0, "Altered paragraph")
    with pytest.raises(VectorIndexConflictError, match="Conflicting duplicate chunk_id"):
        idx.add_embeddings([c1_modified], np.vstack([_deterministic_vec(c1_modified.text)]))


def test_save_load_roundtrip_corruption_tampering_and_compatibility(tmp_path):
    cfg = _make_config(tmp_path, embedding_model="model-v1", embedding_dimensions=4)
    idx = VectorCollectionIndex.create_empty(cfg, "col_persist")
    c1 = _chunk("col_persist", "d1", 2, "chk_a", 1, "Revenue summary")
    c2 = _chunk("col_persist", "d2", 7, "chk_b", 3, "Debt covenant clause")
    idx.add_embeddings([c1, c2], np.vstack([_deterministic_vec(c1.text), _deterministic_vec(c2.text)]))

    saved_dir = idx.save()
    assert saved_dir == collection_vector_index_dir(cfg, "col_persist")
    assert list(saved_dir.glob("*.tmp.*")) == []

    loaded = VectorCollectionIndex.load(cfg, "col_persist")
    assert loaded.collection_id == "col_persist"
    assert loaded.unit_count == 2
    assert loaded.dimension == 4
    hits = loaded.search(_deterministic_vec("Debt covenant"), top_k=2)
    assert hits[0].chunk_id == "chk_b"
    assert hits[0].page_number == 7

    # Missing index -> VectorIndexNotFoundError
    with pytest.raises(VectorIndexNotFoundError):
        VectorCollectionIndex.load(cfg, "col_never_created")

    # Model mismatch / dimension mismatch detection
    cfg_other_model = _make_config(tmp_path, embedding_model="model-v2", embedding_dimensions=4)
    with pytest.raises(VectorIndexCompatibilityError, match="Embedding model mismatch"):
        VectorCollectionIndex.load(cfg_other_model, "col_persist")

    cfg_other_dim = _make_config(tmp_path, embedding_model="model-v1", embedding_dimensions=8)
    with pytest.raises(VectorIndexCompatibilityError, match="dimension mismatch"):
        VectorCollectionIndex.load(cfg_other_dim, "col_persist")

    # Cross-collection load rejection (copying col_persist files into col_impostor dir)
    impostor_dir = collection_vector_index_dir(cfg, "col_impostor")
    shutil.copytree(saved_dir, impostor_dir)
    with pytest.raises(VectorIndexCompatibilityError, match="belongs to collection 'col_persist'"):
        VectorCollectionIndex.load(cfg, "col_impostor")

    # Corrupt metadata file checksum detection
    corrupt_dir = tmp_path / "indexes_corrupt"
    cfg_corrupt = _make_config(tmp_path)
    cfg_corrupt = IntelligenceConfig(
        core=Config(
            database_path=cfg.core.database_path,
            processed_dir=cfg.core.processed_dir,
            index_dir=corrupt_dir,
            openai_api_key="sk-test",  # type: ignore[arg-type]
        ),
        embedding_model="model-v1",
        embedding_dimensions=4,
    )
    c_bad_chunk = _chunk("col_bad", "d1", 2, "chk_bad_1", 0, "Revenue summary")
    c_idx = VectorCollectionIndex.create_empty(cfg_corrupt, "col_bad")
    c_idx.add_embeddings([c_bad_chunk], np.vstack([_deterministic_vec(c_bad_chunk.text)]))
    c_dir = c_idx.save()
    assert c_idx.active_generation is not None
    gen_dir = c_dir / "generations" / c_idx.active_generation
    c_idx.close()

    meta_path = gen_dir / "metadata.sqlite3"
    original_meta_bytes = meta_path.read_bytes()
    meta_path.write_bytes(original_meta_bytes + b"CORRUPTED_TRAILING_BYTES")
    with pytest.raises(CorruptVectorIndexError, match="checksum mismatch"):
        VectorCollectionIndex.load(cfg_corrupt, "col_bad")

    # Restore valid metadata, tamper FAISS file bytes
    meta_path.write_bytes(original_meta_bytes)
    faiss_path = gen_dir / "vector.faiss"
    faiss_path.write_bytes(b"NOT_A_VALID_FAISS_INDEX")
    with pytest.raises(CorruptVectorIndexError, match="checksum mismatch"):
        VectorCollectionIndex.load(cfg_corrupt, "col_bad")

    # Corrupt active generation manifest JSON
    manifest_path = gen_dir / "manifest.json"
    manifest_path.write_text("{broken json", encoding="utf-8")
    with pytest.raises(CorruptVectorIndexError, match="Corrupt vector index manifest"):
        VectorCollectionIndex.load(cfg_corrupt, "col_bad")

    # Incompatible format_version in active generation manifest
    bad_manifest = VectorIndexManifest(
        format_version=VECTOR_INDEX_FORMAT_VERSION + 99,
        collection_id="col_bad",
        embedding_model="model-v1",
        dimension=4,
        unit_count=1,
        corpus_fingerprint=c_idx.corpus_fingerprint,
        created_at=c_idx.created_at,
        updated_at=c_idx.updated_at,
        metadata_sha256="a" * 64,
        faiss_sha256="b" * 64,
        generation_id=c_idx.active_generation,
    )
    manifest_path.write_text(bad_manifest.model_dump_json(), encoding="utf-8")
    with pytest.raises(VectorIndexCompatibilityError, match="format_version"):
        VectorCollectionIndex.load(cfg_corrupt, "col_bad")

    # Corrupt active.json pointer
    (c_dir / "active.json").write_text("{bad pointer", encoding="utf-8")
    with pytest.raises(CorruptVectorIndexError, match="Corrupt active generation pointer"):
        VectorCollectionIndex.load(cfg_corrupt, "col_bad")


def test_streaming_build_partial_missing_pages_empty_and_incremental_updates(tmp_path):
    cfg = _make_config(tmp_path, embedding_model="test-embed-4d", embedding_dimensions=4, batch_size=2)
    repo = SqliteRepository(cfg.core)

    # 1) Empty collection round-trip builds cleanly without crashing or creating corrupt files
    repo.register_collection("col_empty", documents=[])
    empty_reader = SqliteCollectionReader("col_empty", config=cfg.core)
    stub_empty = _StubEmbeddingService()
    empty_idx = asyncio.run(build_or_load_vector_index(empty_reader, stub_empty, cfg))
    assert empty_idx.unit_count == 0
    assert stub_empty.calls == []
    assert empty_idx.search([1.0, 0.0, 0.0, 0.0]) == ()
    empty_reloaded = VectorCollectionIndex.load(cfg, "col_empty")
    assert empty_reloaded.unit_count == 0

    # 2) Multi-document collection with processed page, partial OCR error page, and missing page edge case
    doc_a = DocumentRecord(collection_id="col_stream", document_id="doc_a", source_path="a.pdf", page_count=2)
    doc_b = DocumentRecord(collection_id="col_stream", document_id="doc_b", source_path="b.pdf", page_count=2)
    repo.register_collection("col_stream", documents=[doc_a, doc_b])

    repo.replace_page_bundles(
        [
            PageBundle(
                page=PageRecord(
                    collection_id="col_stream",
                    document_id="doc_a",
                    page_number=1,
                    status="processed",
                    text="Page 1 verbatim revenue was INR 1,250 crore.",
                    extraction_method="native",
                ),
                chunks=(
                    _chunk("col_stream", "doc_a", 1, "chk_a1_0", 0, "Revenue was INR 1,250 crore."),
                    _chunk("col_stream", "doc_a", 1, "chk_a1_1", 1, "Operating cash flow grew 14%."),
                ),
            ),
            PageBundle(
                page=PageRecord(
                    collection_id="col_stream",
                    document_id="doc_a",
                    page_number=2,
                    status="failed",
                    text="",
                    extraction_method=None,
                ),
                errors=(
                    ProcessingError(
                        collection_id="col_stream",
                        error_id="err_a2",
                        document_id="doc_a",
                        page_number=2,
                        stage="ocr",
                        message="OCR failed on page 2",
                    ),
                ),
            ),
            PageBundle(
                page=PageRecord(
                    collection_id="col_stream",
                    document_id="doc_b",
                    page_number=1,
                    status="processed",
                    text="Debt covenant requires leverage <= 3.0x.",
                    extraction_method="ocr",
                ),
                chunks=(
                    _chunk("col_stream", "doc_b", 1, "chk_b1_0", 0, "Debt covenant requires leverage <= 3.0x."),
                ),
                errors=(
                    ProcessingError(
                        collection_id="col_stream",
                        error_id="err_b1_partial",
                        document_id="doc_b",
                        page_number=1,
                        stage="tables",
                        message="Partial table extraction warning",
                    ),
                ),
            ),
        ],
    )

    real_reader = SqliteCollectionReader("col_stream", config=cfg.core)

    # Wrap reader to both inject a chunk pointing to a missing PageRecord AND detect upfront list materialization
    class _StreamingProbeReader:
        def __init__(self, inner: SqliteCollectionReader) -> None:
            self._inner = inner
            self.yielded_during_first_build = 0

        @property
        def collection_id(self) -> str:
            return self._inner.collection_id

        def iter_documents(self):
            return self._inner.iter_documents()

        def iter_pages(self, *, document_id: str | None = None):
            return self._inner.iter_pages(document_id=document_id)

        def get_page(self, document_id: str, page_number: int) -> PageRecord:
            return self._inner.get_page(document_id, page_number)

        def iter_tables(self, *, document_id: str | None = None):
            return self._inner.iter_tables(document_id=document_id)

        def iter_facts(self, *, document_id: str | None = None):
            return self._inner.iter_facts(document_id=document_id)

        def iter_errors(self):
            return self._inner.iter_errors()

        def get_coverage(self):
            return self._inner.get_coverage()

        def iter_chunks(self, *, document_id: str | None = None) -> Iterator[ChunkRecord]:
            for c in self._inner.iter_chunks(document_id=document_id):
                self.yielded_during_first_build += 1
                yield c
            # Also yield a chunk referencing missing page 99 (must not crash indexing)
            self.yielded_during_first_build += 1
            yield _chunk("col_stream", "doc_b", 99, "chk_missing_p99", 0, "Orphan missing page text.")

    probe_reader = _StreamingProbeReader(real_reader)
    yielded_snapshots: list[int] = []

    class _CountingStub(_StubEmbeddingService):
        async def embed_texts(self, texts, *, collection_id=None, operation="embeddings"):
            yielded_snapshots.append(probe_reader.yielded_during_first_build)
            return await super().embed_texts(texts, collection_id=collection_id, operation=operation)

    stub = _CountingStub()

    # Check bounded streaming: after 1 batch of size 2 inside stub, only 2 chunks were pulled
    built = asyncio.run(VectorCollectionIndex.build_from_reader(probe_reader, stub, cfg, batch_size=2))
    assert yielded_snapshots == [2, 4]
    assert built.unit_count == 4
    assert len(stub.calls) == 2  # 4 chunks in 2 batches of size 2

    hits = built.search(_deterministic_vec("revenue"), top_k=4)
    hit_by_id = {h.chunk_id: h for h in hits}
    assert hit_by_id["chk_a1_0"].page_number == 1
    assert hit_by_id["chk_a1_0"].extraction_method == "native"
    assert hit_by_id["chk_b1_0"].is_partial_page is True
    assert hit_by_id["chk_missing_p99"].page_status == "missing"

    # Page-level citation preservation via fetch_source_page
    source_page = fetch_source_page(real_reader, hit_by_id["chk_a1_0"])
    assert source_page is not None
    assert source_page.page_number == 1
    assert "INR 1,250 crore" in source_page.text
    assert fetch_source_page(real_reader, hit_by_id["chk_missing_p99"]) is None

    # Cross-collection hit rejected by fetch_source_page
    other_reader = SqliteCollectionReader("col_empty", config=cfg.core)
    with pytest.raises(ValueError, match="belongs to"):
        fetch_source_page(other_reader, hit_by_id["chk_a1_0"])

    # 3) No-op load via build_or_load_vector_index makes ZERO new embedding calls
    stub_noop = _StubEmbeddingService()
    reused = asyncio.run(build_or_load_vector_index(real_reader, stub_noop, cfg))
    assert reused.unit_count == 3  # real_reader has 3 chunks -> missing chunk removed -> rebuilt once
    # Now real_reader fingerprint matches saved index -> next call makes 0 embedding calls!
    stub_noop_2 = _StubEmbeddingService()
    reused_again = asyncio.run(build_or_load_vector_index(real_reader, stub_noop_2, cfg))
    assert stub_noop_2.calls == []
    assert reused_again.corpus_fingerprint == compute_corpus_fingerprint(real_reader)

    # 4) Adding a new repaired page (doc_a page 2) incrementally embeds ONLY the new chunk!
    repo.replace_page_bundles(
        [
            PageBundle(
                page=PageRecord(
                    collection_id="col_stream",
                    document_id="doc_a",
                    page_number=2,
                    status="processed",
                    text="Litigation claim was settled in full.",
                    extraction_method="ocr",
                ),
                chunks=(
                    _chunk("col_stream", "doc_a", 2, "chk_a2_0", 0, "Litigation claim was settled in full."),
                ),
            )
        ],
    )
    stub_inc = _StubEmbeddingService()
    updated = asyncio.run(build_or_load_vector_index(real_reader, stub_inc, cfg))
    assert updated.unit_count == 4
    assert stub_inc.calls == [["Litigation claim was settled in full."]]
    assert updated.corpus_fingerprint == compute_corpus_fingerprint(real_reader)
    lit_hits = updated.search(_deterministic_vec("litigation"), top_k=1)
    assert lit_hits[0].chunk_id == "chk_a2_0"
    assert lit_hits[0].page_number == 2


def test_b211_crash_safe_persistence_failure_injection_suite(tmp_path, monkeypatch):
    cfg = _make_config(tmp_path, embedding_model="test-embed-4d", embedding_dimensions=4, batch_size=2)
    c1 = _chunk("col_crash", "d1", 1, "chk_1", 0, "Revenue FY2024 was INR 1,000 crore.")
    c2 = _chunk("col_crash", "d1", 2, "chk_2", 0, "Debt covenant leverage <= 2.5x.")

    # Commit Generation 1 cleanly
    idx = VectorCollectionIndex.create_empty(cfg, "col_crash")
    idx.add_embeddings([c1, c2], np.vstack([_deterministic_vec(c1.text), _deterministic_vec(c2.text)]))
    col_dir = idx.save()
    gen1 = idx.active_generation
    assert gen1 is not None
    idx.close()

    def _assert_gen1_intact():
        reloaded = VectorCollectionIndex.load(cfg, "col_crash")
        assert reloaded.active_generation == gen1
        assert reloaded.unit_count == 2
        hits = reloaded.search(_deterministic_vec("revenue"), top_k=2)
        assert hits[0].chunk_id == "chk_1"
        reloaded.close()

    def _attempt_gen2_save():
        cand = VectorCollectionIndex.load(cfg, "col_crash")
        c3 = _chunk("col_crash", "d2", 1, "chk_3", 0, "Litigation reserve USD 5M.")
        cand.add_embeddings([c3], np.vstack([_deterministic_vec(c3.text)]))
        try:
            cand.save()
        finally:
            cand.close()

    # 1) Metadata generation fails -> gen 1 untouched
    with monkeypatch.context() as mp:
        mp.setattr(
            VectorCollectionIndex,
            "_stage_metadata_db",
            classmethod(lambda cls, *a, **kw: (_ for _ in ()).throw(OSError("disk full staging metadata"))),
        )
        with pytest.raises(OSError, match="disk full staging metadata"):
            _attempt_gen2_save()
    _assert_gen1_intact()

    # 2) FAISS serialization fails -> gen 1 untouched
    with monkeypatch.context() as mp:
        mp.setattr(
            VectorCollectionIndex,
            "_stage_faiss_index",
            classmethod(lambda cls, *a, **kw: (_ for _ in ()).throw(RuntimeError("faiss write failure"))),
        )
        with pytest.raises(RuntimeError, match="faiss write failure"):
            _attempt_gen2_save()
    _assert_gen1_intact()

    # 3) Manifest generation fails -> gen 1 untouched
    with monkeypatch.context() as mp:
        mp.setattr(
            VectorCollectionIndex,
            "_write_and_validate_manifest",
            classmethod(lambda cls, *a, **kw: (_ for _ in ()).throw(OSError("manifest write failed"))),
        )
        with pytest.raises(OSError, match="manifest write failed"):
            _attempt_gen2_save()
    _assert_gen1_intact()

    # 4) Pre-activation checksum validation fails -> raises CorruptVectorIndexError & gen 1 untouched
    import intelligence.vector_index as vi_mod

    orig_sha_file = vi_mod._sha256_file
    with monkeypatch.context() as mp:
        faiss_staging_calls = 0

        def bad_verify_sha(path):
            nonlocal faiss_staging_calls
            if ".staging_" in str(path) and path.name == "vector.faiss":
                faiss_staging_calls += 1
                if faiss_staging_calls == 2:
                    return "0" * 64
            return orig_sha_file(path)

        mp.setattr(vi_mod, "_sha256_file", bad_verify_sha)
        with pytest.raises(CorruptVectorIndexError, match="checksum mismatch"):
            _attempt_gen2_save()
    _assert_gen1_intact()

    # 5) Incomplete/uncommitted generation left on disk is ignored by load()
    orphan_gen = col_dir / "generations" / "gen_000099_orphan"
    orphan_gen.mkdir(parents=True, exist_ok=True)
    (orphan_gen / "manifest.json").write_text("{incomplete", encoding="utf-8")
    orphan_stage = col_dir / "generations" / ".staging_crash_abcd"
    orphan_stage.mkdir(parents=True, exist_ok=True)
    (orphan_stage / "vector.faiss").write_bytes(b"partial")
    _assert_gen1_intact()

    # 6) Crash during active-pointer replacement -> gen 1 untouched
    orig_replace = os.replace
    with monkeypatch.context() as mp:
        def fail_pointer_replace(src, dst):
            if str(dst).endswith("active.json"):
                raise OSError("power loss during pointer os.replace")
            return orig_replace(src, dst)

        mp.setattr(vi_mod.os, "replace", fail_pointer_replace)
        with pytest.raises(OSError, match="power loss"):
            _attempt_gen2_save()
    _assert_gen1_intact()

    # 7) Cleanup fails AFTER successful commit -> new generation commits cleanly, active dir preserved
    with monkeypatch.context() as mp:
        mp.setattr(
            VectorCollectionIndex,
            "_cleanup_obsolete_generations",
            classmethod(lambda cls, *a, **kw: (_ for _ in ()).throw(PermissionError("cleanup denied"))),
        )
        idx_gen2 = VectorCollectionIndex.load(cfg, "col_crash")
        c3 = _chunk("col_crash", "d2", 1, "chk_3", 0, "Litigation reserve USD 5M.")
        idx_gen2.add_embeddings([c3], np.vstack([_deterministic_vec(c3.text)]))
        idx_gen2.save()
        gen2 = idx_gen2.active_generation
        assert gen2 is not None and gen2 != gen1
        idx_gen2.close()

    # Crash immediately after commit (old gen dir still present) -> load() strictly loads gen 2!
    assert (col_dir / "generations" / gen1).is_dir()
    assert (col_dir / "generations" / gen2).is_dir()
    loaded_gen2 = VectorCollectionIndex.load(cfg, "col_crash")
    assert loaded_gen2.active_generation == gen2
    assert loaded_gen2.unit_count == 3
    assert loaded_gen2.search(_deterministic_vec("litigation"), top_k=1)[0].chunk_id == "chk_3"
    loaded_gen2.close()

    # Next successful save cleans up obsolete gen1 without ever removing active gen3
    idx_gen3 = VectorCollectionIndex.load(cfg, "col_crash")
    c4 = _chunk("col_crash", "d2", 2, "chk_4", 0, "EBITDA margin 28%.")
    idx_gen3.add_embeddings([c4], np.vstack([_deterministic_vec(c4.text)]))
    idx_gen3.save()
    gen3 = idx_gen3.active_generation
    idx_gen3.close()
    assert gen3 is not None
    assert not (col_dir / "generations" / gen1).exists()
    assert not (col_dir / "generations" / gen2).exists()
    assert (col_dir / "generations" / gen3).is_dir()

    # 8) Corrupt active generation raises explicit error (never falls back)
    shutil.rmtree(col_dir / "generations" / gen3)
    with pytest.raises(CorruptVectorIndexError, match="missing"):
        VectorCollectionIndex.load(cfg, "col_crash")


def test_b211_legacy_v1_migration_and_failure_safety(tmp_path, monkeypatch):
    cfg = _make_config(tmp_path, embedding_model="legacy-model-4d", embedding_dimensions=4)
    col_id = "col_legacy_v1"
    col_dir = collection_vector_index_dir(cfg, col_id)
    col_dir.mkdir(parents=True, exist_ok=True)

    c1 = _chunk(col_id, "doc_leg", 1, "leg_chk_1", 0, "Legacy FY2023 revenue 900 crore.")
    c2 = _chunk(col_id, "doc_leg", 4, "leg_chk_2", 1, "Legacy debt covenant 1.5x.")
    vecs = np.vstack([_deterministic_vec(c1.text), _deterministic_vec(c2.text)]).astype(np.float32)

    faiss_idx = faiss.IndexFlatIP(4)
    faiss_idx.add(vecs)
    legacy_faiss = col_dir / "vector.faiss"
    faiss.write_index(faiss_idx, str(legacy_faiss))
    faiss_sha = hashlib.sha256(legacy_faiss.read_bytes()).hexdigest()

    meta_rows = [
        VectorChunkMetadata(
            position=0,
            collection_id=col_id,
            document_id=c1.document_id,
            page_number=c1.page_number,
            chunk_id=c1.chunk_id,
            chunk_index=c1.chunk_index,
            source_type="chunk",
            extraction_method="native",
            is_partial_page=False,
            page_status="processed",
            text=c1.text,
            text_hash=hashlib.sha256(c1.text.encode("utf-8")).hexdigest(),
        ),
        VectorChunkMetadata(
            position=1,
            collection_id=col_id,
            document_id=c2.document_id,
            page_number=c2.page_number,
            chunk_id=c2.chunk_id,
            chunk_index=c2.chunk_index,
            source_type="chunk",
            extraction_method="ocr",
            is_partial_page=True,
            page_status="processed",
            text=c2.text,
            text_hash=hashlib.sha256(c2.text.encode("utf-8")).hexdigest(),
        ),
    ]
    legacy_meta = col_dir / "corpus_meta.jsonl"
    legacy_meta.write_text("".join(m.model_dump_json() + "\n" for m in meta_rows), encoding="utf-8")
    meta_sha = hashlib.sha256(legacy_meta.read_bytes()).hexdigest()

    legacy_manifest = VectorIndexManifest(
        format_version=LEGACY_VECTOR_INDEX_FORMAT_VERSION,
        collection_id=col_id,
        embedding_model="legacy-model-4d",
        dimension=4,
        unit_count=2,
        corpus_fingerprint="legacy-fp-1",
        created_at="2026-12-16T00:00:00+00:00",
        updated_at="2026-12-16T00:00:00+00:00",
        metadata_sha256=meta_sha,
        faiss_sha256=faiss_sha,
        metadata_format="jsonl",
    )
    (col_dir / "manifest.json").write_text(legacy_manifest.model_dump_json(indent=2), encoding="utf-8")

    # 1) Failed migration leaves ALL original legacy v1 files intact and usable
    with monkeypatch.context() as mp:
        mp.setattr(
            VectorCollectionIndex,
            "_commit_active_pointer",
            classmethod(lambda cls, *a, **kw: (_ for _ in ()).throw(OSError("migration commit interrupted"))),
        )
        with pytest.raises(OSError, match="migration commit interrupted"):
            VectorCollectionIndex.load(cfg, col_id)
    assert (col_dir / "manifest.json").is_file()
    assert (col_dir / "corpus_meta.jsonl").is_file()
    assert (col_dir / "vector.faiss").is_file()
    assert not (col_dir / "active.json").exists()

    # 2) Incompatible model rejects migration cleanly without touching legacy files
    wrong_model_cfg = _make_config(tmp_path, embedding_model="different-model", embedding_dimensions=4)
    with pytest.raises(VectorIndexCompatibilityError, match="Embedding model mismatch"):
        VectorCollectionIndex.load(wrong_model_cfg, col_id)
    assert (col_dir / "manifest.json").is_file()

    # 3) Successful migration creates committed v2 generation, cleans legacy root files, preserves search
    migrated = VectorCollectionIndex.load(cfg, col_id)
    assert (col_dir / "active.json").is_file()
    assert not (col_dir / "manifest.json").exists()
    assert not (col_dir / "corpus_meta.jsonl").exists()
    assert migrated.unit_count == 2
    hits = migrated.search(_deterministic_vec("debt covenant"), top_k=2)
    assert hits[0].chunk_id == "leg_chk_2"
    assert hits[0].page_number == 4
    assert hits[0].is_partial_page is True
    assert hits[0].extraction_method == "ocr"
    migrated.close()

    # Subsequent loads read committed v2 generation directly
    reloaded = VectorCollectionIndex.load(cfg, col_id)
    assert reloaded.unit_count == 2
    reloaded.close()


def test_b211_scalability_memory_metadata_and_incremental_replace_delete(tmp_path, monkeypatch):
    cfg = _make_config(tmp_path, embedding_model="test-embed-4d", embedding_dimensions=4, batch_size=16)
    repo = SqliteRepository(cfg.core)

    total_docs = 5
    pages_per_doc = 10
    chunks_per_page = 6  # 300 chunks total across 50 pages
    docs = [
        DocumentRecord(
            collection_id="col_scale",
            document_id=f"doc_{d}",
            source_path=f"doc_{d}.pdf",
            page_count=pages_per_doc,
        )
        for d in range(total_docs)
    ]
    repo.register_collection("col_scale", documents=docs)

    bundles: list[PageBundle] = []
    for d in range(total_docs):
        for p in range(1, pages_per_doc + 1):
            page = PageRecord(
                collection_id="col_scale",
                document_id=f"doc_{d}",
                page_number=p,
                status="processed",
                text=f"Doc {d} Page {p} financial revenue metrics and covenants.",
                extraction_method=("native" if p % 2 == 0 else "ocr"),
            )
            p_chunks = tuple(
                _chunk(
                    "col_scale",
                    f"doc_{d}",
                    p,
                    f"chk_d{d}_p{p}_{c}",
                    c,
                    f"Doc {d} Page {p} Chunk {c} {'revenue' if c == 0 else 'covenant'} detail.",
                )
                for c in range(chunks_per_page)
            )
            bundles.append(PageBundle(page=page, chunks=p_chunks))
    repo.replace_page_bundles(bundles)
    real_reader = SqliteCollectionReader("col_scale", config=cfg.core)

    # Probe reader verifies bounded pull during build_from_reader
    yielded = 0

    class _ScaleProbeReader:
        @property
        def collection_id(self) -> str:
            return real_reader.collection_id

        def iter_documents(self):
            return real_reader.iter_documents()

        def iter_pages(self, *, document_id: str | None = None):
            return real_reader.iter_pages(document_id=document_id)

        def get_page(self, document_id: str, page_number: int) -> PageRecord:
            return real_reader.get_page(document_id, page_number)

        def iter_tables(self, *, document_id: str | None = None):
            return real_reader.iter_tables(document_id=document_id)

        def iter_facts(self, *, document_id: str | None = None):
            return real_reader.iter_facts(document_id=document_id)

        def iter_errors(self):
            return real_reader.iter_errors()

        def get_coverage(self):
            return real_reader.get_coverage()

        def iter_chunks(self, *, document_id: str | None = None) -> Iterator[ChunkRecord]:
            nonlocal yielded
            for chunk in real_reader.iter_chunks(document_id=document_id):
                yielded += 1
                yield chunk

    pull_snapshots: list[int] = []

    class _ScaleStub(_StubEmbeddingService):
        async def embed_texts(self, texts, *, collection_id=None, operation="embeddings"):
            pull_snapshots.append(yielded)
            return await super().embed_texts(texts, collection_id=collection_id, operation=operation)

    built = asyncio.run(
        VectorCollectionIndex.build_from_reader(_ScaleProbeReader(), _ScaleStub(), cfg, batch_size=16)
    )
    assert built.unit_count == 300
    assert pull_snapshots[0] == 16
    assert pull_snapshots[1] == 32
    assert not hasattr(built, "_doc_ids")
    assert not hasattr(built, "_chunk_identity")
    assert not hasattr(built, "_disk_offsets")
    built.close()

    # Load does NOT parse any VectorChunkMetadata JSON objects in Python!
    parse_calls = 0
    orig_validate_json = VectorChunkMetadata.model_validate_json

    def spy_validate_json(cls, *a, **kw):
        nonlocal parse_calls
        parse_calls += 1
        return orig_validate_json(*a, **kw)

    tracemalloc.start()
    try:
        with monkeypatch.context() as mp:
            mp.setattr(VectorChunkMetadata, "model_validate_json", classmethod(spy_validate_json))
            loaded = VectorCollectionIndex.load(cfg, "col_scale")
            assert parse_calls == 0
            # Filtered search via SQLite preserves exact metadata filtering and 1-based pages
            filtered = loaded.search(
                _deterministic_vec("revenue"),
                top_k=5,
                filters=RetrievalFilter(document_ids=("doc_3",), min_page=4, max_page=6, extraction_methods=("native",)),
            )
            assert len(filtered) == 5
            assert all(h.document_id == "doc_3" and h.page_number in (4, 6) and h.extraction_method == "native" for h in filtered)
            loaded.close()
    finally:
        tracemalloc.stop()

    # Incremental update handles modified chunks AND deleted chunks correctly via rebuild
    # 1) Unchanged -> 0 embedding calls
    stub_idle = _ScaleStub()
    idx_idle = asyncio.run(build_or_load_vector_index(real_reader, stub_idle, cfg))
    assert stub_idle.calls == []
    idx_idle.close()

    # 2) Modified chunk on (doc_0, p1) -> rebuild replaces stale content accurately
    repo.replace_page_bundle(
        PageBundle(
            page=PageRecord(
                collection_id="col_scale",
                document_id="doc_0",
                page_number=1,
                status="processed",
                text="Updated litigation disclosure settlement.",
                extraction_method="ocr",
            ),
            chunks=(
                _chunk(
                    "col_scale",
                    "doc_0",
                    1,
                    "chk_d0_p1_0",
                    0,
                    "Updated litigation disclosure settlement.",
                ),
            ),  # Note: chk_d0_p1_1..5 were deleted!
        )
    )
    stub_rebuild = _ScaleStub()
    idx_rebuilt = asyncio.run(build_or_load_vector_index(real_reader, stub_rebuild, cfg))
    assert idx_rebuilt.unit_count == 295  # 300 - 5 deleted chunks
    assert idx_rebuilt.has_chunk("chk_d0_p1_0") is True
    assert idx_rebuilt.has_chunk("chk_d0_p1_1") is False  # Deleted chunk removed!
    assert idx_rebuilt.corpus_fingerprint == compute_corpus_fingerprint(real_reader)
    lit_hits = idx_rebuilt.search(
        _deterministic_vec("litigation"),
        top_k=3,
        filters=RetrievalFilter(document_ids=("doc_0",), max_page=1),
    )
    assert [h.chunk_id for h in lit_hits] == ["chk_d0_p1_0"]
    idx_rebuilt.close()


def _mp_write_generation_worker(
    db_path: str,
    proc_dir: str,
    idx_dir: str,
    col_id: str,
    worker_tag: str,
    iterations: int,
    barrier: Any,
    out_queue: Any,
) -> None:
    """Module-level spawn worker performing concurrent generation writes on one collection."""
    from pathlib import Path

    core = Config(
        database_path=Path(db_path),
        processed_dir=Path(proc_dir),
        index_dir=Path(idx_dir),
        openai_api_key="sk-test-mp",  # type: ignore[arg-type]
        openai_model="gpt-4o-mini",
    )
    cfg = IntelligenceConfig(
        core=core,
        embedding_model="test-embed-4d",
        embedding_dimensions=4,
        embedding_batch_size=2,
    )
    barrier.wait(timeout=15)
    gens: list[str] = []
    for step in range(iterations):
        committed = False
        while not committed:
            idx = VectorCollectionIndex.load(cfg, col_id)
            chunks = [
                _chunk(col_id, f"doc_{worker_tag}", step + 1, f"chk_{worker_tag}_{step}", 0, f"Revenue {worker_tag} step {step}"),
                _chunk(col_id, f"doc_{worker_tag}", step + 1, f"chk_{worker_tag}_{step}_b", 1, f"Debt covenant {worker_tag} {step}"),
            ]
            vecs = np.vstack([_deterministic_vec(c.text) for c in chunks])
            idx.add_embeddings(chunks, vecs)
            try:
                idx.save()
                assert idx.active_generation is not None
                gens.append(idx.active_generation)
                committed = True
            except StaleVectorIndexWriteError:
                pass
            finally:
                idx.close()
    out_queue.put((worker_tag, gens))


def test_b212_cross_process_concurrent_writes_and_monotonic_generations(tmp_path):
    cfg = _make_config(tmp_path, embedding_model="test-embed-4d", embedding_dimensions=4)
    col_id = "col_mp_concurrent"

    # Seed initial committed generation first
    seed = VectorCollectionIndex.create_empty(cfg, col_id)
    c0 = _chunk(col_id, "doc_seed", 1, "chk_seed", 0, "Seed FY2024 revenue 500 crore.")
    seed.add_embeddings([c0], np.vstack([_deterministic_vec(c0.text)]))
    col_dir = seed.save()
    seed.close()

    ctx = multiprocessing.get_context("spawn")
    barrier = ctx.Barrier(2)
    out_queue = ctx.Queue()

    p1 = ctx.Process(
        target=_mp_write_generation_worker,
        args=(
            str(cfg.core.database_path),
            str(cfg.core.processed_dir),
            str(cfg.core.index_dir),
            col_id,
            "w1",
            3,
            barrier,
            out_queue,
        ),
    )
    p2 = ctx.Process(
        target=_mp_write_generation_worker,
        args=(
            str(cfg.core.database_path),
            str(cfg.core.processed_dir),
            str(cfg.core.index_dir),
            col_id,
            "w2",
            3,
            barrier,
            out_queue,
        ),
    )
    p1.start()
    p2.start()
    p1.join(timeout=30)
    p2.join(timeout=30)
    assert p1.exitcode == 0
    assert p2.exitcode == 0

    results = dict([out_queue.get(timeout=5), out_queue.get(timeout=5)])
    all_gens = results["w1"] + results["w2"]
    assert len(all_gens) == 6
    assert len(set(all_gens)) == 6  # Zero conflicting or duplicate generation IDs across processes!
    assert (col_dir / ".writer.lock").is_file()

    final = VectorCollectionIndex.load(cfg, col_id)
    assert final.active_generation in all_gens
    assert final.unit_count == 13  # 1 seed + 6 from w1 + 6 from w2 (zero lost or overwritten chunks!)
    hits = final.search(_deterministic_vec("revenue"), top_k=5)
    assert len(hits) == 5
    final.close()


def test_b212_async_writer_serialization_cleanup_safety_and_lock_release(tmp_path, monkeypatch):
    cfg = _make_config(tmp_path, embedding_model="test-embed-4d", embedding_dimensions=4, batch_size=2)
    repo = SqliteRepository(cfg.core)
    repo.register_collection(
        "col_async_lock",
        documents=[DocumentRecord(collection_id="col_async_lock", document_id="d1", source_path="d1.pdf", page_count=1)],
    )
    repo.replace_page_bundle(
        PageBundle(
            page=PageRecord(
                collection_id="col_async_lock",
                document_id="d1",
                page_number=1,
                status="processed",
                text="Revenue 100M.",
                extraction_method="native",
            ),
            chunks=(
                _chunk("col_async_lock", "d1", 1, "chk_1", 0, "Revenue 100M."),
            ),
        )
    )
    reader = SqliteCollectionReader("col_async_lock", config=cfg.core)

    active_builds = 0
    max_concurrent_builds = 0

    class _SlowBuildStub(_StubEmbeddingService):
        async def embed_texts(self, texts, *, collection_id=None, operation="embeddings"):
            nonlocal active_builds, max_concurrent_builds
            active_builds += 1
            max_concurrent_builds = max(max_concurrent_builds, active_builds)
            try:
                await asyncio.sleep(0.02)
                return await super().embed_texts(texts, collection_id=collection_id, operation=operation)
            finally:
                active_builds -= 1

    async def _run_concurrent_builds():
        idx_a, idx_b = await asyncio.gather(
            VectorCollectionIndex.build_from_reader(reader, _SlowBuildStub(), cfg),
            VectorCollectionIndex.build_from_reader(reader, _SlowBuildStub(), cfg),
        )
        return idx_a, idx_b

    idx_a, idx_b = asyncio.run(_run_concurrent_builds())
    assert max_concurrent_builds == 1  # Strictly serialized by .writer.lock without blocking event loop!
    assert idx_a.active_generation != idx_b.active_generation
    idx_a.close()
    idx_b.close()

    # Active reader lease protects previous generation from deletion during concurrent writer commit
    col_dir = collection_vector_index_dir(cfg, "col_async_lock")
    open_reader = VectorCollectionIndex.load(cfg, "col_async_lock")
    gen_held_by_reader = open_reader.active_generation
    assert gen_held_by_reader is not None

    writer = VectorCollectionIndex.load(cfg, "col_async_lock")
    c2 = _chunk("col_async_lock", "d1", 1, "chk_2", 1, "Covenant leverage 2.0x.")
    writer.add_embeddings([c2], np.vstack([_deterministic_vec(c2.text)]))
    writer.save()
    gen_new = writer.active_generation
    assert gen_new is not None and gen_new != gen_held_by_reader
    writer.close()

    # Cleanup deferred deleting gen_held_by_reader because open_reader holds its shared lease,
    # AND _cleanup_obsolete_generations protects active.json even if called with a stale arg!
    assert (col_dir / "generations" / gen_held_by_reader).is_dir()
    assert open_reader.search(_deterministic_vec("revenue"), top_k=1)[0].chunk_id == "chk_1"
    VectorCollectionIndex._cleanup_obsolete_generations(col_dir, active_generation="gen_000000_stale")
    assert (col_dir / "generations" / gen_new).is_dir()

    # Closing reader allows subsequent save cleanup to reclaim obsolete generation cleanly
    open_reader.close()
    writer2 = VectorCollectionIndex.load(cfg, "col_async_lock")
    c3 = _chunk("col_async_lock", "d1", 1, "chk_3", 2, "Litigation resolved.")
    writer2.add_embeddings([c3], np.vstack([_deterministic_vec(c3.text)]))
    writer2.save()
    gen_final = writer2.active_generation
    writer2.close()
    assert not (col_dir / "generations" / gen_held_by_reader).exists()
    assert not (col_dir / "generations" / gen_new).exists()
    assert gen_final is not None and (col_dir / "generations" / gen_final).is_dir()

    # Exception & asyncio cancellation MUST release .writer.lock immediately
    with monkeypatch.context() as mp:
        mp.setattr(
            VectorCollectionIndex,
            "_commit_active_pointer",
            classmethod(lambda cls, *a, **kw: (_ for _ in ()).throw(RuntimeError("boom"))),
        )
        failing = VectorCollectionIndex.load(cfg, "col_async_lock")
        c4 = _chunk("col_async_lock", "d1", 1, "chk_4", 3, "Extra chunk")
        failing.add_embeddings([c4], np.vstack([_deterministic_vec(c4.text)]))
        with pytest.raises(RuntimeError, match="boom"):
            failing.save()
        failing.close()

    # Previous committed generation remains intact AND writer lock was released cleanly
    recovered = VectorCollectionIndex.load(cfg, "col_async_lock")
    assert recovered.active_generation == gen_final
    assert recovered.unit_count == 3
    recovered.save()  # Proves lock is not wedged after exception!
    recovered.close()

    # Async cancellation while holding .writer.lock releases it cleanly
    started_embed = asyncio.Event()

    class _CancelStub(_StubEmbeddingService):
        async def embed_texts(self, texts, *, collection_id=None, operation="embeddings"):
            started_embed.set()
            await asyncio.sleep(10)
            return await super().embed_texts(texts, collection_id=collection_id, operation=operation)

    async def _cancel_write():
        task = asyncio.create_task(
            VectorCollectionIndex.build_from_reader(reader, _CancelStub(), cfg)
        )
        await started_embed.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        # Immediately verify subsequent locked build acquires .writer.lock without hanging
        after_cancel = await asyncio.wait_for(
            VectorCollectionIndex.build_from_reader(reader, _StubEmbeddingService(), cfg),
            timeout=5.0,
        )
        after_cancel.close()

    asyncio.run(_cancel_write())


def test_b2121_fail_closed_reader_leases_and_stale_write_rejection(tmp_path, monkeypatch):
    import intelligence.vector_index as vi_mod

    cfg = _make_config(tmp_path, embedding_model="test-embed-4d", embedding_dimensions=4)
    col_id = "col_b2121"

    # 1) Fresh index (no previous generation) saves normally
    fresh = VectorCollectionIndex.create_empty(cfg, col_id)
    c1 = _chunk(col_id, "d1", 1, "chk_1", 0, "Revenue FY2024 100M.")
    fresh.add_embeddings([c1], np.vstack([_deterministic_vec(c1.text)]))
    fresh.save()
    gen1 = fresh.active_generation
    assert gen1 is not None
    fresh.close()

    # 2) Reader lease acquisition failure FAILS CLOSED (never returns unprotected index)
    with monkeypatch.context() as mp:
        mp.setattr(vi_mod, "_try_lock_shared", lambda fd: False)
        mp.setattr(vi_mod.time, "sleep", lambda _: None)
        with pytest.raises(VectorIndexError, match="reader lease"):
            VectorCollectionIndex.load(cfg, col_id)

    # 3) Failed load after acquiring lease releases the reader lease cleanly
    released_leases: list[tuple[int, int]] = []
    orig_release = vi_mod._release_reader_lease

    def spy_release(lease):
        if lease is not None:
            released_leases.append(lease)
        return orig_release(lease)

    with monkeypatch.context() as mp:
        mp.setattr(vi_mod, "_release_reader_lease", spy_release)
        mp.setattr(
            vi_mod,
            "_verify_generation_dir",
            lambda *a, **kw: (_ for _ in ()).throw(CorruptVectorIndexError("simulated verify boom")),
        )
        with pytest.raises(CorruptVectorIndexError, match="simulated verify boom"):
            VectorCollectionIndex.load(cfg, col_id)
    assert len(released_leases) == 1

    # 4) Multiple readers stay safe concurrently (POSIX)
    r1 = VectorCollectionIndex.load(cfg, col_id)
    r2 = VectorCollectionIndex.load(cfg, col_id)
    r3 = VectorCollectionIndex.load(cfg, col_id)
    assert r1.search(_deterministic_vec("revenue"), top_k=1)[0].chunk_id == "chk_1"
    assert r2.search(_deterministic_vec("revenue"), top_k=1)[0].chunk_id == "chk_1"
    assert r3.search(_deterministic_vec("revenue"), top_k=1)[0].chunk_id == "chk_1"
    r1.close()
    r2.close()
    r3.close()

    # 5) Simulated Windows slotted reader leases allow multiple protected readers and fail closed when exhausted
    locked_slots: dict[int, set[int]] = {}  # fd -> set of byte offsets
    fd_positions: dict[int, int] = {}

    class _FakeMsvcrt:
        LK_NBLCK = 1
        LK_LOCK = 2
        LK_UNLCK = 3

        @staticmethod
        def locking(fd: int, mode: int, nbytes: int) -> None:
            pos = fd_positions.get(fd, 0)
            req_slots = set(range(pos, pos + nbytes))
            held_elsewhere = set()
            for other_fd, slots in locked_slots.items():
                if other_fd != fd:
                    held_elsewhere.update(slots)
            if mode in (_FakeMsvcrt.LK_NBLCK, _FakeMsvcrt.LK_LOCK):
                if req_slots & held_elsewhere:
                    raise PermissionError("Windows byte range locked")
                locked_slots.setdefault(fd, set()).update(req_slots)
            elif mode == _FakeMsvcrt.LK_UNLCK:
                if fd in locked_slots:
                    locked_slots[fd].difference_update(req_slots)

    def fake_lseek(fd: int, pos: int, how: int) -> int:
        fd_positions[fd] = pos
        return pos

    with monkeypatch.context() as mp:
        mp.setattr(vi_mod, "fcntl", None)
        mp.setattr(vi_mod, "msvcrt", _FakeMsvcrt)
        mp.setattr(vi_mod.os, "lseek", fake_lseek)
        mp.setattr(vi_mod, "_WINDOWS_READER_SLOTS", 2)
        mp.setattr(vi_mod.time, "sleep", lambda _: None)

        win_r1 = VectorCollectionIndex.load(cfg, col_id)
        win_r2 = VectorCollectionIndex.load(cfg, col_id)
        # Active reader check sees slots held across simulated Windows readers
        gen_dir = collection_vector_index_dir(cfg, col_id) / "generations" / gen1
        assert vi_mod._has_active_reader(gen_dir) is True
        # 3rd concurrent reader when slots exhausted MUST fail closed (never unprotected!)
        with pytest.raises(VectorIndexError, match="reader lease"):
            VectorCollectionIndex.load(cfg, col_id)
        win_r1.close()
        win_r2.close()
        assert vi_mod._has_active_reader(gen_dir) is False

    # 6) Two writers starting from same generation: first succeeds, second stale save is rejected!
    w1 = VectorCollectionIndex.load(cfg, col_id)
    w2 = VectorCollectionIndex.load(cfg, col_id)

    c2 = _chunk(col_id, "d1", 2, "chk_2", 0, "Covenant ratio 1.8x.")
    w1.add_embeddings([c2], np.vstack([_deterministic_vec(c2.text)]))
    w1.save()
    gen2 = w1.active_generation
    assert gen2 is not None and gen2 != gen1
    w1.close()

    c3 = _chunk(col_id, "d1", 3, "chk_3", 0, "Stale writer payload.")
    w2.add_embeddings([c3], np.vstack([_deterministic_vec(c3.text)]))
    with pytest.raises(StaleVectorIndexWriteError, match="Stale write rejected"):
        w2.save()
    assert isinstance(w2, VectorCollectionIndex)
    w2.close()

    # Active index still reflects gen2 cleanly (w2 did not overwrite!)
    current = VectorCollectionIndex.load(cfg, col_id)
    assert current.active_generation == gen2
    assert current.unit_count == 2
    assert current.has_chunk("chk_2") is True
    assert current.has_chunk("chk_3") is False
    current.close()

    # 7) Newly created create_empty() index rejects saving over already-committed collection!
    competing_fresh = VectorCollectionIndex.create_empty(cfg, col_id)
    competing_fresh.add_embeddings(
        [_chunk(col_id, "d9", 1, "chk_overwrite", 0, "Accidental overwrite")],
        np.vstack([_deterministic_vec("Accidental overwrite")]),
    )
    with pytest.raises(StaleVectorIndexWriteError, match="already exists"):
        competing_fresh.save()
    competing_fresh.close()

    still_intact = VectorCollectionIndex.load(cfg, col_id)
    assert still_intact.active_generation == gen2
    assert still_intact.unit_count == 2
    still_intact.close()
