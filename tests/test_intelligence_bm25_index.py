"""Tests for Sprint B2.2 persistent SQLite FTS5 BM25 keyword retrieval."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from pathlib import Path
from typing import Literal

import pytest

from core.config import Config
from core.models import ChunkRecord, DocumentRecord, PageRecord, ProcessingCoverage, ProcessingError, TableRecord, FactRecord
from intelligence.bm25_index import (
    BM25CollectionIndex,
    BM25IndexCompatibilityError,
    BM25IndexConflictError,
    BM25IndexNotFoundError,
    CorruptBM25IndexError,
    build_or_load_bm25_index,
    collection_bm25_index_dir,
    search_bm25_index,
    tokenize_for_bm25,
    tokenize_query_for_bm25,
)
from intelligence.config import IntelligenceConfig
from intelligence.schemas import RetrievalFilter
from repository.sqlite import PageBundle, SqliteCollectionReader, SqliteRepository


def _make_config(tmp_path: Path) -> IntelligenceConfig:
    core = Config(
        database_path=tmp_path / "ledis.sqlite3",
        upload_dir=tmp_path / "uploads",
        processed_dir=tmp_path / "processed",
        index_dir=tmp_path / "indexes",
        openai_api_key=None,
        openai_model="gpt-4.1-mini",
    )
    return IntelligenceConfig.from_core(core)


def _seed_collection(
    repo: SqliteRepository,
    collection_id: str,
    bundles: list[PageBundle],
    docs: list[DocumentRecord] | None = None,
    errors: list[ProcessingError] | None = None,
) -> None:
    if docs is None:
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
    joined_text = page_text if page_text is not None else "\n".join(c[2] for c in chunks)
    return PageBundle(
        page=PageRecord(
            collection_id=collection_id,
            document_id=doc_id,
            page_number=page_number,
            status=status,
            text=joined_text,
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


class _StubReader:
    """Controllable in-memory reader for missing pages, duplicate chunks, and stream checks."""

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
        key = (document_id, page_number)
        if key not in self._pages:
            raise KeyError(key)
        return self._pages[key]

    def iter_tables(
        self,
        document_id: str | None = None,
        page_number: int | None = None,
    ) -> Iterator[TableRecord]:
        return iter(())

    def iter_facts(
        self,
        document_id: str | None = None,
        page_number: int | None = None,
    ) -> Iterator[FactRecord]:
        return iter(())

    def iter_chunks(
        self,
        document_id: str | None = None,
        page_number: int | None = None,
    ) -> Iterator[ChunkRecord]:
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


def test_bm25_tokenizer_preserves_financial_legal_and_date_tokens() -> None:
    tokens = tokenize_for_bm25(
        "Under Section 4.2(b) and U.S. GAAP (ASC-606), FY2024-25 revenue grew 14.5% "
        "to $1,250.50 with +250bps margin expansion on 2025-03-15 and 03/15/2025."
    )
    token_set = set(tokens)
    assert "4_2_b" in token_set
    assert "us" in token_set
    assert "asc_606" in token_set
    assert "fy2024_25" in token_set
    assert "14_5" in token_set
    assert "pct_14_5" in token_set
    assert "usd_1250_50" in token_set
    assert "bps_250" in token_set
    assert "date_2025_03_15" in token_set
    assert "2025_03_15" in token_set
    assert "date_03_15_2025" in token_set
    assert "03_15_2025" in token_set

    # Query tokenizer applies the exact same rules and handles punctuation safely.
    q_tokens = tokenize_query_for_bm25('"$1,250.50" OR NOT ASC-606 * 4.2(b)?')
    assert "usd_1250_50" in q_tokens
    assert "asc_606" in q_tokens
    assert "4_2_b" in q_tokens


def test_bm25_exact_keyword_and_relevance_direction(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    repo = SqliteRepository(config.core)
    _seed_collection(
        repo,
        "col-fin",
        [
            _bundle(
                "col-fin",
                "doc-1",
                1,
                [
                    ("c-weak", 0, "The audit committee reviewed liquidity covenants once during the board meeting alongside general expenses."),
                    ("c-strong", 1, "Covenant compliance certificate: liquidity covenant ratio exceeded minimum liquidity covenant thresholds across all liquidity quarters."),
                ],
            ),
            _bundle(
                "col-fin",
                "doc-1",
                2,
                [
                    ("c-unrelated", 0, "Employee travel reimbursement guidelines and office lease schedules."),
                ],
            ),
        ],
    )

    reader = SqliteCollectionReader("col-fin", config=config.core)
    with BM25CollectionIndex.build_from_reader(reader, config) as idx:
        hits = idx.search("liquidity covenant", top_k=5)
        assert len(hits) == 2
        assert hits[0].chunk_id == "c-strong"
        assert hits[0].rank == 1
        assert hits[1].chunk_id == "c-weak"
        assert hits[1].rank == 2
        # SQLite FTS5 bm25() returns smaller (more negative) values for stronger matches.
        assert hits[0].bm25_score < hits[1].bm25_score
        # Normalized external score preserves descending higher=better ordering.
        assert hits[0].score > hits[1].score


def test_bm25_numerical_and_date_queries(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    repo = SqliteRepository(config.core)
    _seed_collection(
        repo,
        "col-num",
        [
            _bundle(
                "col-num",
                "doc-q1",
                1,
                [
                    ("c-rev", 0, "Segment revenue reached $1,250.50 in Q1 FY2025 ending 2025-03-31."),
                    ("c-margin", 1, "Gross margin improved by 14.5% (+250bps YoY) under ASC-606 clause 4.2(b)."),
                    ("c-eur", 2, "European subsidiary debt covenant threshold is EUR 45.2M."),
                ],
            ),
        ],
    )

    reader = SqliteCollectionReader("col-num", config=config.core)
    with BM25CollectionIndex.build_from_reader(reader, config) as idx:
        rev_hits = idx.search("$1,250.50", top_k=3)
        assert [h.chunk_id for h in rev_hits] == ["c-rev"]

        date_hits = idx.search("2025-03-31", top_k=3)
        assert [h.chunk_id for h in date_hits] == ["c-rev"]

        pct_hits = idx.search("14.5%", top_k=3)
        assert [h.chunk_id for h in pct_hits] == ["c-margin"]

        bps_hits = idx.search("250bps", top_k=3)
        assert [h.chunk_id for h in bps_hits] == ["c-margin"]

        clause_hits = idx.search("4.2(b)", top_k=3)
        assert [h.chunk_id for h in clause_hits] == ["c-margin"]

        # FTS5 operators inside user input must not crash or inject syntax.
        weird_hits = idx.search('covenant OR NOT "foo* ^ NEAR()', top_k=3)
        assert any(h.chunk_id == "c-eur" for h in weird_hits)


def test_bm25_metadata_filtering(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    repo = SqliteRepository(config.core)
    _seed_collection(
        repo,
        "col-flt",
        [
            _bundle("col-flt", "doc-a", 1, [("a-p1", 0, "Capital expenditure outlook 2025")], extraction_method="pymupdf"),
            _bundle("col-flt", "doc-a", 3, [("a-p3", 0, "Capital expenditure outlook breakdown")], extraction_method="tesseract"),
            _bundle("col-flt", "doc-b", 2, [("b-p2", 0, "Capital expenditure board approval")], extraction_method="pymupdf"),
        ],
    )

    reader = SqliteCollectionReader("col-flt", config=config.core)
    with BM25CollectionIndex.build_from_reader(reader, config) as idx:
        doc_filtered = idx.search(
            "capital expenditure",
            top_k=5,
            filters=RetrievalFilter(document_ids=("doc-a",)),
        )
        assert {h.chunk_id for h in doc_filtered} == {"a-p1", "a-p3"}
        assert [h.rank for h in doc_filtered] == [1, 2]

        page_filtered = idx.search(
            "capital expenditure",
            top_k=5,
            filters=RetrievalFilter(min_page=2, max_page=3),
        )
        assert {h.chunk_id for h in page_filtered} == {"a-p3", "b-p2"}

        ocr_filtered = idx.search(
            "capital expenditure",
            top_k=5,
            filters=RetrievalFilter(extraction_methods=("tesseract",)),
        )
        assert [h.chunk_id for h in ocr_filtered] == ["a-p3"]

        table_filtered = idx.search(
            "capital expenditure",
            top_k=5,
            filters=RetrievalFilter(source_types=("table",)),
        )
        assert table_filtered == ()


def test_bm25_collection_isolation_and_reload(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    repo = SqliteRepository(config.core)
    _seed_collection(repo, "col-alpha", [_bundle("col-alpha", "d1", 1, [("alpha-1", 0, "Acquisition synergy savings")])])
    _seed_collection(repo, "col-beta", [_bundle("col-beta", "d1", 1, [("beta-1", 0, "Acquisition restructuring costs")])])

    alpha_dir = collection_bm25_index_dir(config, "col-alpha")
    beta_dir = collection_bm25_index_dir(config, "col-beta")
    assert alpha_dir != beta_dir

    with BM25CollectionIndex.build_from_reader(SqliteCollectionReader("col-alpha", config=config.core), config) as idx_a:
        assert idx_a.collection_id == "col-alpha"
    with BM25CollectionIndex.build_from_reader(SqliteCollectionReader("col-beta", config=config.core), config) as idx_b:
        assert idx_b.collection_id == "col-beta"

    with BM25CollectionIndex.load(config, "col-alpha") as reloaded_a:
        hits_a = search_bm25_index(reloaded_a, "acquisition", top_k=5)
        assert [h.chunk_id for h in hits_a] == ["alpha-1"]
        assert all(h.collection_id == "col-alpha" for h in hits_a)

    with BM25CollectionIndex.load(config, "col-beta") as reloaded_b:
        hits_b = search_bm25_index(reloaded_b, "acquisition", top_k=5)
        assert [h.chunk_id for h in hits_b] == ["beta-1"]
        assert all(h.collection_id == "col-beta" for h in hits_b)

    # Corrupting collection_id inside bm25_state is rejected immediately on load.
    beta_db = beta_dir / "bm25.sqlite3"
    conn = sqlite3.connect(beta_db)
    try:
        conn.execute("UPDATE bm25_state SET collection_id = 'col-alpha' WHERE id = 1")
        conn.commit()
    finally:
        conn.close()

    with pytest.raises(BM25IndexCompatibilityError):
        BM25CollectionIndex.load(config, "col-beta")

    # Reject cross-collection chunk during build.
    rogue_reader = _StubReader(
        "col-alpha",
        chunks=[
            ChunkRecord(
                collection_id="col-beta",
                document_id="d1",
                page_number=1,
                chunk_id="rogue",
                chunk_index=0,
                text="rogue text",
            )
        ],
    )
    with pytest.raises(ValueError, match="belongs to"):
        BM25CollectionIndex.build_from_reader(rogue_reader, config)


def test_bm25_incremental_update_adds_modifies_deletes_and_skips_unchanged(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _make_config(tmp_path)
    repo = SqliteRepository(config.core)
    _seed_collection(
        repo,
        "col-inc",
        [
            _bundle(
                "col-inc",
                "doc-1",
                1,
                [
                    ("c-keep", 0, "Stable annual audit retention terms"),
                    ("c-edit", 1, "Legacy provisional tax liability rate"),
                    ("c-drop", 2, "Temporary obsoleted appendix clause"),
                ],
            )
        ],
    )
    reader = SqliteCollectionReader("col-inc", config=config.core)
    with BM25CollectionIndex.build_from_reader(reader, config, batch_size=2) as initial:
        assert initial.unit_count == 3
        initial_fp = initial.corpus_fingerprint
        initial_created_at = initial.created_at

    # Running update with unchanged corpus must short-circuit without re-tokenizing chunks.
    called_tokens: list[str] = []
    real_tokenize = tokenize_for_bm25

    def _spy_tokenize(text: str) -> list[str]:
        called_tokens.append(text)
        return real_tokenize(text)

    monkeypatch.setattr("intelligence.bm25_index.tokenize_for_bm25", _spy_tokenize)
    with build_or_load_bm25_index(reader, config) as unchanged:
        assert unchanged.corpus_fingerprint == initial_fp
        assert unchanged.created_at == initial_created_at
    assert called_tokens == []

    # Modify c-edit, remove c-drop, add c-new, keep c-keep untouched.
    repo.replace_page_bundles(
        [
            _bundle(
                "col-inc",
                "doc-1",
                1,
                [
                    ("c-keep", 0, "Stable annual audit retention terms"),
                    ("c-edit", 1, "Updated final deferred tax liability rate"),
                    ("c-new", 2, "Supplemental environmental indemnity cap"),
                ],
            )
        ]
    )

    called_tokens.clear()
    with BM25CollectionIndex.update_from_reader(reader, config, batch_size=2) as updated:
        assert updated.unit_count == 3
        assert updated.corpus_fingerprint != initial_fp
        assert updated.created_at == initial_created_at

        # Only modified and added chunks are tokenized — c-keep is NOT re-indexed.
        assert called_tokens == [
            "Updated final deferred tax liability rate",
            "Supplemental environmental indemnity cap",
        ]

        assert [h.chunk_id for h in updated.search("retention", top_k=5)] == ["c-keep"]
        assert updated.search("provisional", top_k=5) == ()
        assert [h.chunk_id for h in updated.search("deferred", top_k=5)] == ["c-edit"]
        assert updated.search("obsoleted", top_k=5) == ()
        assert [h.chunk_id for h in updated.search("indemnity", top_k=5)] == ["c-new"]


def test_bm25_empty_collection_missing_and_partial_pages(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    repo = SqliteRepository(config.core)
    _seed_collection(repo, "col-empty", [])

    empty_reader = SqliteCollectionReader("col-empty", config=config.core)
    with BM25CollectionIndex.build_from_reader(empty_reader, config) as empty_idx:
        assert empty_idx.unit_count == 0
        assert empty_idx.search("revenue", top_k=5) == ()

    # Collection with missing page, failed page, and partial-page error must not crash.
    stub_reader = _StubReader(
        "col-partial",
        chunks=[
            ChunkRecord(
                collection_id="col-partial",
                document_id="doc-p",
                page_number=1,
                chunk_id="c-failed",
                chunk_index=0,
                text="Partial OCR liquidity disclosure",
            ),
            ChunkRecord(
                collection_id="col-partial",
                document_id="doc-p",
                page_number=2,
                chunk_id="c-missing",
                chunk_index=0,
                text="Orphaned chunk missing source page liquidity note",
            ),
        ],
        pages={
            ("doc-p", 1): PageRecord(
                collection_id="col-partial",
                document_id="doc-p",
                page_number=1,
                status="failed",
                text="Partial OCR liquidity disclosure",
                extraction_method="pymupdf+ocr_partial",
            )
        },
        errors=[
            ProcessingError(
                collection_id="col-partial",
                error_id="err-1",
                document_id="doc-p",
                page_number=1,
                stage="ocr",
                message="OCR timeout on table region",
            )
        ],
    )

    with BM25CollectionIndex.build_from_reader(stub_reader, config) as p_idx:
        hits = p_idx.search("liquidity", top_k=5)
        by_id = {h.chunk_id: h for h in hits}
        assert by_id["c-failed"].page_status == "failed"
        assert by_id["c-failed"].is_partial_page is True
        assert by_id["c-failed"].extraction_method == "pymupdf+ocr_partial"
        assert by_id["c-missing"].page_status == "missing"
        assert by_id["c-missing"].is_partial_page is False


def test_bm25_duplicate_chunks_identical_vs_conflicting(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    identical_reader = _StubReader(
        "col-dup",
        chunks=[
            ChunkRecord(
                collection_id="col-dup",
                document_id="d1",
                page_number=1,
                chunk_id="dup-1",
                chunk_index=0,
                text="Identical revenue growth metric",
            ),
            ChunkRecord(
                collection_id="col-dup",
                document_id="d1",
                page_number=1,
                chunk_id="dup-1",
                chunk_index=0,
                text="Identical revenue growth metric",
            ),
        ],
    )
    with BM25CollectionIndex.build_from_reader(identical_reader, config) as idx:
        assert idx.unit_count == 1
        assert len(idx.search("revenue", top_k=5)) == 1

    conflicting_reader = _StubReader(
        "col-conflict",
        chunks=[
            ChunkRecord(
                collection_id="col-conflict",
                document_id="d1",
                page_number=1,
                chunk_id="dup-1",
                chunk_index=0,
                text="Version A metric",
            ),
            ChunkRecord(
                collection_id="col-conflict",
                document_id="d1",
                page_number=1,
                chunk_id="dup-1",
                chunk_index=0,
                text="Version B conflicting metric",
            ),
        ],
    )
    with pytest.raises(BM25IndexConflictError):
        BM25CollectionIndex.build_from_reader(conflicting_reader, config)


def test_bm25_failed_transaction_preserves_prior_index_and_missing_raises(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _make_config(tmp_path)
    with pytest.raises(BM25IndexNotFoundError):
        BM25CollectionIndex.load(config, "nonexistent-col")

    repo = SqliteRepository(config.core)
    _seed_collection(
        repo,
        "col-tx",
        [_bundle("col-tx", "doc-1", 1, [("c-orig", 0, "Original verified covenant text")])],
    )
    reader = SqliteCollectionReader("col-tx", config=config.core)
    with BM25CollectionIndex.build_from_reader(reader, config) as initial:
        orig_fp = initial.corpus_fingerprint

    # Mutate source corpus then simulate failure during incremental update DB transaction.
    repo.replace_page_bundles(
        [_bundle("col-tx", "doc-1", 1, [("c-new", 0, "Replacement failed text")])]
    )

    def _boom_tokenize(text: str) -> list[str]:
        raise RuntimeError("Simulated tokenization crash mid-transaction")

    monkeypatch.setattr("intelligence.bm25_index.tokenize_for_bm25", _boom_tokenize)
    with pytest.raises(RuntimeError, match="Simulated tokenization crash"):
        BM25CollectionIndex.update_from_reader(reader, config)

    monkeypatch.undo()
    # Prior committed BM25 index remains completely intact and queryable.
    with BM25CollectionIndex.load(config, "col-tx") as survived:
        assert survived.corpus_fingerprint == orig_fp
        hits = survived.search("Original", top_k=5)
        assert [h.chunk_id for h in hits] == ["c-orig"]

    # Corrupt bm25_state unit_count mismatch is caught as CorruptBM25IndexError.
    db_path = collection_bm25_index_dir(config, "col-tx") / "bm25.sqlite3"
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("UPDATE bm25_state SET unit_count = 999 WHERE id = 1")
        conn.commit()
    finally:
        conn.close()

    with pytest.raises(CorruptBM25IndexError):
        BM25CollectionIndex.load(config, "col-tx")


def test_bm25_build_atomic_activation_and_failure_injection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import intelligence.bm25_index as bm25_mod

    config = _make_config(tmp_path)
    repo = SqliteRepository(config.core)
    _seed_collection(
        repo,
        "col-act",
        [_bundle("col-act", "doc-1", 1, [("c-base", 0, "Baseline active covenant threshold")])],
    )
    reader = SqliteCollectionReader("col-act", config=config.core)
    with BM25CollectionIndex.build_from_reader(reader, config) as baseline:
        baseline_fp = baseline.corpus_fingerprint

    # Update corpus in repository; any failed rebuild must preserve the active baseline index.
    repo.replace_page_bundles(
        [_bundle("col-act", "doc-1", 1, [("c-new", 0, "Replacement active liquidity limit")])]
    )
    bm25_dir = collection_bm25_index_dir(config, "col-act")

    # 1. Staged database validation failure (PRAGMA integrity_check / metadata tamper caught pre-activation).
    real_validate = bm25_mod._validate_staged_bm25_db

    def _corrupt_before_validate(
        staging_path: Path,
        *,
        expected_collection_id: str,
    ) -> None:
        conn = sqlite3.connect(staging_path)
        try:
            conn.execute("UPDATE bm25_state SET unit_count = 999 WHERE id = 1")
            conn.commit()
        finally:
            conn.close()
        real_validate(staging_path, expected_collection_id=expected_collection_id)

    monkeypatch.setattr(bm25_mod, "_validate_staged_bm25_db", _corrupt_before_validate)
    with pytest.raises(CorruptBM25IndexError):
        BM25CollectionIndex.build_from_reader(reader, config)
    monkeypatch.undo()

    assert [p.name for p in bm25_dir.glob(".staging_bm25_*")] == []
    with BM25CollectionIndex.load(config, "col-act") as survived_1:
        assert survived_1.corpus_fingerprint == baseline_fp
        assert [h.chunk_id for h in survived_1.search("Baseline", top_k=5)] == ["c-base"]

    # 1b. Binary corruption caught by staged PRAGMA integrity_check before activation.
    def _corrupt_bytes_before_validate(
        staging_path: Path,
        *,
        expected_collection_id: str,
    ) -> None:
        staging_path.write_bytes(b"corrupt-sqlite-bytes-0000")
        real_validate(staging_path, expected_collection_id=expected_collection_id)

    monkeypatch.setattr(bm25_mod, "_validate_staged_bm25_db", _corrupt_bytes_before_validate)
    with pytest.raises(CorruptBM25IndexError):
        BM25CollectionIndex.build_from_reader(reader, config)
    monkeypatch.undo()

    assert [p.name for p in bm25_dir.glob(".staging_bm25_*")] == []
    with BM25CollectionIndex.load(config, "col-act") as survived_1b:
        assert survived_1b.corpus_fingerprint == baseline_fp
        assert [h.chunk_id for h in survived_1b.search("Baseline", top_k=5)] == ["c-base"]

    # 2. Failure immediately before activation (post-validation, pre-replace).
    def _fail_pre_activation(
        staging_path: Path,
        final_db_path: Path,
        target_dir: Path,
    ) -> None:
        raise RuntimeError("Simulated pre-activation failure")

    monkeypatch.setattr(bm25_mod, "_activate_staged_bm25_db", _fail_pre_activation)
    with pytest.raises(RuntimeError, match="Simulated pre-activation failure"):
        BM25CollectionIndex.update_from_reader(reader, config, force_rebuild=True)
    monkeypatch.undo()

    assert [p.name for p in bm25_dir.glob(".staging_bm25_*")] == []
    with BM25CollectionIndex.load(config, "col-act") as survived_2:
        assert survived_2.corpus_fingerprint == baseline_fp
        assert [h.chunk_id for h in survived_2.search("Baseline", top_k=5)] == ["c-base"]

    # 3. Activation failure inside os.replace.
    def _fail_os_replace(src: Path, dst: Path) -> None:
        raise OSError("Simulated atomic rename failure")

    monkeypatch.setattr(bm25_mod.os, "replace", _fail_os_replace)
    with pytest.raises(OSError, match="Simulated atomic rename failure"):
        BM25CollectionIndex.build_from_reader(reader, config)
    monkeypatch.undo()

    assert [p.name for p in bm25_dir.glob(".staging_bm25_*")] == []
    with BM25CollectionIndex.load(config, "col-act") as survived_3:
        assert survived_3.corpus_fingerprint == baseline_fp
        assert [h.chunk_id for h in survived_3.search("Baseline", top_k=5)] == ["c-base"]

    # 4. Successful validated activation swaps atomically and leaves no staging leftovers.
    with BM25CollectionIndex.build_from_reader(reader, config) as activated:
        assert activated.unit_count == 1
        assert [h.chunk_id for h in activated.search("Replacement", top_k=5)] == ["c-new"]
        assert activated.search("Baseline", top_k=5) == ()

    assert [p.name for p in bm25_dir.glob(".staging_bm25_*")] == []
    with BM25CollectionIndex.load(config, "col-act") as reloaded:
        assert [h.chunk_id for h in reloaded.search("Replacement", top_k=5)] == ["c-new"]


def test_bm25_bounded_memory_multi_batch_incremental_update_and_rollback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import intelligence.bm25_index as bm25_mod

    # Guard against regression back to collection-sized Python tracking structures.
    assert not hasattr(bm25_mod, "_collect_partial_pages")

    config = _make_config(tmp_path)
    total_initial = 640
    initial_pages: dict[tuple[str, int], PageRecord] = {}
    initial_chunks: list[ChunkRecord] = []
    initial_errors: list[ProcessingError] = []

    for i in range(total_initial):
        page_num = i + 1
        initial_pages[("doc-bulk", page_num)] = PageRecord(
            collection_id="col-bulk",
            document_id="doc-bulk",
            page_number=page_num,
            status="processed",
            text=f"Chunk {i} covenant schedule bmmetric{i:04d}",
            extraction_method="pymupdf+ocr" if i % 2 == 0 else "pymupdf",
        )
        initial_chunks.append(
            ChunkRecord(
                collection_id="col-bulk",
                document_id="doc-bulk",
                page_number=page_num,
                chunk_id=f"c-{i:04d}",
                chunk_index=0,
                text=f"Chunk {i} covenant schedule bmmetric{i:04d}",
            )
        )
        if i % 2 == 0:
            initial_errors.append(
                ProcessingError(
                    collection_id="col-bulk",
                    error_id=f"err-{i:04d}",
                    document_id="doc-bulk",
                    page_number=page_num,
                    stage="ocr",
                    message="Partial OCR warning",
                )
            )

    reader = _StubReader(
        "col-bulk",
        chunks=initial_chunks,
        pages=initial_pages,
        errors=initial_errors,
    )
    with BM25CollectionIndex.build_from_reader(reader, config, batch_size=32) as built:
        assert built.unit_count == 640
        hit_first = built.search("bmmetric0000", top_k=1)
        assert hit_first[0].is_partial_page is True
        hit_odd = built.search("bmmetric0001", top_k=1)
        assert hit_odd[0].is_partial_page is False

    # Prepare next generation:
    # - Keep 0..309 unchanged (310 chunks)
    # - Modify 310..339 (30 chunks)
    # - Delete 340..639 (300 chunks -> > 256 SQL batch size!)
    # - Add 640..699 (60 new chunks)
    # Total live = 400; deleted/modified removed = 330 (> 256 batch loop).
    updated_chunks: list[ChunkRecord] = list(initial_chunks[:310])
    for i in range(310, 340):
        updated_chunks.append(
            ChunkRecord(
                collection_id="col-bulk",
                document_id="doc-bulk",
                page_number=i + 1,
                chunk_id=f"c-{i:04d}",
                chunk_index=0,
                text=f"Amended covenant {i} bmupdated{i:04d}",
            )
        )
    for i in range(640, 700):
        page_num = i + 1
        initial_pages[("doc-bulk", page_num)] = PageRecord(
            collection_id="col-bulk",
            document_id="doc-bulk",
            page_number=page_num,
            status="processed",
            text=f"Added addendum {i} bmaddendum{i:04d}",
            extraction_method="pymupdf",
        )
        updated_chunks.append(
            ChunkRecord(
                collection_id="col-bulk",
                document_id="doc-bulk",
                page_number=page_num,
                chunk_id=f"c-{i:04d}",
                chunk_index=0,
                text=f"Added addendum {i} bmaddendum{i:04d}",
            )
        )

    reader._chunks = updated_chunks  # noqa: SLF001

    # First inject failure AFTER deletion batches and upserts inside transaction -> must roll back completely!
    original_connect = bm25_mod._connect_sqlite

    class _AbortPreCommitConn:
        def __init__(self, inner: sqlite3.Connection) -> None:
            self._inner = inner

        def __getattr__(self, name: str) -> object:
            return getattr(self._inner, name)

        def execute(self, sql: str, params: tuple[object, ...] = ()) -> sqlite3.Cursor:
            if "UPDATE bm25_state" in sql:
                raise RuntimeError("Simulated abort right before commit after deletions")
            return self._inner.execute(sql, params)

    def _wrapped_connect(path: Path, *, read_only: bool = False) -> sqlite3.Connection:
        conn = original_connect(path, read_only=read_only)
        if not read_only and path.name == "bm25.sqlite3":
            return _AbortPreCommitConn(conn)  # type: ignore[return-value]
        return conn

    monkeypatch.setattr(bm25_mod, "_connect_sqlite", _wrapped_connect)
    with pytest.raises(RuntimeError, match="Simulated abort right before commit"):
        BM25CollectionIndex.update_from_reader(reader, config, batch_size=32)
    monkeypatch.undo()

    # Rollback restored all 640 initial chunks intact, including deleted bmmetric0639.
    with BM25CollectionIndex.load(config, "col-bulk") as after_rollback:
        assert after_rollback.unit_count == 640
        assert [h.chunk_id for h in after_rollback.search("bmmetric0639", top_k=1)] == ["c-0639"]
        assert after_rollback.search("bmaddendum0640", top_k=1) == ()

    # Now perform the actual multi-batch incremental update and verify unchanged chunks are NOT re-tokenized.
    tokenized_texts: list[str] = []
    real_tokenize = bm25_mod.tokenize_for_bm25

    def _spy_tokenize(text: str) -> list[str]:
        tokenized_texts.append(text)
        return real_tokenize(text)

    monkeypatch.setattr(bm25_mod, "tokenize_for_bm25", _spy_tokenize)
    with BM25CollectionIndex.update_from_reader(reader, config, batch_size=32) as updated:
        assert updated.unit_count == 400
        # 30 modified + 60 added = 90 tokenized; 310 unchanged were NOT re-tokenized!
        assert len(tokenized_texts) == 90
        assert [h.chunk_id for h in updated.search("bmmetric0000", top_k=1)] == ["c-0000"]
        assert [h.chunk_id for h in updated.search("bmupdated0310", top_k=1)] == ["c-0310"]
        assert updated.search("bmmetric0310", top_k=1) == ()
        assert updated.search("bmmetric0639", top_k=1) == ()
        assert [h.chunk_id for h in updated.search("bmaddendum0699", top_k=1)] == ["c-0699"]
    monkeypatch.undo()

    # Unchanged re-run skips all tokenization cleanly.
    tokenized_texts.clear()
    monkeypatch.setattr(bm25_mod, "tokenize_for_bm25", _spy_tokenize)
    with BM25CollectionIndex.update_from_reader(reader, config, batch_size=32) as noop:
        assert noop.unit_count == 400
    assert tokenized_texts == []


def test_bm25_query_or_matching_single_term_overlap_and_identifiers(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    repo = SqliteRepository(config.core)
    _seed_collection(
        repo,
        "col-or",
        [
            _bundle(
                "col-or",
                "doc-legal",
                1,
                [
                    (
                        "c-multi",
                        0,
                        "Subordinated indenture under ASC-606 clause 4.2(b) settled $1,250.50 on 2025-03-31.",
                    ),
                    (
                        "c-single",
                        1,
                        "Quarterly dividend payment date scheduled for 2025-03-31 without conditions.",
                    ),
                    (
                        "c-none",
                        2,
                        "General human resources handbook and vacation policy.",
                    ),
                ],
            )
        ],
    )
    reader = SqliteCollectionReader("col-or", config=config.core)
    with BM25CollectionIndex.build_from_reader(reader, config) as idx:
        # Query contains 4 canonical clauses; c-single matches ONLY ONE term ("2025-03-31").
        # OR matching recalls both c-multi and c-single, ranking multi-term match above single-term match.
        hits = idx.search("subordinated $1,250.50 ASC-606 2025-03-31", top_k=5)
        assert [h.chunk_id for h in hits] == ["c-multi", "c-single"]
        assert hits[0].bm25_score < hits[1].bm25_score
        assert hits[0].score > hits[1].score
        assert all(h.chunk_id != "c-none" for h in hits)

        # Standalone single identifier queries with OR-safe sanitization preserve matches.
        assert [h.chunk_id for h in idx.search('"ASC-606" OR NOT 4.2(b)', top_k=5)] == ["c-multi"]
        assert [h.chunk_id for h in idx.search("$1,250.50", top_k=5)] == ["c-multi"]
