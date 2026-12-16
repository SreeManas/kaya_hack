"""Comprehensive tests for Developer B IntelligenceStore persistence."""

from __future__ import annotations

import hashlib
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from core.config import Config
from core.models import (
    DocumentRecord,
    FactRecord,
    PageRecord,
    ProcessingCoverage,
)
from engines.coverage import CoverageSummary
from intelligence.config import IntelligenceConfig
from intelligence.schemas import (
    CitationRef,
    CollectionSummaryReport,
    ContradictionItem,
    ContradictionReport,
    ContradictionSide,
    DocumentSummary,
    SummaryClaim,
    TokenUsage,
    VerificationOutcome,
)
from intelligence.store import (
    ApiUsageEntry,
    BudgetExceededError,
    IntelligenceStore,
    PendingReconciliationPayload,
    compute_page_hash,
    list_collections,
)
from repository.database import _connect
from repository.sqlite import PageBundle, SqliteCollectionReader, SqliteRepository


@pytest.fixture
def store_env(tmp_path: Path):
    core_cfg = Config(
        database_path=tmp_path / "db" / "ledis.sqlite3",
        upload_dir=tmp_path / "uploads",
        processed_dir=tmp_path / "processed",
        index_dir=tmp_path / "indexes",
    )
    ai_cfg = IntelligenceConfig.from_core(core_cfg)
    repo = SqliteRepository(core_cfg)
    store = IntelligenceStore(ai_cfg)
    return core_cfg, ai_cfg, repo, store


def _doc(col: str, doc_id: str, pages: int = 3) -> DocumentRecord:
    return DocumentRecord(
        collection_id=col,
        document_id=doc_id,
        source_path=f"/tmp/{doc_id}.pdf",
        page_count=pages,
    )


def _page(col: str, doc_id: str, page_number: int, text: str = "Revenue INR 100 crore") -> PageRecord:
    return PageRecord(
        collection_id=col,
        document_id=doc_id,
        page_number=page_number,
        status="processed",
        text=text,
        extraction_method="native",
    )


def _fact(
    col: str,
    doc_id: str,
    page_number: int,
    fact_id: str,
    *,
    raw_value: str = "INR 100 crore",
    normalized_value: str | None = "1000000000",
    unit: str | None = "INR",
    metric: str | None = "Revenue",
    entity: str | None = None,
    period: str | None = "FY2024-25",
    condition: str | None = None,
    extraction_method: str = "deterministic",
    verification_status: str = "unverified",
    evidence_text: str | None = None,
) -> FactRecord:
    return FactRecord(
        collection_id=col,
        document_id=doc_id,
        page_number=page_number,
        fact_id=fact_id,
        evidence_text=evidence_text or f"{metric or 'Item'}: {raw_value}",
        raw_value=raw_value,
        normalized_value=normalized_value,
        unit=unit,
        metric=metric,
        entity=entity,
        period=period,
        condition=condition,
        extraction_method=extraction_method,
        verification_status=verification_status,
    )


def _outcome(
    col: str,
    doc_id: str,
    page_number: int,
    fact_id: str,
    *,
    status: str = "verified",
    method: str = "deterministic_check",
    rationale: str = "Exact match on source page.",
    page_hash: str = "phash_1",
) -> VerificationOutcome:
    return VerificationOutcome(
        collection_id=col,
        document_id=doc_id,
        page_number=page_number,
        fact_id=fact_id,
        status=status,
        method=method,
        rationale=rationale,
        page_hash=page_hash,
    )


def _summary_report(col: str, fingerprint: str = "fp_1") -> CollectionSummaryReport:
    cov = ProcessingCoverage(
        documents_total=1,
        documents_without_page_count=0,
        pages_total=2,
        pages_processed=2,
        pages_failed=0,
    )
    cov_sum = CoverageSummary(
        coverage=cov,
        full_pages=2,
        partial_pages=0,
        document_errors=0,
        full_success_rate=1.0,
        processed_rate=1.0,
        attempted_rate=1.0,
    )
    cit = CitationRef(
        collection_id=col,
        document_id="d1",
        page_number=1,
        quote="Revenue INR 100 crore",
        verified_on_page=True,
    )
    claim = SummaryClaim(text="Revenue was INR 100 crore.", citations=(cit,))
    doc_sum = DocumentSummary(
        collection_id=col,
        document_id="d1",
        display_name="report.pdf",
        claims=(claim,),
        coverage_note="All pages processed.",
    )
    return CollectionSummaryReport(
        collection_id=col,
        corpus_fingerprint=fingerprint,
        coverage_summary=cov_sum,
        executive_claims=(claim,),
        documents=(doc_sum,),
        usage=TokenUsage(
            prompt_tokens=100,
            completion_tokens=40,
            total_tokens=140,
            estimated_cost_usd=0.002,
            model="gpt-4o-mini",
        ),
    )


def _contradiction_report(col: str, fingerprint: str = "fp_1") -> ContradictionReport:
    side_a = ContradictionSide(
        document_id="d1",
        page_number=1,
        fact_id="f1",
        claim="Margin limit is 5%",
        evidence_text="Must not exceed 5%",
        raw_value="must not exceed 5%",
        normalized_value="5",
        unit="%",
        period="FY2024-25",
        condition="must not exceed",
    )
    side_b = ContradictionSide(
        document_id="d2",
        page_number=2,
        fact_id="f2",
        claim="Margin reported as 7%",
        evidence_text="Reported margin 7%",
        raw_value="7%",
        normalized_value="7",
        unit="%",
        period="FY2024-25",
    )
    item = ContradictionItem(
        contradiction_id="con_1",
        collection_id=col,
        kind="condition",
        severity="high",
        topic="Margin limit",
        explanation="7% exceeds 5% threshold.",
        side_a=side_a,
        side_b=side_b,
    )
    return ContradictionReport(
        collection_id=col,
        corpus_fingerprint=fingerprint,
        items=(item,),
    )


def test_database_initialization_wal_and_strict_tables(store_env):
    core_cfg, ai_cfg, _, store = store_env
    expected_path = core_cfg.processed_dir / "intelligence.sqlite3"
    assert store.database_path == expected_path
    assert store.config == ai_cfg
    assert expected_path.is_file()

    # Idempotent re-initialization preserves data.
    store.record_api_usage(
        "c1",
        "embeddings",
        TokenUsage(prompt_tokens=10, completion_tokens=0, total_tokens=10, model="text-embedding-3-small"),
    )
    store_reinit = IntelligenceStore(ai_cfg)
    assert store_reinit.get_api_usage_totals("c1").prompt_tokens == 10

    with closing(_connect(expected_path)) as conn:
        assert conn.execute("PRAGMA journal_mode").fetchone() == ("wal",)
        assert conn.execute("PRAGMA foreign_keys").fetchone() == (1,)

        tables = {
            row[1]: row[5]  # (schema, name, type, ncol, wr, strict) in PRAGMA table_list
            for row in conn.execute("PRAGMA table_list").fetchall()
            if row[0] == "main" and not row[1].startswith("sqlite_")
        }
        expected_tables = {
            "fact_verifications",
            "llm_facts",
            "summaries",
            "contradictions",
            "api_usage_log",
            "api_usage_reservations",
        }
        assert set(tables) == expected_tables
        assert all(strict == 1 for strict in tables.values())

        # STRICT type and CHECK enforcement.
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO fact_verifications "
                "(collection_id, fact_id, document_id, page_number, status, method, rationale, page_hash) "
                "VALUES ('c1', 'f1', 'd1', 'not_an_int', 'verified', 'deterministic_check', 'ok', 'h1')"
            )
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO summaries (collection_id, corpus_fingerprint, payload_json) "
                "VALUES ('c1', 'fp', '{invalid json}')"
            )


def test_verifications_round_trip_and_collection_isolation(store_env):
    _, _, _, store = store_env
    store.save_verifications(
        "col_a",
        [
            _outcome("col_a", "d1", 1, "shared_fid", status="verified", rationale="Matched A"),
            _outcome("col_a", "d1", 2, "f2", status="rejected", rationale="Mismatch"),
        ],
    )
    store.save_verifications(
        "col_b",
        [
            _outcome("col_b", "d1", 1, "shared_fid", status="unverified", rationale="Pending B"),
        ],
    )

    # Upsert update for col_a without affecting col_b.
    store.save_verifications(
        "col_a",
        [_outcome("col_a", "d1", 1, "shared_fid", status="rejected", method="llm_check", rationale="Updated A")],
    )

    res_a = store.get_verifications("col_a")
    res_b = store.get_verifications("col_b")
    assert set(res_a) == {"shared_fid", "f2"}
    assert res_a["shared_fid"].status == "rejected"
    assert res_a["shared_fid"].method == "llm_check"
    assert res_b["shared_fid"].status == "unverified"
    assert res_b["shared_fid"].rationale == "Pending B"
    assert store.get_verifications("col_missing") == {}


def test_llm_facts_round_trip_isolation_and_duplicate_handling(store_env):
    _, _, _, store = store_env
    f_a1 = _fact(
        "col_a",
        "d1",
        1,
        "llm_1",
        entity="Acme Corp",
        extraction_method="llm",
        evidence_text="Acme Corp revenue reached INR 100 crore.",
    )
    f_b1 = _fact(
        "col_b",
        "d1",
        1,
        "llm_1",
        raw_value="USD 50 million",
        normalized_value="50000000",
        unit="USD",
        entity="Beta Ltd",
        extraction_method="llm",
    )

    store.save_llm_facts("col_a", [f_a1], page_hashes={("d1", 1): "hash_p1"})
    store.save_llm_facts("col_b", [f_b1])

    loaded_a = list(store.iter_llm_facts("col_a"))
    loaded_b = list(store.iter_llm_facts("col_b"))
    assert loaded_a == [f_a1]
    assert loaded_b == [f_b1]

    # Idempotent re-save of identical FactRecord succeeds.
    store.save_llm_facts("col_a", [f_a1])
    assert list(store.iter_llm_facts("col_a")) == [f_a1]

    # Conflicting duplicate ID against DB is rejected.
    conflicting = f_a1.model_copy(update={"raw_value": "INR 999 crore"})
    with pytest.raises(ValueError, match="Conflicting existing fact"):
        store.save_llm_facts("col_a", [conflicting])

    # Conflicting duplicate ID inside same batch is rejected.
    with pytest.raises(ValueError, match="Conflicting duplicate fact_id"):
        store.save_llm_facts(
            "col_a",
            [
                _fact("col_a", "d1", 2, "dup_id", raw_value="10", extraction_method="llm"),
                _fact("col_a", "d1", 2, "dup_id", raw_value="20", extraction_method="llm"),
            ],
        )


def test_iter_merged_facts_overlay_filtering_and_preservation(store_env):
    core_cfg, _, repo, store = store_env
    repo.upsert_documents([_doc("col_1", "d1", 2), _doc("col_1", "d2", 1)])
    d1_p1_text = "Revenue INR 100 crore\nMargin 18.5%"
    d1_p2_text = "Plant X capacity at least 25 MW in FY2025."
    d2_p1_text = "Leverage Limit: must not exceed 5%\nLiability USD 99"
    repo.replace_page_bundle(
        PageBundle(
            page=_page("col_1", "d1", 1, d1_p1_text),
            facts=(
                _fact("col_1", "d1", 1, "det_1", raw_value="INR 100 crore", normalized_value="1000000000"),
                _fact("col_1", "d1", 1, "det_2", raw_value="18.5%", normalized_value="18.5", unit="%", metric="Margin"),
            ),
        )
    )
    repo.replace_page_bundle(PageBundle(page=_page("col_1", "d1", 2, d1_p2_text)))
    repo.replace_page_bundle(
        PageBundle(
            page=_page("col_1", "d2", 1, d2_p1_text),
            facts=(
                _fact("col_1", "d2", 1, "det_3", raw_value="must not exceed 5%", normalized_value="5", unit="%", condition="must not exceed"),
            ),
        )
    )

    llm_d1 = _fact(
        "col_1",
        "d1",
        2,
        "llm_1",
        raw_value="25 MW",
        normalized_value="25",
        unit="MW",
        metric="Capacity",
        entity="Plant X",
        period="FY2025",
        condition="at least",
        extraction_method="llm",
        evidence_text=d1_p2_text,
    )
    llm_d2_rej = _fact(
        "col_1",
        "d2",
        1,
        "llm_2",
        raw_value="USD 99",
        normalized_value="99",
        unit="USD",
        extraction_method="llm",
    )
    # Also save a duplicate fact_id matching det_1 to prove iter_merged_facts skips duplicate IDs.
    dup_det = _fact("col_1", "d1", 1, "det_1", raw_value="INR 100 crore", normalized_value="1000000000")
    reader = SqliteCollectionReader("col_1", config=core_cfg)
    store.save_llm_facts("col_1", [llm_d1, llm_d2_rej, dup_det], reader=reader)

    # Verify det_1, reject det_3 and llm_2; leave det_2 and llm_1 without overlay (must stay unverified).
    store.save_verifications(
        "col_1",
        [
            _outcome("col_1", "d1", 1, "det_1", status="verified", page_hash=compute_page_hash(d1_p1_text)),
            _outcome("col_1", "d2", 1, "det_3", status="rejected", page_hash=compute_page_hash(d2_p1_text)),
            _outcome("col_1", "d2", 1, "llm_2", status="rejected", method="llm_check", page_hash=compute_page_hash(d2_p1_text)),
        ],
    )

    merged_all = list(store.iter_merged_facts(reader))
    assert [f.fact_id for f in merged_all] == ["det_1", "det_2", "det_3", "llm_1", "llm_2"]

    by_id = {f.fact_id: f for f in merged_all}
    assert by_id["det_1"].verification_status == "verified"
    assert by_id["det_2"].verification_status == "unverified"
    assert by_id["det_3"].verification_status == "rejected"
    assert by_id["llm_1"].verification_status == "unverified"
    assert by_id["llm_2"].verification_status == "rejected"

    # Original fields preserved verbatim.
    assert by_id["det_1"].raw_value == "INR 100 crore"
    assert by_id["det_1"].normalized_value == "1000000000"
    assert by_id["det_1"].evidence_text == "Revenue: INR 100 crore"
    assert by_id["det_1"].page_number == 1
    assert by_id["llm_1"].entity == "Plant X"
    assert by_id["llm_1"].condition == "at least"

    # Document filtering.
    d1_only = list(store.iter_merged_facts(reader, document_id="d1"))
    assert [f.fact_id for f in d1_only] == ["det_1", "det_2", "llm_1"]

    # Rejected-fact filtering.
    accepted_only = list(store.iter_merged_facts(reader, include_rejected=False))
    assert [f.fact_id for f in accepted_only] == ["det_1", "det_2", "llm_1"]

    # Original ledis.sqlite3 deterministic facts remain unverified.
    assert all(f.verification_status == "unverified" for f in reader.iter_facts())


def test_iter_merged_facts_streams_across_multiple_batches(store_env):
    core_cfg, _, repo, store = store_env
    repo.upsert_documents([_doc("col_stream", "d1", 1)])
    page_text = "Revenue INR 100 crore"
    many_facts = tuple(
        _fact("col_stream", "d1", 1, f"f_{i:04d}", raw_value=str(i), normalized_value=str(i), unit=None)
        for i in range(300)
    )
    repo.replace_page_bundle(PageBundle(page=_page("col_stream", "d1", 1, page_text), facts=many_facts))
    store.save_verifications(
        "col_stream",
        [_outcome("col_stream", "d1", 1, "f_0299", status="verified", page_hash=compute_page_hash(page_text))],
    )

    reader = SqliteCollectionReader("col_stream", config=core_cfg)
    merged = list(store.iter_merged_facts(reader))
    assert len(merged) == 300
    assert merged[0].verification_status == "unverified"
    assert merged[-1].verification_status == "verified"


def test_stale_verification_invalidated_when_source_page_changes(store_env):
    core_cfg, _, repo, store = store_env
    repo.upsert_documents([_doc("col_stale_ver", "d1", 1)])
    orig_text = "Revenue: INR 100 crore"
    orig_fact = _fact("col_stale_ver", "d1", 1, "f1", evidence_text=orig_text)
    repo.replace_page_bundle(PageBundle(page=_page("col_stale_ver", "d1", 1, orig_text), facts=(orig_fact,)))

    store.save_verifications(
        "col_stale_ver",
        [
            _outcome(
                "col_stale_ver",
                "d1",
                1,
                "f1",
                status="verified",
                page_hash=compute_page_hash(orig_text),
            )
        ],
    )
    reader = SqliteCollectionReader("col_stale_ver", config=core_cfg)
    assert list(store.iter_merged_facts(reader))[0].verification_status == "verified"
    assert not store.find_stale_facts(reader).has_stale_artifacts

    # Source page is updated on retry with changed text while deterministic fact remains unverified.
    updated_text = "Revenue: INR 100 crore (restated)"
    updated_fact = _fact("col_stale_ver", "d1", 1, "f1", evidence_text=updated_text)
    repo.replace_page_bundle(PageBundle(page=_page("col_stale_ver", "d1", 1, updated_text), facts=(updated_fact,)))

    merged = list(store.iter_merged_facts(reader))
    assert len(merged) == 1
    assert merged[0].verification_status == "unverified"
    assert merged[0] == updated_fact  # Original deterministic record preserved unaltered.

    stale_report = store.find_stale_facts(reader)
    assert stale_report.has_stale_artifacts
    assert stale_report.stale_verification_fact_ids == ("f1",)


def test_stale_and_missing_hash_llm_facts_excluded_and_observable(store_env):
    core_cfg, _, repo, store = store_env
    repo.upsert_documents([_doc("col_stale_llm", "d1", 2)])
    p1_text = "Acme Corp revenue INR 100 crore."
    p2_text = "Beta Corp margin 15%."
    repo.replace_page_bundle(PageBundle(page=_page("col_stale_llm", "d1", 1, p1_text)))
    repo.replace_page_bundle(PageBundle(page=_page("col_stale_llm", "d1", 2, p2_text)))

    reader = SqliteCollectionReader("col_stale_llm", config=core_cfg)
    llm_fresh = _fact("col_stale_llm", "d1", 1, "llm_fresh", entity="Acme Corp", extraction_method="llm")
    llm_no_hash = _fact("col_stale_llm", "d1", 2, "llm_no_hash", entity="Beta Corp", extraction_method="llm")

    # Reject empty/blank hashes in explicit page_hashes and mismatched reader.
    with pytest.raises(ValueError, match="nonblank"):
        store.save_llm_facts("col_stale_llm", [llm_fresh], page_hashes={("d1", 1): "   "})
    with pytest.raises(ValueError, match="Reader belongs to"):
        store.save_llm_facts("other_col", [llm_fresh], reader=reader)

    store.save_llm_facts("col_stale_llm", [llm_fresh], reader=reader)
    store.save_llm_facts("col_stale_llm", [llm_no_hash])  # Missing hash -> stored as NULL, not "".
    store.save_verifications(
        "col_stale_llm",
        [
            _outcome("col_stale_llm", "d1", 1, "llm_fresh", status="verified", page_hash=compute_page_hash(p1_text)),
            _outcome("col_stale_llm", "d1", 2, "llm_no_hash", status="verified", page_hash=compute_page_hash(p2_text)),
        ],
    )

    with closing(_connect(store.database_path)) as conn:
        row = conn.execute(
            "SELECT page_hash FROM llm_facts WHERE collection_id = ? AND fact_id = ?",
            ("col_stale_llm", "llm_no_hash"),
        ).fetchone()
        assert row == (None,)

    # Only llm_fresh is emitted; llm_no_hash is excluded and reported as missing_hash/stale.
    merged_before = list(store.iter_merged_facts(reader))
    assert [f.fact_id for f in merged_before] == ["llm_fresh"]
    assert merged_before[0].verification_status == "verified"

    stale_before = store.find_stale_facts(reader)
    assert stale_before.stale_llm_fact_ids == ("llm_no_hash",)
    assert stale_before.missing_hash_llm_fact_ids == ("llm_no_hash",)

    # Now mutate page 1 -> llm_fresh and its verification become stale and excluded.
    repo.replace_page_bundle(PageBundle(page=_page("col_stale_llm", "d1", 1, "Acme Corp revenue INR 200 crore.")))
    assert list(store.iter_merged_facts(reader)) == []

    stale_after = store.find_stale_facts(reader)
    assert stale_after.stale_verification_fact_ids == ("llm_fresh",)
    assert stale_after.stale_llm_fact_ids == ("llm_fresh", "llm_no_hash")
    assert stale_after.missing_hash_llm_fact_ids == ("llm_no_hash",)


def test_multi_batch_save_llm_facts_and_cross_batch_rollback(store_env):
    core_cfg, _, repo, store = store_env
    repo.upsert_documents([_doc("col_batch_llm", "d1", 1)])
    page_text = "Batch page text"
    repo.replace_page_bundle(PageBundle(page=_page("col_batch_llm", "d1", 1, page_text)))
    reader = SqliteCollectionReader("col_batch_llm", config=core_cfg)

    stream_facts = (
        _fact("col_batch_llm", "d1", 1, f"llm_{i:04d}", raw_value=str(i), normalized_value=str(i), extraction_method="llm")
        for i in range(300)
    )
    store.save_llm_facts("col_batch_llm", stream_facts, reader=reader)
    assert len(list(store.iter_merged_facts(reader))) == 300

    # Cross-batch conflict in another collection: item 0 is in batch 1, item 260 conflicts in batch 2.
    repo.upsert_documents([_doc("col_batch_fail", "d1", 1)])
    repo.replace_page_bundle(PageBundle(page=_page("col_batch_fail", "d1", 1, page_text)))
    fail_reader = SqliteCollectionReader("col_batch_fail", config=core_cfg)

    def failing_stream():
        for i in range(260):
            yield _fact("col_batch_fail", "d1", 1, f"llm_{i:04d}", raw_value=str(i), extraction_method="llm")
        yield _fact("col_batch_fail", "d1", 1, "llm_0000", raw_value="CONFLICT", extraction_method="llm")

    with pytest.raises(ValueError, match="Conflicting existing fact"):
        store.save_llm_facts("col_batch_fail", failing_stream(), reader=fail_reader)

    assert list(store.iter_llm_facts("col_batch_fail")) == []


def test_summary_and_contradiction_round_trip_and_upsert(store_env):
    _, _, _, store = store_env
    assert store.get_summary("col_a") is None
    assert store.get_contradictions("col_a") is None

    s1 = _summary_report("col_a", fingerprint="fp_1")
    s2 = _summary_report("col_a", fingerprint="fp_2")
    s_other = _summary_report("col_b", fingerprint="fp_b")
    store.save_summary(s1)
    store.save_summary(s2)
    store.save_summary(s_other)

    assert store.get_summary("col_a") == s2
    assert store.get_summary("col_b") == s_other

    c1 = _contradiction_report("col_a", fingerprint="fp_1")
    c2 = _contradiction_report("col_a", fingerprint="fp_2")
    c_other = _contradiction_report("col_b", fingerprint="fp_b")
    store.save_contradictions(c1)
    store.save_contradictions(c2)
    store.save_contradictions(c_other)

    assert store.get_contradictions("col_a") == c2
    assert store.get_contradictions("col_b") == c_other


def test_api_usage_logging_and_aggregation(store_env):
    _, _, _, store = store_env
    empty_totals = store.get_api_usage_totals("col_empty")
    assert empty_totals.request_count == 0
    assert empty_totals.total_tokens == 0
    assert empty_totals.estimated_cost_usd == 0.0

    row_id = store.record_api_usage(
        "col_a",
        "embeddings",
        TokenUsage(
            prompt_tokens=200,
            completion_tokens=0,
            total_tokens=200,
            estimated_cost_usd=0.001,
            model="text-embedding-3-small",
        ),
    )
    assert row_id >= 1

    store.save_api_usage(
        [
            ApiUsageEntry(
                collection_id="col_a",
                operation="summarization",
                model="gpt-4o-mini",
                prompt_tokens=500,
                completion_tokens=150,
                estimated_cost_usd=0.004,
            ),
            ApiUsageEntry(
                collection_id="col_b",
                operation="qa",
                model="gpt-4o-mini",
                prompt_tokens=900,
                completion_tokens=100,
                estimated_cost_usd=0.01,
            ),
        ]
    )

    entries_a = list(store.iter_api_usage("col_a"))
    assert len(entries_a) == 2
    assert [e.operation for e in entries_a] == ["embeddings", "summarization"]

    totals_a = store.get_api_usage_totals("col_a")
    assert totals_a.request_count == 2
    assert totals_a.prompt_tokens == 700
    assert totals_a.completion_tokens == 150
    assert totals_a.total_tokens == 850
    assert totals_a.estimated_cost_usd == pytest.approx(0.005)

    totals_b = store.get_api_usage_totals("col_b")
    assert totals_b.request_count == 1
    assert totals_b.total_tokens == 1000


def test_atomic_rollback_on_failed_batches_and_empty_inputs(store_env):
    _, _, _, store = store_env
    # Empty inputs are safe no-ops.
    store.save_verifications("col_a", [])
    store.save_llm_facts("col_a", [])
    store.save_api_usage([])

    # Seed valid initial records.
    initial_v = _outcome("col_a", "d1", 1, "f_keep", status="verified")
    initial_f = _fact("col_a", "d1", 1, "llm_keep", extraction_method="llm")
    store.save_verifications("col_a", [initial_v])
    store.save_llm_facts("col_a", [initial_f])

    # Verification batch fails on mismatched collection_id -> nothing saved.
    with pytest.raises(ValueError, match="belongs to"):
        store.save_verifications(
            "col_a",
            [
                _outcome("col_a", "d1", 1, "f_new", status="rejected"),
                _outcome("col_b", "d1", 1, "f_bad", status="verified"),
            ],
        )
    assert set(store.get_verifications("col_a")) == {"f_keep"}

    # LLM fact batch fails mid-transaction on conflict with llm_keep -> f_new rolled back too.
    with pytest.raises(ValueError, match="Conflicting existing fact"):
        store.save_llm_facts(
            "col_a",
            [
                _fact("col_a", "d1", 1, "llm_new", extraction_method="llm"),
                initial_f.model_copy(update={"raw_value": "CHANGED"}),
            ],
        )
    assert [f.fact_id for f in store.iter_llm_facts("col_a")] == ["llm_keep"]


def test_concurrent_writes_are_thread_safe(store_env):
    _, ai_cfg, _, store = store_env

    def worker(idx: int) -> None:
        local_store = IntelligenceStore(ai_cfg)
        local_store.save_verifications(
            "col_concurrent",
            [_outcome("col_concurrent", "d1", 1, f"f_{idx}", status="verified")],
        )
        local_store.save_llm_facts(
            "col_concurrent",
            [_fact("col_concurrent", "d1", 1, f"llm_{idx}", extraction_method="llm")],
        )
        local_store.record_api_usage(
            "col_concurrent",
            "qa",
            TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15, estimated_cost_usd=0.001, model="gpt-4o-mini"),
        )

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(worker, range(24)))

    assert len(store.get_verifications("col_concurrent")) == 24
    assert len(list(store.iter_llm_facts("col_concurrent"))) == 24
    assert store.get_api_usage_totals("col_concurrent").request_count == 24


def test_original_ledis_database_remains_untouched(store_env):
    core_cfg, ai_cfg, repo, store = store_env

    # Empty/missing DB check for list_collections.
    repo.upsert_documents([_doc("col_orig", "d1", 1)])
    repo.replace_page_bundle(
        PageBundle(
            page=_page("col_orig", "d1", 1),
            facts=(_fact("col_orig", "d1", 1, "f1"),),
        )
    )

    before_sha = hashlib.sha256(core_cfg.database_path.read_bytes()).hexdigest()

    collections = list_collections(ai_cfg)
    assert len(collections) == 1
    assert collections[0].collection_id == "col_orig"
    assert collections[0].documents_total == 1
    assert collections[0].pages_processed == 1
    assert collections[0].pages_failed == 0

    reader = SqliteCollectionReader("col_orig", config=core_cfg)
    page_hash = compute_page_hash("Revenue INR 100 crore")
    store.save_verifications("col_orig", [_outcome("col_orig", "d1", 1, "f1", status="verified", page_hash=page_hash)])
    store.save_llm_facts("col_orig", [_fact("col_orig", "d1", 1, "llm_1", extraction_method="llm")], reader=reader)
    store.save_summary(_summary_report("col_orig"))
    store.save_contradictions(_contradiction_report("col_orig"))
    store.record_api_usage(
        "col_orig",
        "qa",
        TokenUsage(prompt_tokens=50, completion_tokens=20, total_tokens=70, model="gpt-4o-mini"),
    )
    merged = list(store.iter_merged_facts(reader))
    assert len(merged) == 2

    after_sha = hashlib.sha256(core_cfg.database_path.read_bytes()).hexdigest()
    assert after_sha == before_sha
    assert list(reader.iter_facts())[0].verification_status == "unverified"


def test_lazy_batch_iteration_does_not_consume_generator_eagerly(store_env):
    core_cfg, _, repo, store = store_env
    repo.upsert_documents([_doc("col_lazy", "d1", 1)])
    page_text = "Lazy batch text"
    repo.replace_page_bundle(PageBundle(page=_page("col_lazy", "d1", 1, page_text)))
    reader = SqliteCollectionReader("col_lazy", config=core_cfg)
    page_hash = compute_page_hash(page_text)

    # 1) save_verifications: batch 1 fails at item 5 -> later batches must not be pulled.
    ver_yielded = 0

    def ver_gen():
        nonlocal ver_yielded
        for i in range(600):
            ver_yielded += 1
            if i == 5:
                yield _outcome("wrong_col", "d1", 1, f"f_{i}", page_hash=page_hash)
            else:
                yield _outcome("col_lazy", "d1", 1, f"f_{i}", page_hash=page_hash)

    with pytest.raises(ValueError, match="belongs to"):
        store.save_verifications("col_lazy", ver_gen())
    assert ver_yielded == 256
    assert store.get_verifications("col_lazy") == {}

    # 2) save_llm_facts: batch 1 fails at item 10 -> batch 2+ must not be pulled.
    fact_yielded = 0

    def fact_gen():
        nonlocal fact_yielded
        for i in range(600):
            fact_yielded += 1
            if i == 10:
                yield _fact("wrong_col", "d1", 1, f"llm_{i}", extraction_method="llm")
            else:
                yield _fact("col_lazy", "d1", 1, f"llm_{i}", extraction_method="llm")

    with pytest.raises(ValueError, match="belongs to"):
        store.save_llm_facts("col_lazy", fact_gen(), reader=reader)
    assert fact_yielded == 256
    assert list(store.iter_llm_facts("col_lazy")) == []

    # 3) save_api_usage: batch 2 fails at item 260 -> batch 3 must not be pulled and batch 1 rolls back.
    usage_yielded = 0

    def usage_gen():
        nonlocal usage_yielded
        for i in range(600):
            usage_yielded += 1
            if i == 260:
                raise RuntimeError("stop in batch 2")
            yield ApiUsageEntry(
                collection_id="col_lazy",
                operation="embeddings",
                model="text-embedding-3-small",
                prompt_tokens=10,
                completion_tokens=0,
                estimated_cost_usd=0.0001,
            )

    with pytest.raises(RuntimeError, match="stop in batch 2"):
        store.save_api_usage(usage_gen())
    assert usage_yielded == 261
    assert store.get_api_usage_totals("col_lazy").request_count == 0


def test_multi_batch_writes_and_later_batch_rollback(store_env):
    core_cfg, _, repo, store = store_env
    repo.upsert_documents([_doc("col_multi", "d1", 1)])
    page_text = "Multi batch page"
    repo.replace_page_bundle(PageBundle(page=_page("col_multi", "d1", 1, page_text)))
    reader = SqliteCollectionReader("col_multi", config=core_cfg)
    page_hash = compute_page_hash(page_text)

    # Persist >256 verifications, >256 LLM facts, and >256 usage entries via generators.
    store.save_verifications(
        "col_multi",
        (_outcome("col_multi", "d1", 1, f"llm_{i:04d}", status="verified", page_hash=page_hash) for i in range(320)),
    )
    store.save_llm_facts(
        "col_multi",
        (_fact("col_multi", "d1", 1, f"llm_{i:04d}", raw_value=str(i), extraction_method="llm") for i in range(320)),
        reader=reader,
    )
    store.save_api_usage(
        ApiUsageEntry(
            collection_id="col_multi",
            operation="embeddings",
            model="text-embedding-3-small",
            prompt_tokens=5,
            completion_tokens=0,
            estimated_cost_usd=0.0001,
        )
        for _ in range(320)
    )

    merged = list(store.iter_merged_facts(reader))
    assert len(merged) == 320
    assert all(f.verification_status == "verified" for f in merged)
    assert store.get_api_usage_totals("col_multi").request_count == 320

    # Later batch failure rolls back all earlier batches in save_verifications too.
    def failing_ver_batches():
        for i in range(260):
            yield _outcome("col_multi", "d1", 1, f"new_v_{i}", status="rejected", page_hash=page_hash)
        yield _outcome("other_col", "d1", 1, "bad_v", status="verified", page_hash=page_hash)

    with pytest.raises(ValueError, match="belongs to"):
        store.save_verifications("col_multi", failing_ver_batches())
    assert len(store.get_verifications("col_multi")) == 320
    assert "new_v_0" not in store.get_verifications("col_multi")


def test_resaving_identical_llm_fact_does_not_refresh_stale_hash(store_env):
    core_cfg, _, repo, store = store_env
    repo.upsert_documents([_doc("col_norefresh", "d1", 1)])
    orig_text = "Original revenue INR 100 crore"
    updated_text = "Updated revenue INR 250 crore"
    hash_orig = compute_page_hash(orig_text)
    hash_updated = compute_page_hash(updated_text)
    assert hash_orig != hash_updated

    repo.replace_page_bundle(PageBundle(page=_page("col_norefresh", "d1", 1, orig_text)))
    reader = SqliteCollectionReader("col_norefresh", config=core_cfg)
    llm_fact = _fact(
        "col_norefresh",
        "d1",
        1,
        "llm_rev",
        raw_value="INR 100 crore",
        normalized_value="1000000000",
        evidence_text=orig_text,
        extraction_method="llm",
    )

    store.save_llm_facts("col_norefresh", [llm_fact], reader=reader)
    store.save_verifications(
        "col_norefresh",
        [_outcome("col_norefresh", "d1", 1, "llm_rev", status="verified", page_hash=hash_orig)],
    )

    # Re-saving identical fact when page is unchanged preserves original valid hash and verification.
    store.save_llm_facts("col_norefresh", [llm_fact], reader=reader)
    assert [f.fact_id for f in store.iter_merged_facts(reader)] == ["llm_rev"]

    # Source page changes -> fact becomes stale.
    repo.replace_page_bundle(PageBundle(page=_page("col_norefresh", "d1", 1, updated_text)))

    # Attempting to save the identical old FactRecord with the new reader or new page_hashes
    # MUST NOT overwrite the original stored page_hash.
    store.save_llm_facts("col_norefresh", [llm_fact], reader=reader)
    store.save_llm_facts("col_norefresh", [llm_fact], page_hashes={("d1", 1): hash_updated})

    with closing(_connect(store.database_path)) as conn:
        stored_hash = conn.execute(
            "SELECT page_hash FROM llm_facts WHERE collection_id = ? AND fact_id = ?",
            ("col_norefresh", "llm_rev"),
        ).fetchone()[0]
    assert stored_hash == hash_orig

    # Stale fact remains excluded from iter_merged_facts and reported by find_stale_facts.
    assert list(store.iter_merged_facts(reader)) == []
    stale = store.find_stale_facts(reader)
    assert stale.stale_llm_fact_ids == ("llm_rev",)
    assert stale.stale_verification_fact_ids == ("llm_rev",)

    # Explicit re-extraction replacement updates the page's LLM facts safely with the new hash.
    reextracted = _fact(
        "col_norefresh",
        "d1",
        1,
        "llm_rev_v2",
        raw_value="INR 250 crore",
        normalized_value="2500000000",
        evidence_text=updated_text,
        extraction_method="llm",
    )
    store.replace_page_llm_facts("col_norefresh", "d1", 1, [reextracted], reader=reader)
    merged_after_replace = list(store.iter_merged_facts(reader))
    assert merged_after_replace == [reextracted]
    assert merged_after_replace[0].verification_status == "unverified"
    assert not store.find_stale_facts(reader).has_stale_artifacts


def test_unknown_vs_zero_token_usage_persistence_and_budget_reservations(store_env):
    _, _, _, store = store_env

    # 1) Actual zero token usage vs omitted/unknown usage
    store.record_api_usage(
        "col_zero",
        "qa",
        TokenUsage(prompt_tokens=0, completion_tokens=0, total_tokens=0, estimated_cost_usd=0.0, model="gpt-4o-mini"),
    )
    totals_zero = store.get_api_usage_totals("col_zero")
    assert totals_zero.request_count == 1
    assert totals_zero.total_tokens == 0
    assert totals_zero.unknown_usage_count == 0
    entries_zero = list(store.iter_api_usage("col_zero"))
    assert entries_zero[0].usage_known is True
    assert entries_zero[0].prompt_tokens == 0

    store.record_api_usage("col_unk", "qa", None, model="gpt-4o-mini", usage_known=False, cost_known=False)
    totals_unk = store.get_api_usage_totals("col_unk")
    assert totals_unk.request_count == 1
    assert totals_unk.total_tokens == 0
    assert totals_unk.unknown_usage_count == 1
    assert totals_unk.unknown_cost_count == 1
    entries_unk = list(store.iter_api_usage("col_unk"))
    assert entries_unk[0].usage_known is False
    assert entries_unk[0].prompt_tokens is None
    assert entries_unk[0].completion_tokens is None
    assert entries_unk[0].estimated_cost_usd is None

    # Unknown usage blocks subsequent admission under token budget
    with pytest.raises(BudgetExceededError, match="unknown token usage"):
        store.reserve_budget("col_unk", "qa", "gpt-4o-mini", requested_max_output_tokens=100, max_tokens=1000)

    # 2) Reservation admission, collection isolation, release, reconciliation, and expiry recovery
    t0 = datetime(2026, 12, 17, 1, 0, 0, tzinfo=timezone.utc)
    r1 = store.reserve_budget(
        "col_res",
        "qa",
        "gpt-4o-mini",
        requested_max_output_tokens=600,
        max_tokens=1000,
        ttl_seconds=30.0,
        now=t0,
    )
    assert len(store.get_active_reservations("col_res")) == 1

    # Second concurrent reservation exceeding remaining 400 tokens fails atomically
    with pytest.raises(BudgetExceededError, match="insufficient remaining token budget"):
        store.reserve_budget(
            "col_res",
            "qa",
            "gpt-4o-mini",
            requested_max_output_tokens=500,
            max_tokens=1000,
            ttl_seconds=30.0,
            now=t0,
        )
    assert len(store.get_active_reservations("col_res")) == 1

    # Collection B is completely isolated from Collection A reservations
    r_other = store.reserve_budget(
        "col_other",
        "qa",
        "gpt-4o-mini",
        requested_max_output_tokens=900,
        max_tokens=1000,
        ttl_seconds=30.0,
        now=t0,
    )
    assert store.release_reservation(r_other.reservation_id, "col_other") is True
    assert store.get_active_reservations("col_other") == ()

    # Reconciling r1 with actual 250 tokens frees remaining 750 tokens
    store.reconcile_reservation(
        r1.reservation_id,
        "col_res",
        "qa",
        "gpt-4o-mini",
        prompt_tokens=200,
        completion_tokens=50,
        estimated_cost_usd=None,
        usage_known=True,
        cost_known=False,
    )
    assert store.get_active_reservations("col_res") == ()
    assert store.get_api_usage_totals("col_res").total_tokens == 250

    # Simulate crashed process leaving an abandoned reservation; expires after TTL
    r_crashed = store.reserve_budget(
        "col_res",
        "qa",
        "gpt-4o-mini",
        requested_max_output_tokens=700,
        max_tokens=1000,
        ttl_seconds=10.0,
        now=t0,
    )
    assert len(store.get_active_reservations("col_res")) == 1
    with pytest.raises(BudgetExceededError):
        store.reserve_budget(
            "col_res",
            "qa",
            "gpt-4o-mini",
            requested_max_output_tokens=100,
            max_tokens=1000,
            ttl_seconds=10.0,
            now=t0 + timedelta(seconds=5),
        )
    # After TTL passes, next reserve_budget expires abandoned reservation and admits new request
    r_recovered = store.reserve_budget(
        "col_res",
        "qa",
        "gpt-4o-mini",
        requested_max_output_tokens=500,
        max_tokens=1000,
        ttl_seconds=10.0,
        now=t0 + timedelta(seconds=11),
    )
    active_ids = {r.reservation_id for r in store.get_active_reservations("col_res")}
    assert active_ids == {r_recovered.reservation_id}
    assert r_crashed.reservation_id not in active_ids

    # Reconciling unknown/released reservation fails cleanly without inserting usage
    with pytest.raises(ValueError, match="Unknown or released"):
        store.reconcile_reservation(
            "nonexistent_res",
            "col_res",
            "qa",
            "gpt-4o-mini",
            prompt_tokens=10,
            completion_tokens=10,
            estimated_cost_usd=0.0,
            usage_known=True,
            cost_known=True,
        )
    assert store.get_api_usage_totals("col_res").request_count == 1


def test_legacy_api_usage_log_migration_and_rollback(tmp_path):
    core_cfg = Config(
        database_path=tmp_path / "db" / "ledis.sqlite3",
        processed_dir=tmp_path / "processed",
    )
    ai_cfg = IntelligenceConfig.from_core(core_cfg)
    db_path = core_cfg.processed_dir / "intelligence.sqlite3"
    db_path.parent.mkdir(parents=True, exist_ok=True)

    # Simulate pre-B1.4 api_usage_log table without usage_known / cost_known columns.
    with closing(_connect(db_path)) as conn:
        conn.execute("PRAGMA journal_mode = WAL")
        conn.executescript(
            """
            CREATE TABLE api_usage_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                collection_id TEXT NOT NULL,
                operation TEXT NOT NULL,
                model TEXT NOT NULL,
                prompt_tokens INTEGER NOT NULL,
                completion_tokens INTEGER NOT NULL,
                estimated_cost_usd REAL NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            ) STRICT;
            INSERT INTO api_usage_log (collection_id, operation, model, prompt_tokens, completion_tokens, estimated_cost_usd)
            VALUES ('col_legacy', 'qa', 'gpt-4o-mini', 100, 25, 0.002);
            """
        )

    store = IntelligenceStore(ai_cfg)
    totals = store.get_api_usage_totals("col_legacy")
    assert totals.request_count == 1
    assert totals.total_tokens == 125
    assert totals.unknown_usage_count == 0

    # New unknown-usage row can now be inserted cleanly after migration.
    store.record_api_usage("col_legacy", "qa", None, model="gpt-4o-mini", usage_known=False, cost_known=False)
    assert store.get_api_usage_totals("col_legacy").unknown_usage_count == 1


def test_pending_reservations_budget_ttl_recovery_and_isolation(store_env):
    _, _, _, store = store_env
    t0 = datetime(2026, 12, 17, 2, 0, 0, tzinfo=timezone.utc)

    # Reserve 300 tokens / $0.0006 on col_pend, then mark reconciliation_pending with actual 400 tokens / $0.0008
    res = store.reserve_budget(
        "col_pend",
        "qa",
        "gpt-4o-mini",
        requested_max_output_tokens=300,
        output_cost_per_1m_tokens=2.0,
        max_tokens=500,
        max_cost_usd=0.0010,
        ttl_seconds=10.0,
        now=t0,
    )
    payload = PendingReconciliationPayload(
        model="gpt-4o-mini",
        operation="qa",
        prompt_tokens=250,
        completion_tokens=150,
        total_tokens=400,
        usage_known=True,
        estimated_cost_usd=0.0008,
        cost_known=True,
        recorded_at=t0.isoformat(),
    )
    pending_res = store.mark_reservation_pending(res.reservation_id, "col_pend", payload)
    assert pending_res.status == "reconciliation_pending"
    assert store.get_active_reservations("col_pend") == ()
    assert len(store.get_pending_reservations("col_pend")) == 1
    assert store.get_pending_reservations("col_other") == ()

    # TTL expiry far in the future does NOT expire pending reservation
    expired_count = store.expire_stale_reservations("col_pend", now=t0 + timedelta(days=30))
    assert expired_count == 0
    assert len(store.get_pending_reservations("col_pend")) == 1

    # Pending reservation continues counting against token budget (400 used, only 100 left)
    with pytest.raises(BudgetExceededError, match="insufficient remaining token budget"):
        store.reserve_budget(
            "col_pend",
            "qa",
            "gpt-4o-mini",
            requested_max_output_tokens=150,
            output_cost_per_1m_tokens=2.0,
            max_tokens=500,
            max_cost_usd=0.0010,
            now=t0 + timedelta(days=30),
        )

    # Pending reservation continues counting against cost budget ($0.0008 used, only $0.0002 left)
    with pytest.raises(BudgetExceededError, match="insufficient remaining cost budget"):
        store.reserve_budget(
            "col_pend",
            "qa",
            "gpt-4o-mini",
            requested_max_output_tokens=150,
            output_cost_per_1m_tokens=2.0,
            max_tokens=10_000,
            max_cost_usd=0.0010,
            now=t0 + timedelta(days=30),
        )

    # Unrelated collection is isolated
    r_other = store.reserve_budget(
        "col_other",
        "qa",
        "gpt-4o-mini",
        requested_max_output_tokens=450,
        max_tokens=500,
        now=t0,
    )
    store.release_reservation(r_other.reservation_id, "col_other")

    # Recovery reconciles pending reservation idempotently without duplicate rows
    assert store.retry_pending_reconciliation("col_pend") == 1
    assert store.retry_pending_reconciliation("col_pend") == 0
    assert store.get_pending_reservations("col_pend") == ()

    entries = list(store.iter_api_usage("col_pend"))
    assert len(entries) == 1
    assert entries[0].prompt_tokens == 250
    assert entries[0].completion_tokens == 150
    assert entries[0].estimated_cost_usd == pytest.approx(0.0008)

    totals = store.get_api_usage_totals("col_pend")
    assert totals.request_count == 1
    assert totals.total_tokens == 400


def test_legacy_reservation_table_migration_and_idempotency(tmp_path):
    core_cfg = Config(
        database_path=tmp_path / "db" / "ledis.sqlite3",
        processed_dir=tmp_path / "processed",
    )
    ai_cfg = IntelligenceConfig.from_core(core_cfg)
    db_path = core_cfg.processed_dir / "intelligence.sqlite3"
    db_path.parent.mkdir(parents=True, exist_ok=True)

    # Simulate B1.4 pre-B1.4.1 schema (no pending_payload_json, no reconciliation_pending in CHECK, no reservation_id on api_usage_log)
    with closing(_connect(db_path)) as conn:
        conn.execute("PRAGMA journal_mode = WAL")
        conn.executescript(
            """
            CREATE TABLE api_usage_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                collection_id TEXT NOT NULL,
                operation TEXT NOT NULL,
                model TEXT NOT NULL,
                prompt_tokens INTEGER,
                completion_tokens INTEGER,
                estimated_cost_usd REAL,
                usage_known INTEGER NOT NULL DEFAULT 1,
                cost_known INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            ) STRICT;
            CREATE TABLE api_usage_reservations (
                reservation_id TEXT PRIMARY KEY,
                collection_id TEXT NOT NULL,
                operation TEXT NOT NULL,
                model TEXT NOT NULL,
                reserved_tokens INTEGER NOT NULL,
                reserved_cost_usd REAL NOT NULL,
                status TEXT NOT NULL CHECK (status IN ('active', 'reconciled', 'released', 'expired')),
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                expires_at TEXT NOT NULL,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            ) STRICT;
            INSERT INTO api_usage_reservations (
                reservation_id, collection_id, operation, model, reserved_tokens, reserved_cost_usd, status, expires_at
            ) VALUES
                ('res_active_old', 'col_mig', 'qa', 'gpt-4o-mini', 200, 0.0, 'active', '2099-01-01T00:00:00+00:00'),
                ('res_done_old', 'col_mig', 'qa', 'gpt-4o-mini', 100, 0.0, 'reconciled', '2099-01-01T00:00:00+00:00');
            """
        )

    store = IntelligenceStore(ai_cfg)
    # Existing rows preserved
    assert [r.reservation_id for r in store.get_active_reservations("col_mig")] == ["res_active_old"]

    # New reconciliation_pending state works after migration
    store.mark_reservation_pending(
        "res_active_old",
        "col_mig",
        PendingReconciliationPayload(
            model="gpt-4o-mini",
            operation="qa",
            prompt_tokens=80,
            completion_tokens=20,
            total_tokens=100,
            usage_known=True,
            estimated_cost_usd=None,
            cost_known=False,
            recorded_at="2026-12-17T00:00:00+00:00",
        ),
    )
    assert len(store.get_pending_reservations("col_mig")) == 1

    # Re-initializing IntelligenceStore is idempotent and preserves pending records
    store_again = IntelligenceStore(ai_cfg)
    assert len(store_again.get_pending_reservations("col_mig")) == 1
    assert store_again.retry_pending_reconciliation("col_mig") == 1
    assert store_again.get_api_usage_totals("col_mig").total_tokens == 100
