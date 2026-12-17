"""Offline tests for Sprint B4.2 evidence-grounded contradiction detection."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from core.config import Config
from core.models import DocumentRecord, FactRecord, PageRecord
from intelligence import (
    ContradictionDetectionError,
    ContradictionReport,
    IntelligenceConfig,
    IntelligenceStore,
    VerificationOutcome,
    detect_contradictions,
)
from intelligence.contradictions import (
    _ContextualConflictBatchResponse,
    _ContextualPairJudgment,
)
from intelligence.llm_client import (
    ChatGenerationResult,
    OpenAIAuthenticationError,
    OpenAIProviderError,
)
from intelligence.store import compute_page_hash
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


def _seed_doc_page(
    repo: SqliteRepository,
    collection_id: str,
    doc_id: str,
    page_num: int,
    text: str,
    facts: tuple[FactRecord, ...],
) -> None:
    repo.register_collection(
        collection_id,
        documents=[
            DocumentRecord(
                collection_id=collection_id,
                document_id=doc_id,
                source_path=f"/docs/{doc_id}.pdf",
                page_count=max(page_num, 1),
            )
        ],
    )
    repo.replace_page_bundle(
        PageBundle(
            page=PageRecord(
                collection_id=collection_id,
                document_id=doc_id,
                page_number=page_num,
                status="processed",
                text=text,
                extraction_method="pymupdf",
            ),
            facts=facts,
        )
    )


class _StubConflictLLM:
    def __init__(self, handler: Callable[[str], Any], *, model: str = "gpt-4.1-mini") -> None:
        self._handler = handler
        self._model = model
        self.prompts: list[str] = []

    async def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        model: str | None = None,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
        response_schema: type[BaseModel] | None = None,
        json_object: bool = False,
        collection_id: str | None = None,
        operation: str = "chat_completion",
        metadata: Mapping[str, str] | None = None,
    ) -> ChatGenerationResult[Any]:
        del system_prompt, temperature, max_output_tokens, json_object, collection_id, operation, metadata
        self.prompts.append(user_prompt)
        parsed = self._handler(user_prompt)
        return ChatGenerationResult(
            text="{}",
            parsed=parsed,
            model=model or self._model,
            prompt_tokens=60,
            completion_tokens=20,
            total_tokens=80,
            estimated_cost_usd=0.0,
            usage_known=True,
            cost_known=True,
        )


def test_b42_empty_collection(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    repo = SqliteRepository(config.core)
    store = IntelligenceStore(config)
    repo.ensure_collection("col-empty")
    reader = SqliteCollectionReader("col-empty", config=config.core)

    report = asyncio.run(detect_contradictions(reader, store, config))
    assert report.collection_id == "col-empty"
    assert report.items == ()
    assert store.get_contradictions("col-empty") == report


def test_b42_numerical_conflict_and_false_positive_safeguards(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    repo = SqliteRepository(config.core)
    store = IntelligenceStore(config)

    col = "col-num"
    # Pair 1: True numerical conflict (Acme Corp FY2024 EBITDA: $40M vs $55M)
    f_a = FactRecord(
        collection_id=col,
        document_id="doc-1",
        page_number=1,
        fact_id="f-ebitda-a",
        evidence_text="Acme Corp FY2024 EBITDA was $40 million.",
        raw_value="$40 million",
        normalized_value="40000000",
        unit="USD",
        metric="EBITDA",
        entity="Acme Corp",
        period="FY2024",
        extraction_method="deterministic",
    )
    f_b = FactRecord(
        collection_id=col,
        document_id="doc-2",
        page_number=2,
        fact_id="f-ebitda-b",
        evidence_text="Acme Corp FY2024 EBITDA reached $55 million.",
        raw_value="$55 million",
        normalized_value="55000000",
        unit="USD",
        metric="EBITDA",
        entity="Acme Corp",
        period="FY2024",
        extraction_method="deterministic",
    )

    # Non-conflict A: Same value represented in different units ($1.2 million vs $1,200,000; 1.5% vs 150 bps)
    f_eq_u1 = FactRecord(
        collection_id=col,
        document_id="doc-1",
        page_number=1,
        fact_id="f-capex-m",
        evidence_text="Acme Corp FY2024 CapEx was $1.2 million.",
        raw_value="$1.2 million",
        normalized_value="1200000",
        unit="USD",
        metric="CapEx",
        entity="Acme Corp",
        period="FY2024",
        extraction_method="deterministic",
    )
    f_eq_u2 = FactRecord(
        collection_id=col,
        document_id="doc-2",
        page_number=2,
        fact_id="f-capex-d",
        evidence_text="Acme Corp FY2024 capital expenditure totaled $1,200,000.",
        raw_value="$1,200,000",
        normalized_value="1200000",
        unit="USD",
        metric="capital expenditure",
        entity="Acme Corp",
        period="FY2024",
        extraction_method="deterministic",
    )
    f_rate_pct = FactRecord(
        collection_id=col,
        document_id="doc-1",
        page_number=1,
        fact_id="f-rate-pct",
        evidence_text="Acme Corp FY2024 interest rate is 1.5%.",
        raw_value="1.5%",
        normalized_value="1.5",
        unit="%",
        metric="interest rate",
        entity="Acme Corp",
        period="FY2024",
        extraction_method="deterministic",
    )
    f_rate_bps = FactRecord(
        collection_id=col,
        document_id="doc-2",
        page_number=2,
        fact_id="f-rate-bps",
        evidence_text="Acme Corp FY2024 interest rate is 150 bps.",
        raw_value="150 bps",
        normalized_value="150",
        unit="bps",
        metric="interest rate",
        entity="Acme Corp",
        period="FY2024",
        extraction_method="deterministic",
    )

    # Non-conflict B: Different reporting periods (FY2024 vs FY2025)
    f_rev_24 = FactRecord(
        collection_id=col,
        document_id="doc-1",
        page_number=1,
        fact_id="f-rev-24",
        evidence_text="Acme Corp FY2024 revenue was $100 million.",
        raw_value="$100 million",
        normalized_value="100000000",
        unit="USD",
        metric="revenue",
        entity="Acme Corp",
        period="FY2024",
        extraction_method="deterministic",
    )
    f_rev_25 = FactRecord(
        collection_id=col,
        document_id="doc-2",
        page_number=2,
        fact_id="f-rev-25",
        evidence_text="Acme Corp FY2025 revenue was $140 million.",
        raw_value="$140 million",
        normalized_value="140000000",
        unit="USD",
        metric="revenue",
        entity="Acme Corp",
        period="FY2025",
        extraction_method="deterministic",
    )

    # Non-conflict C: Different entities (Acme Corp vs Beta Ltd)
    f_beta = FactRecord(
        collection_id=col,
        document_id="doc-2",
        page_number=2,
        fact_id="f-beta-ebitda",
        evidence_text="Beta Ltd FY2024 EBITDA was $210 million.",
        raw_value="$210 million",
        normalized_value="210000000",
        unit="USD",
        metric="EBITDA",
        entity="Beta Ltd",
        period="FY2024",
        extraction_method="deterministic",
    )

    # Non-conflict D: Gross vs Net and Historical vs Projected and differing conditions
    f_gross = FactRecord(
        collection_id=col,
        document_id="doc-1",
        page_number=1,
        fact_id="f-gross-rev",
        evidence_text="Acme Corp FY2024 Gross margin was 60%.",
        raw_value="60%",
        normalized_value="60",
        unit="%",
        metric="margin",
        entity="Acme Corp",
        period="FY2024",
        extraction_method="deterministic",
    )
    f_net = FactRecord(
        collection_id=col,
        document_id="doc-2",
        page_number=2,
        fact_id="f-net-rev",
        evidence_text="Acme Corp FY2024 Net margin was 18%.",
        raw_value="18%",
        normalized_value="18",
        unit="%",
        metric="margin",
        entity="Acme Corp",
        period="FY2024",
        extraction_method="deterministic",
    )
    f_cond_1 = FactRecord(
        collection_id=col,
        document_id="doc-1",
        page_number=1,
        fact_id="f-fee-cond1",
        evidence_text="Termination fee is $5 million if closed before June.",
        raw_value="$5 million",
        normalized_value="5000000",
        unit="USD",
        metric="termination fee",
        condition="if closed before June",
        extraction_method="deterministic",
    )
    f_cond_2 = FactRecord(
        collection_id=col,
        document_id="doc-2",
        page_number=2,
        fact_id="f-fee-cond2",
        evidence_text="Termination fee is $9 million if closed after June.",
        raw_value="$9 million",
        normalized_value="9000000",
        unit="USD",
        metric="termination fee",
        condition="if closed after June",
        extraction_method="deterministic",
    )

    t1 = "Doc1 text"
    t2 = "Doc2 text"
    _seed_doc_page(repo, col, "doc-1", 1, t1, (f_a, f_eq_u1, f_rate_pct, f_rev_24, f_gross, f_cond_1))
    _seed_doc_page(repo, col, "doc-2", 2, t2, (f_b, f_eq_u2, f_rate_bps, f_rev_25, f_beta, f_net, f_cond_2))

    # Verify both EBITDA facts so conflict is confirmed verified_conflict!
    store.save_verifications(
        col,
        [
            VerificationOutcome(
                collection_id=col,
                document_id="doc-1",
                page_number=1,
                fact_id="f-ebitda-a",
                status="verified",
                method="deterministic_check",
                rationale="Verified",
                page_hash=compute_page_hash(t1),
            ),
            VerificationOutcome(
                collection_id=col,
                document_id="doc-2",
                page_number=2,
                fact_id="f-ebitda-b",
                status="verified",
                method="deterministic_check",
                rationale="Verified",
                page_hash=compute_page_hash(t2),
            ),
        ],
    )

    reader = SqliteCollectionReader(col, config=config.core)
    report = asyncio.run(detect_contradictions(reader, store, config))

    # Only the true EBITDA conflict should trigger; zero false positives!
    assert len(report.items) == 1
    item = report.items[0]
    assert item.kind == "numerical"
    assert item.status == "verified_conflict"
    assert item.severity == "high"
    assert {item.side_a.fact_id, item.side_b.fact_id} == {"f-ebitda-a", "f-ebitda-b"}
    assert {item.side_a.document_id, item.side_b.document_id} == {"doc-1", "doc-2"}
    assert item.side_a.verification_status == "verified"
    assert item.side_b.verification_status == "verified"


def test_b42_temporal_deadlines_obligations_rejected_unverified_and_duplicates(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    repo = SqliteRepository(config.core)
    store = IntelligenceStore(config)
    col = "col-qual"

    t1 = "Delivery deadline is 2025-03-31. Borrower must deliver quarterly audited statements."
    t2 = "Delivery deadline is 2025-06-30. Borrower shall not deliver quarterly audited statements."

    f_date_1 = FactRecord(
        collection_id=col,
        document_id="doc-1",
        page_number=1,
        fact_id="f-dl-1",
        evidence_text="Delivery deadline is 2025-03-31.",
        raw_value="2025-03-31",
        normalized_value="2025-03-31",
        unit="date",
        metric="delivery deadline",
        extraction_method="llm_date_deadline",
    )
    # Duplicate copy of f_date_1 on same page -> must NOT yield duplicate contradiction!
    f_date_1_dup = FactRecord(
        collection_id=col,
        document_id="doc-1",
        page_number=1,
        fact_id="f-dl-1-dup",
        evidence_text="Delivery deadline is 2025-03-31.",
        raw_value="2025-03-31",
        normalized_value="2025-03-31",
        unit="date",
        metric="delivery deadline",
        extraction_method="deterministic",
    )
    f_date_2 = FactRecord(
        collection_id=col,
        document_id="doc-2",
        page_number=4,
        fact_id="f-dl-2",
        evidence_text="Delivery deadline is 2025-06-30.",
        raw_value="2025-06-30",
        normalized_value="2025-06-30",
        unit="date",
        metric="delivery deadline",
        extraction_method="llm_date_deadline",
    )

    f_ob_pos = FactRecord(
        collection_id=col,
        document_id="doc-1",
        page_number=1,
        fact_id="f-ob-pos",
        evidence_text="Borrower must deliver quarterly audited statements.",
        raw_value="must deliver quarterly audited statements",
        metric="quarterly audited statements",
        extraction_method="llm_obligation",
    )
    f_ob_neg = FactRecord(
        collection_id=col,
        document_id="doc-2",
        page_number=4,
        fact_id="f-ob-neg",
        evidence_text="Borrower shall not deliver quarterly audited statements.",
        raw_value="shall not deliver quarterly audited statements",
        metric="quarterly audited statements",
        extraction_method="llm_obligation",
    )
    # Rejected bogus deadline -> MUST be excluded!
    f_rejected = FactRecord(
        collection_id=col,
        document_id="doc-2",
        page_number=4,
        fact_id="f-dl-rejected",
        evidence_text="Fake deadline 2029-01-01.",
        raw_value="2029-01-01",
        normalized_value="2029-01-01",
        unit="date",
        metric="delivery deadline",
        extraction_method="deterministic",
    )

    _seed_doc_page(repo, col, "doc-1", 1, t1, (f_date_1_dup,))
    _seed_doc_page(repo, col, "doc-2", 4, t2, (f_rejected,))
    store.save_llm_facts(
        col,
        [f_date_1, f_date_2, f_ob_pos, f_ob_neg],
        page_hashes={("doc-1", 1): compute_page_hash(t1), ("doc-2", 4): compute_page_hash(t2)},
    )
    store.save_verifications(
        col,
        [
            VerificationOutcome(
                collection_id=col,
                document_id="doc-1",
                page_number=1,
                fact_id="f-dl-1",
                status="verified",
                method="deterministic_check",
                rationale="OK",
                page_hash=compute_page_hash(t1),
            ),
            # Leave f-dl-2 UNVERIFIED so temporal conflict must be flagged unverified_conflict!
            VerificationOutcome(
                collection_id=col,
                document_id="doc-2",
                page_number=4,
                fact_id="f-dl-rejected",
                status="rejected",
                method="deterministic_check",
                rationale="Fabricated",
                page_hash=compute_page_hash(t2),
            ),
        ],
    )

    reader = SqliteCollectionReader(col, config=config.core)
    report = asyncio.run(detect_contradictions(reader, store, config))

    assert len(report.items) == 2
    by_kind = {item.kind: item for item in report.items}
    assert set(by_kind.keys()) == {"temporal", "qualitative"}

    dl_item = by_kind["temporal"]
    assert dl_item.status == "uncertain"
    assert dl_item.severity == "low"
    assert "unverified fact" in dl_item.explanation.lower()
    assert {dl_item.side_a.page_number, dl_item.side_b.page_number} == {1, 4}
    assert "f-dl-rejected" not in {dl_item.side_a.fact_id, dl_item.side_b.fact_id}

    ob_item = by_kind["qualitative"]
    assert {ob_item.side_a.fact_id, ob_item.side_b.fact_id} == {"f-ob-pos", "f-ob-neg"}
    assert any("rejected fact" in w.lower() for w in report.warnings)

    # Persistence round-trip & cache hit on unchanged state.
    assert store.get_contradictions(col) == report

    # Changing verification status of f-dl-2 to verified MUST invalidate cache!
    store.save_verifications(
        col,
        [
            VerificationOutcome(
                collection_id=col,
                document_id="doc-2",
                page_number=4,
                fact_id="f-dl-2",
                status="verified",
                method="deterministic_check",
                rationale="Now verified",
                page_hash=compute_page_hash(t2),
            )
        ],
    )
    refreshed = asyncio.run(detect_contradictions(reader, store, config))
    refreshed_dl = next(i for i in refreshed.items if i.kind == "temporal")
    assert refreshed.fact_state_digest != report.fact_state_digest
    assert refreshed_dl.status == "uncertain"
    assert refreshed_dl.severity == "low"


def test_b42_collection_isolation(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    repo = SqliteRepository(config.core)
    store = IntelligenceStore(config)

    _seed_doc_page(
        repo,
        "col-a",
        "doc-1",
        1,
        "Revenue $100M.",
        (
            FactRecord(
                collection_id="col-a",
                document_id="doc-1",
                page_number=1,
                fact_id="f-a",
                evidence_text="Revenue $100M.",
                raw_value="$100M",
                normalized_value="100000000",
                unit="USD",
                metric="revenue",
                extraction_method="deterministic",
            ),
        ),
    )
    _seed_doc_page(
        repo,
        "col-b",
        "doc-1",
        1,
        "Revenue $250M.",
        (
            FactRecord(
                collection_id="col-b",
                document_id="doc-1",
                page_number=1,
                fact_id="f-b",
                evidence_text="Revenue $250M.",
                raw_value="$250M",
                normalized_value="250000000",
                unit="USD",
                metric="revenue",
                extraction_method="deterministic",
            ),
        ),
    )

    rep_a = asyncio.run(
        detect_contradictions(SqliteCollectionReader("col-a", config=config.core), store, config)
    )
    rep_b = asyncio.run(
        detect_contradictions(SqliteCollectionReader("col-b", config=config.core), store, config)
    )
    assert rep_a.items == ()
    assert rep_b.items == ()


def test_b42_llm_contextual_batching_ambiguous_failures_and_large_collection(
    tmp_path: Path,
) -> None:
    config = _make_config(tmp_path)
    repo = SqliteRepository(config.core)
    store = IntelligenceStore(config)
    col = "col-llm-bulk"

    # Seed 10 documents with matching revenue ($100M) + 2 distinct cross-doc obligation/condition pairs
    # plus multiple pairs sharing entity/topic keywords so bounded LLM batching runs cleanly.
    facts_doc1: list[FactRecord] = []
    facts_doc2: list[FactRecord] = []
    for k in range(1, 13):
        facts_doc1.append(
            FactRecord(
                collection_id=col,
                document_id="doc-1",
                page_number=1,
                fact_id=f"f-agree-1-{k}",
                evidence_text=f"Segment {k} FY2024 revenue was $50M.",
                raw_value="$50M",
                normalized_value="50000000",
                unit="USD",
                metric=f"segment {k} revenue",
                period="FY2024",
                extraction_method="deterministic",
            )
        )
        facts_doc2.append(
            FactRecord(
                collection_id=col,
                document_id="doc-2",
                page_number=1,
                fact_id=f"f-agree-2-{k}",
                evidence_text=f"Segment {k} FY2024 revenue was $50,000,000.",
                raw_value="$50,000,000",
                normalized_value="50000000",
                unit="USD",
                metric=f"segment {k} revenue",
                period="FY2024",
                extraction_method="deterministic",
            )
        )

    # Two contextual obligation pairs needing LLM semantic comparison (not explicit polarity keywords).
    t1 = "Doc1 covenant schedule"
    t2 = "Doc2 covenant schedule"
    ob1 = FactRecord(
        collection_id=col,
        document_id="doc-1",
        page_number=1,
        fact_id="f-ctx-1",
        evidence_text="Escrow funds shall be released exclusively upon unanimous board consent.",
        raw_value="released exclusively upon unanimous board consent",
        metric="escrow fund release covenant",
        extraction_method="llm_obligation",
    )
    ob2 = FactRecord(
        collection_id=col,
        document_id="doc-2",
        page_number=1,
        fact_id="f-ctx-2",
        evidence_text="Escrow funds shall automatically transfer upon simple majority officer signoff.",
        raw_value="automatically transfer upon simple majority officer signoff",
        metric="escrow fund release covenant",
        extraction_method="llm_obligation",
    )
    ob3 = FactRecord(
        collection_id=col,
        document_id="doc-3",
        page_number=1,
        fact_id="f-ctx-3",
        evidence_text="Escrow funds transfer requires regional counsel review prior to consent.",
        raw_value="requires regional counsel review prior to consent",
        metric="escrow fund release covenant",
        extraction_method="llm_obligation",
    )
    _seed_doc_page(repo, col, "doc-1", 1, t1, tuple(facts_doc1))
    _seed_doc_page(repo, col, "doc-2", 1, t2, tuple(facts_doc2))
    _seed_doc_page(repo, col, "doc-3", 1, "Doc3 escrow schedule", ())
    store.save_llm_facts(
        col,
        [ob1, ob2, ob3],
        page_hashes={
            ("doc-1", 1): compute_page_hash(t1),
            ("doc-2", 1): compute_page_hash(t2),
            ("doc-3", 1): compute_page_hash("Doc3 escrow schedule"),
        },
    )

    def _ctx_handler(prompt: str) -> _ContextualConflictBatchResponse:
        if "PAIR 1:" in prompt:
            return _ContextualConflictBatchResponse(
                judgments=(
                    _ContextualPairJudgment(
                        pair_index=0,
                        decision="conflict",
                        kind="condition",
                        explanation="Unanimous board consent conflicts with simple majority officer signoff.",
                    ),
                    _ContextualPairJudgment(
                        pair_index=1,
                        decision="uncertain",
                        kind="condition",
                        explanation="Counsel review vs board consent compatibility is unclear.",
                    ),
                    # Out-of-bounds hallucinated index must be ignored safely!
                    _ContextualPairJudgment(
                        pair_index=999,
                        decision="conflict",
                        kind="condition",
                        explanation="Phantom pair",
                    ),
                )
            )
        return _ContextualConflictBatchResponse(
            judgments=(
                _ContextualPairJudgment(
                    pair_index=0,
                    decision="compatible",
                    kind="condition",
                    explanation="Procedural review fits officer signoff flow.",
                ),
            )
        )

    llm = _StubConflictLLM(_ctx_handler)
    reader = SqliteCollectionReader(col, config=config.core)

    # Default (include_uncertain=False) excludes uncertain item and keeps confirmed LLM conflict.
    rep_strict = asyncio.run(
        detect_contradictions(
            reader,
            store,
            config,
            llm=llm,  # type: ignore[arg-type]
            pairs_per_batch=2,
            include_uncertain=False,
            force_rebuild=True,
        )
    )
    assert len(rep_strict.items) == 1
    assert rep_strict.items[0].kind == "condition"
    assert rep_strict.items[0].status == "unverified_conflict"

    # include_uncertain=True retains uncertain item explicitly marked status="uncertain".
    rep_with_uncertain = asyncio.run(
        detect_contradictions(
            reader,
            store,
            config,
            llm=llm,  # type: ignore[arg-type]
            pairs_per_batch=2,
            include_uncertain=True,
            force_rebuild=True,
        )
    )
    assert any(i.status == "uncertain" for i in rep_with_uncertain.items)

    # LLM failure handling: raises ContradictionDetectionError by default, skips cleanly when configured.
    err_llm = _StubConflictLLM(lambda p: (_ for _ in ()).throw(OpenAIProviderError("503 Unavailable")))
    with pytest.raises(ContradictionDetectionError):
        asyncio.run(
            detect_contradictions(
                reader,
                store,
                config,
                llm=err_llm,  # type: ignore[arg-type]
                force_rebuild=True,
            )
        )

    degraded_rep = asyncio.run(
        detect_contradictions(
            reader,
            store,
            config,
            llm=err_llm,  # type: ignore[arg-type]
            skip_failed_llm_batches=True,
            force_rebuild=True,
        )
    )
    assert any("skipped contextual contradiction batch" in w.lower() for w in degraded_rep.warnings)

    auth_llm = _StubConflictLLM(lambda p: (_ for _ in ()).throw(OpenAIAuthenticationError("Bad key")))
    with pytest.raises(OpenAIAuthenticationError):
        asyncio.run(
            detect_contradictions(
                reader,
                store,
                config,
                llm=auth_llm,  # type: ignore[arg-type]
                skip_failed_llm_batches=True,
                force_rebuild=True,
            )
        )


def test_b421_entity_and_period_comparability_safeguards(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    repo = SqliteRepository(config.core)
    store = IntelligenceStore(config)
    col = "col-b421-comp"

    t1 = "Acme Corp revenue was $100 million in FY 2024. Revenue was $50 million."
    t2 = "Acme Corp revenue was $120 million in fiscal year 2024. Beta Ltd revenue was $120 million in FY2024. Revenue was $75 million."

    facts_p1 = (
        # Same explicit entity + equivalent period formatting -> verified_conflict
        FactRecord(
            collection_id=col, document_id="doc-1", page_number=1, fact_id="f-ent-1",
            evidence_text="Acme Corp revenue was $100 million in FY 2024.",
            raw_value="$100 million", normalized_value="100000000", unit="USD",
            metric="revenue", entity="Acme Corp", period="FY 2024", extraction_method="deterministic",
        ),
        # Both entities & periods missing -> must be uncertain, NEVER verified_conflict
        FactRecord(
            collection_id=col, document_id="doc-1", page_number=1, fact_id="f-miss-1",
            evidence_text="Revenue was $50 million.",
            raw_value="$50 million", normalized_value="50000000", unit="USD",
            metric="margin_x", entity=None, period=None, extraction_method="deterministic",
        ),
    )
    facts_p2 = (
        FactRecord(
            collection_id=col, document_id="doc-2", page_number=1, fact_id="f-ent-2",
            evidence_text="Acme Corp revenue was $120 million in fiscal year 2024.",
            raw_value="$120 million", normalized_value="120000000", unit="USD",
            metric="revenue", entity="Acme Corp", period="fiscal year 2024", extraction_method="deterministic",
        ),
        # Different explicit entity (Beta Ltd vs Acme Corp) -> must NOT conflict
        FactRecord(
            collection_id=col, document_id="doc-2", page_number=1, fact_id="f-beta-2",
            evidence_text="Beta Ltd revenue was $130 million in FY2024.",
            raw_value="$130 million", normalized_value="130000000", unit="USD",
            metric="revenue", entity="Beta Ltd", period="FY2024", extraction_method="deterministic",
        ),
        FactRecord(
            collection_id=col, document_id="doc-2", page_number=1, fact_id="f-miss-2",
            evidence_text="Revenue was $75 million.",
            raw_value="$75 million", normalized_value="75000000", unit="USD",
            metric="margin_x", entity=None, period=None, extraction_method="deterministic",
        ),
    )

    _seed_doc_page(repo, col, "doc-1", 1, t1, facts_p1)
    _seed_doc_page(repo, col, "doc-2", 1, t2, facts_p2)
    h1, h2 = compute_page_hash(t1), compute_page_hash(t2)
    store.save_verifications(
        col,
        [
            VerificationOutcome(collection_id=col, document_id="doc-1", page_number=1, fact_id=f.fact_id, status="verified", method="deterministic_check", rationale="OK", page_hash=h1)
            for f in facts_p1
        ]
        + [
            VerificationOutcome(collection_id=col, document_id="doc-2", page_number=1, fact_id=f.fact_id, status="verified", method="deterministic_check", rationale="OK", page_hash=h2)
            for f in facts_p2
        ],
    )

    reader = SqliteCollectionReader(col, config=config.core)
    report = asyncio.run(detect_contradictions(reader, store, config))

    by_topic = {item.topic: item for item in report.items}
    assert "revenue (Acme Corp)" in by_topic
    assert by_topic["revenue (Acme Corp)"].status == "verified_conflict"
    assert all("Beta Ltd" not in i.side_a.evidence_text and "Beta Ltd" not in i.side_b.evidence_text for i in report.items)
    assert "margin_x (USD)" in by_topic
    assert by_topic["margin_x (USD)"].status == "uncertain"


def test_b421_cache_invalidation_on_fact_content_change(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    repo = SqliteRepository(config.core)
    store = IntelligenceStore(config)
    col = "col-b421-cache"

    t1 = "Acme Corp revenue was $100 million."
    t2 = "Acme Corp revenue was $120 million."
    f1 = FactRecord(
        collection_id=col, document_id="doc-1", page_number=1, fact_id="f-c1",
        evidence_text=t1, raw_value="$100 million", normalized_value="100000000",
        unit="USD", metric="revenue", entity="Acme Corp", period="2024", extraction_method="deterministic",
    )
    f2 = FactRecord(
        collection_id=col, document_id="doc-2", page_number=1, fact_id="f-c2",
        evidence_text=t2, raw_value="$120 million", normalized_value="120000000",
        unit="USD", metric="revenue", entity="Acme Corp", period="2024", extraction_method="deterministic",
    )
    _seed_doc_page(repo, col, "doc-1", 1, t1, (f1,))
    _seed_doc_page(repo, col, "doc-2", 1, t2, (f2,))

    reader = SqliteCollectionReader(col, config=config.core)
    report1 = asyncio.run(detect_contradictions(reader, store, config))
    assert len(report1.items) == 1

    # Change f2's raw_value while keeping the exact same fact_id and verification_status
    f2_updated = FactRecord(
        collection_id=col, document_id="doc-2", page_number=1, fact_id="f-c2",
        evidence_text="Acme Corp revenue was $100 million.", raw_value="$100 million", normalized_value="100000000",
        unit="USD", metric="revenue", entity="Acme Corp", period="2024", extraction_method="deterministic",
    )
    _seed_doc_page(repo, col, "doc-2", 1, t2, (f2_updated,))
    report2 = asyncio.run(detect_contradictions(reader, store, config))
    assert report2.fact_state_digest != report1.fact_state_digest
    assert len(report2.items) == 0


def test_b421_candidate_pair_budget_warning(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    repo = SqliteRepository(config.core)
    store = IntelligenceStore(config)
    col = "col-b421-budget"

    facts = []
    for idx in range(10):
        facts.append(
            FactRecord(
                collection_id=col, document_id="doc-1", page_number=1, fact_id=f"f-b-{idx}",
                evidence_text=f"Acme Corp revenue was ${100 + idx} million in 2024.",
                raw_value=f"${100 + idx} million", normalized_value=str((100 + idx) * 1_000_000),
                unit="USD", metric="revenue", entity="Acme Corp", period="2024", extraction_method="deterministic",
            )
        )
    _seed_doc_page(repo, col, "doc-1", 1, "Budget test page", tuple(facts))
    reader = SqliteCollectionReader(col, config=config.core)
    report = asyncio.run(detect_contradictions(reader, store, config, max_candidate_pairs=3))
    assert any("Candidate-pair budget (3) reached" in w for w in report.warnings)
