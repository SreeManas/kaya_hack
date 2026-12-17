"""Tests for B5.3 Offline Evaluation Harness."""

from __future__ import annotations

import asyncio
from pathlib import Path

from core.config import Config
from intelligence.config import IntelligenceConfig
from intelligence.evaluation import (
    EvaluationCase,
    EvaluationPageSpec,
    build_default_evaluation_dataset,
    evaluate_qa_cases,
    run_default_evaluation,
)
from intelligence.schemas import CitationRef, QAResponse, RetrievedEvidence
from intelligence.store import IntelligenceStore
from repository.sqlite import SqliteCollectionReader, SqliteRepository


def test_b53_default_offline_benchmark_passes_and_is_repeatable(tmp_path: Path) -> None:
    dataset = build_default_evaluation_dataset()
    assert len(dataset) == 10
    categories = {c.category for c in dataset}
    assert len(categories) == 10

    rep1 = asyncio.run(run_default_evaluation(tmp_path / "run1"))
    rep2 = asyncio.run(run_default_evaluation(tmp_path / "run2"))

    assert rep1.mode == "offline_mock"
    assert rep1.metrics.total_cases == 10
    assert rep1.metrics.evaluated_cases == 10
    assert rep1.metrics.passed_cases == 10
    assert rep1.metrics.failed_cases == 0
    assert rep1.metrics.error_cases == 0
    assert rep1.metrics.answer_success_rate == 1.0
    assert rep1.metrics.correct_refusal_rate == 1.0
    assert rep1.metrics.citation_validity_rate == 1.0
    assert rep1.metrics.citation_precision == 1.0
    assert rep1.metrics.evidence_grounding_rate == 1.0
    assert rep1.metrics.unsupported_answer_rate == 0.0
    assert rep1.metrics.retrieval_recall_at_k == 1.0
    assert rep1.metrics.human_judgment_notes

    # Repeatability check
    assert rep1.metrics == rep2.metrics
    assert rep1.failed_case_ids == rep2.failed_case_ids == ()

    # Explicitly confirm eval-06 conflict case passed the strict conflict validator
    eval06 = next(r for r in rep1.case_results if r.case_id == "eval-06-conflicting-values")
    assert eval06.passed
    assert eval06.response is not None
    assert "conflict" in eval06.response.answer.lower()
    assert "$15 million" in eval06.response.answer and "$18 million" in eval06.response.answer


def test_b53_empty_dataset_and_metric_calculations_for_failures(tmp_path: Path) -> None:
    core = Config(
        database_path=tmp_path / "ledis.sqlite3",
        upload_dir=tmp_path / "uploads",
        processed_dir=tmp_path / "processed",
        index_dir=tmp_path / "indexes",
    )
    config = IntelligenceConfig.from_core(core)
    repo = SqliteRepository(config.core)
    store = IntelligenceStore(config)

    # Empty dataset -> clean 0.0 rates + warning
    async def _noop_runner(*_a: object) -> QAResponse:
        raise AssertionError("Not called")

    empty_rep = asyncio.run(
        evaluate_qa_cases(
            (),
            _noop_runner,
            config=config,
            store=store,
            reader_factory=lambda c: SqliteCollectionReader(c.collection_id, config=config.core),
        )
    )
    assert empty_rep.metrics.total_cases == 0
    assert empty_rep.metrics.answer_success_rate == 0.0
    assert empty_rep.metrics.retrieval_recall_at_k is None
    assert empty_rep.warnings

    # Synthetic 3-case run checking incorrect citations, unsupported refusal violation, and partial retrieval recall
    from core.models import DocumentRecord, PageRecord
    from repository.sqlite import PageBundle

    for col, doc, txt in (
        ("c1", "doc-1", "Valid source sentence saying $50 million."),
        ("c2", "doc-2", "Unrelated text with no financial royalty rate."),
    ):
        repo.register_collection(
            col,
            documents=[DocumentRecord(collection_id=col, document_id=doc, source_path=f"/{doc}.pdf", page_count=1)],
        )
        repo.replace_page_bundle(
            PageBundle(
                page=PageRecord(collection_id=col, document_id=doc, page_number=1, status="processed", text=txt)
            )
        )

    cases = (
        EvaluationCase(
            case_id="bad-citation-case",
            category="numerical",
            collection_id="c1",
            question="What is value?",
            expected_status="answered",
            expected_citations=(("doc-1", 1), ("doc-1", 2)),
            required_answer_terms=("$50 million",),
            pages=(EvaluationPageSpec(document_id="doc-1", page_number=1, text="Valid source sentence saying $50 million."),),
        ),
        EvaluationCase(
            case_id="unsupported-refusal-case",
            category="insufficient_evidence",
            collection_id="c2",
            question="What is royalty?",
            expected_status="insufficient_evidence",
            pages=(EvaluationPageSpec(document_id="doc-2", page_number=1, text="Unrelated text with no financial royalty rate."),),
        ),
    )

    async def _buggy_runner(case: EvaluationCase, *_a: object) -> QAResponse:
        if case.case_id == "bad-citation-case":
            return QAResponse(
                collection_id="c1",
                question=case.question,
                status="answered",
                answer="Value is $50 million.",
                citations=(
                    CitationRef(collection_id="c1", document_id="doc-1", page_number=1, quote="FABRICATED QUOTE", verified_on_page=False),
                ),
                retrieved_evidence=(
                    RetrievedEvidence(
                        collection_id="c1", document_id="doc-1", page_number=1,
                        source_id="ch-1", source_type="chunk", snippet="Valid source sentence saying $50 million.",
                        page_text="Valid source sentence saying $50 million.", rrf_score=0.02,
                        page_status="processed", source_page_verified=True,
                    ),
                ),
            )
        return QAResponse(
            collection_id="c2",
            question=case.question,
            status="answered",
            answer="Royalty is 5%.",
            citations=(
                CitationRef(collection_id="c2", document_id="doc-2", page_number=1, quote="Unrelated text", verified_on_page=False),
            ),
        )

    rep = asyncio.run(
        evaluate_qa_cases(
            cases,
            _buggy_runner,
            config=config,
            store=store,
            reader_factory=lambda c: SqliteCollectionReader(c.collection_id, config=config.core),
        )
    )
    assert rep.metrics.passed_cases == 0
    assert rep.metrics.failed_cases == 2
    assert rep.metrics.citation_validity_rate == 0.5  # 1 of 2 emitted citations actually grounded on page
    assert rep.metrics.citation_precision == 1.0  # doc-1 p.1 matched expected_citations
    assert rep.metrics.retrieval_recall_at_k == 0.5  # 1 of 2 expected citations retrieved
    assert rep.metrics.unsupported_answer_rate == 1.0
    assert rep.metrics.correct_refusal_rate == 0.0
    assert set(rep.failed_case_ids) == {"bad-citation-case", "unsupported-refusal-case"}
