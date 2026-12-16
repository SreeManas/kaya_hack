"""Focused unit tests for Developer B intelligence Pydantic schemas."""

import math

import pytest
from pydantic import ValidationError

from core.models import ProcessingCoverage
from engines.coverage import CoverageSummary
from intelligence.schemas import (
    CitationRef,
    CollectionSummary,
    CollectionSummaryReport,
    ContradictionItem,
    ContradictionReport,
    ContradictionSide,
    DocumentDisplayInfo,
    DocumentSummary,
    IndexableUnit,
    QAResponse,
    RetrievalFilter,
    RetrievalResult,
    RetrievedEvidence,
    SummaryClaim,
    TokenUsage,
    VerificationOutcome,
)


def _coverage_summary() -> CoverageSummary:
    cov = ProcessingCoverage(
        documents_total=1,
        documents_without_page_count=0,
        pages_total=2,
        pages_processed=2,
        pages_failed=0,
    )
    return CoverageSummary(
        coverage=cov,
        full_pages=2,
        partial_pages=0,
        document_errors=0,
        full_success_rate=1.0,
        processed_rate=1.0,
        attempted_rate=1.0,
    )


def _citation(col: str = "col_1", doc: str = "doc_1", page: int = 1) -> CitationRef:
    return CitationRef(
        collection_id=col,
        document_id=doc,
        page_number=page,
        quote="Revenue was INR 1,250 crore.",
        verified_on_page=True,
    )


def _evidence(col: str = "col_1", doc: str = "doc_1", page: int = 1) -> RetrievedEvidence:
    return RetrievedEvidence(
        collection_id=col,
        document_id=doc,
        page_number=page,
        source_id="chunk_1",
        source_type="chunk",
        snippet="Revenue was INR 1,250 crore.",
        page_text="FY2024-25\nRevenue was INR 1,250 crore.",
        rrf_score=0.032,
        vector_rank=1,
        bm25_rank=2,
        is_partial_page=False,
        page_status="processed",
    )


def test_all_intelligence_schemas_construct_and_round_trip():
    usage = TokenUsage(
        prompt_tokens=120,
        completion_tokens=45,
        total_tokens=165,
        estimated_cost_usd=0.0012,
        model="gpt-4o-mini",
    )
    col_sum = CollectionSummary(
        collection_id="col_1",
        created_at="2026-12-16 12:00:00",
        documents_total=1,
        pages_processed=2,
        pages_failed=0,
    )
    doc_info = DocumentDisplayInfo(
        collection_id="col_1",
        document_id="doc_1",
        display_name="annual_report.pdf",
        page_count=2,
        size_bytes=2048,
    )
    unit = IndexableUnit(
        collection_id="col_1",
        document_id="doc_1",
        page_number=1,
        source_id="chunk_1",
        source_type="chunk",
        text="Revenue was INR 1,250 crore.",
        extraction_method="native",
        is_partial_page=False,
    )
    flt = RetrievalFilter(
        document_ids=("doc_1",),
        min_page=1,
        max_page=5,
        source_types=("chunk", "table"),
        extraction_methods=("native",),
    )
    ev = _evidence()
    ret = RetrievalResult(
        collection_id="col_1",
        query="What was FY2024-25 revenue?",
        hits=(ev,),
        index_stale=False,
        corpus_fingerprint="sha256:abc",
    )
    ver = VerificationOutcome(
        collection_id="col_1",
        document_id="doc_1",
        page_number=1,
        fact_id="fact_1",
        status="verified",
        method="deterministic_check",
        rationale="Exact substring and Decimal match on page 1.",
        page_hash="hash_p1",
    )
    cit = _citation()
    claim = SummaryClaim(text="Total revenue reached INR 1,250 crore.", citations=(cit,))
    doc_sum = DocumentSummary(
        collection_id="col_1",
        document_id="doc_1",
        display_name="annual_report.pdf",
        claims=(claim,),
        coverage_note="2 of 2 pages processed.",
    )
    col_report = CollectionSummaryReport(
        collection_id="col_1",
        corpus_fingerprint="sha256:abc",
        coverage_summary=_coverage_summary(),
        executive_claims=(claim,),
        documents=(doc_sum,),
        usage=usage,
    )
    assert col_report.coverage.pages_processed == 2

    side_a = ContradictionSide(
        document_id="doc_1",
        page_number=1,
        fact_id="fact_1",
        claim="Margin cap is 5%",
        evidence_text="Leverage Limit: must not exceed 5%",
        raw_value="must not exceed 5%",
        normalized_value="5",
        unit="%",
        period="FY2024-25",
        condition="must not exceed",
    )
    side_b = ContradictionSide(
        document_id="doc_2",
        page_number=3,
        fact_id="fact_9",
        claim="Margin reported at 8%",
        evidence_text="Reported leverage ratio: 8%",
        raw_value="8%",
        normalized_value="8",
        unit="%",
        period="FY2024-25",
    )
    con_item = ContradictionItem(
        contradiction_id="con_1",
        collection_id="col_1",
        kind="condition",
        severity="high",
        topic="Leverage Limit",
        explanation="Reported 8% exceeds stated cap of 5% in the same period.",
        side_a=side_a,
        side_b=side_b,
    )
    con_report = ContradictionReport(
        collection_id="col_1",
        corpus_fingerprint="sha256:abc",
        items=(con_item,),
        usage=usage,
    )
    qa = QAResponse(
        collection_id="col_1",
        question="What was the revenue?",
        status="answered",
        answer="Revenue was INR 1,250 crore [doc_1, p.1].",
        citations=(cit,),
        retrieved_evidence=(ev,),
        coverage_warnings=(),
        usage=usage,
    )

    for model in (
        usage,
        col_sum,
        doc_info,
        unit,
        flt,
        ev,
        ret,
        ver,
        cit,
        claim,
        doc_sum,
        col_report,
        side_a,
        con_item,
        con_report,
        qa,
    ):
        rebuilt = type(model).model_validate_json(model.model_dump_json())
        assert rebuilt == model


@pytest.mark.parametrize("bad_page", [0, -1, 1.5, "1", True])
def test_invalid_page_numbers_rejected(bad_page):
    with pytest.raises(ValidationError):
        CitationRef(
            collection_id="col_1",
            document_id="doc_1",
            page_number=bad_page,
            quote="Revenue 100",
        )
    with pytest.raises(ValidationError):
        IndexableUnit(
            collection_id="col_1",
            document_id="doc_1",
            page_number=bad_page,
            source_id="c1",
            source_type="chunk",
            text="Revenue 100",
        )
    with pytest.raises(ValidationError):
        ContradictionSide(
            document_id="doc_1",
            page_number=bad_page,
            claim="Claim",
            evidence_text="Evidence",
        )


def test_invalid_status_and_enum_values_rejected():
    with pytest.raises(ValidationError):
        VerificationOutcome(
            collection_id="col_1",
            document_id="doc_1",
            page_number=1,
            fact_id="f1",
            status="approved",  # type: ignore[arg-type]
            method="deterministic_check",
            rationale="Invalid status",
            page_hash="h1",
        )
    with pytest.raises(ValidationError):
        RetrievedEvidence(
            collection_id="col_1",
            document_id="doc_1",
            page_number=1,
            source_id="s1",
            source_type="pdf",  # type: ignore[arg-type]
            snippet="Text",
            rrf_score=0.5,
            page_status="processed",
        )
    with pytest.raises(ValidationError):
        RetrievedEvidence(
            collection_id="col_1",
            document_id="doc_1",
            page_number=1,
            source_id="s1",
            source_type="chunk",
            snippet="Text",
            rrf_score=0.5,
            page_status="partial",  # type: ignore[arg-type]
        )
    with pytest.raises(ValidationError):
        QAResponse(
            collection_id="col_1",
            question="Q?",
            status="hallucinated",  # type: ignore[arg-type]
            answer="A",
        )


def test_missing_or_blank_identifiers_rejected():
    with pytest.raises(ValidationError):
        CollectionSummary(collection_id="   ", created_at="2026-01-01")
    with pytest.raises(ValidationError):
        DocumentDisplayInfo(collection_id="col_1", document_id="", display_name="a.pdf")
    with pytest.raises(ValidationError):
        VerificationOutcome(
            collection_id="col_1",
            document_id="doc_1",
            page_number=1,
            fact_id=" ",
            status="unverified",
            method="deterministic_check",
            rationale="Missing fact id",
            page_hash="h1",
        )
    with pytest.raises(ValidationError):
        CitationRef(collection_id="col_1", document_id="doc_1", page_number=1, quote="   ")


def test_unexpected_fields_and_mutation_rejected():
    with pytest.raises(ValidationError):
        TokenUsage(
            prompt_tokens=1,
            completion_tokens=1,
            total_tokens=2,
            model="gpt-4o-mini",
            extra_field="boom",  # type: ignore[call-arg]
        )
    with pytest.raises(ValidationError):
        TokenUsage(
            prompt_tokens=1,
            completion_tokens=1,
            total_tokens=2,
            model="gpt-4o-mini",
            estimated_cost_usd=math.nan,
        )

    cit = _citation()
    with pytest.raises(ValidationError):
        cit.page_number = 2  # type: ignore[misc]


def test_cross_collection_and_grounding_invariants_enforced():
    # RetrievalFilter min_page > max_page
    with pytest.raises(ValidationError):
        RetrievalFilter(min_page=5, max_page=2)

    # RetrievalResult rejects hit from another collection
    with pytest.raises(ValidationError):
        RetrievalResult(
            collection_id="col_1",
            query="revenue",
            hits=(_evidence(col="col_2"),),
            corpus_fingerprint="fp",
        )

    # DocumentSummary rejects citation from another document
    with pytest.raises(ValidationError):
        DocumentSummary(
            collection_id="col_1",
            document_id="doc_1",
            display_name="a.pdf",
            claims=(SummaryClaim(text="Claim", citations=(_citation(doc="doc_2"),)),),
        )

    # SummaryClaim requires at least one citation
    with pytest.raises(ValidationError):
        SummaryClaim(text="Unsupported claim", citations=())

    # CollectionSummaryReport rejects mismatched document summary collection_id
    with pytest.raises(ValidationError):
        CollectionSummaryReport(
            collection_id="col_1",
            corpus_fingerprint="fp",
            coverage_summary=_coverage_summary(),
            documents=(
                DocumentSummary(
                    collection_id="col_2",
                    document_id="doc_1",
                    display_name="a.pdf",
                ),
            ),
        )

    # ContradictionItem rejects identical sides
    side = ContradictionSide(
        document_id="doc_1",
        page_number=1,
        claim="Same",
        evidence_text="Same",
    )
    with pytest.raises(ValidationError):
        ContradictionItem(
            contradiction_id="c1",
            collection_id="col_1",
            kind="numerical",
            severity="low",
            topic="Topic",
            explanation="Duplicate side",
            side_a=side,
            side_b=side,
        )

    # ContradictionReport rejects item from another collection
    side_other = ContradictionSide(
        document_id="doc_1",
        page_number=2,
        claim="Other",
        evidence_text="Other",
    )
    with pytest.raises(ValidationError):
        ContradictionReport(
            collection_id="col_1",
            corpus_fingerprint="fp",
            items=(
                ContradictionItem(
                    contradiction_id="c1",
                    collection_id="col_2",
                    kind="numerical",
                    severity="low",
                    topic="Topic",
                    explanation="Mismatch",
                    side_a=side,
                    side_b=side_other,
                ),
            ),
        )

    # QAResponse: answered requires >= 1 citation; insufficient_evidence allows 0 citations
    with pytest.raises(ValidationError):
        QAResponse(
            collection_id="col_1",
            question="What is the revenue?",
            status="answered",
            answer="INR 100 crore",
            citations=(),
        )
    refusal = QAResponse(
        collection_id="col_1",
        question="What is the revenue?",
        status="insufficient_evidence",
        answer="No supporting evidence was found in processed pages; 2 pages failed OCR.",
        coverage_warnings=("2 pages failed extraction",),
    )
    assert refusal.citations == ()
