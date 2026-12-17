"""Pydantic v2 contracts for LEDIS Developer B intelligence, retrieval, and Q&A outputs."""

from __future__ import annotations

from typing import Annotated, Literal, Self

from pydantic import ConfigDict, Field, model_validator

from core.models import Contract, Count, FactRecord, NonBlank, PageNumber, PageSource
from engines.coverage import CoverageSummary, ProcessingCoverage


class TokenUsage(Contract):
    """Token and estimated USD cost accounting for an API operation."""

    model_config = ConfigDict(extra="forbid", frozen=True, validate_default=True)

    prompt_tokens: Count
    completion_tokens: Count
    total_tokens: Count
    estimated_cost_usd: float = Field(default=0.0, ge=0, allow_inf_nan=False)
    model: NonBlank


class CollectionSummary(Contract):
    """Lightweight collection metadata for dashboard selection."""

    collection_id: NonBlank
    created_at: NonBlank
    documents_total: Count | None = None
    pages_processed: Count | None = None
    pages_failed: Count | None = None


class DocumentDisplayInfo(Contract):
    """Display metadata resolved from DocumentRecord and ingestion manifest."""

    collection_id: NonBlank
    document_id: NonBlank
    display_name: NonBlank
    page_count: Count | None = None
    size_bytes: Count | None = None


class IndexableUnit(PageSource):
    """A page-local chunk or serialized table entry eligible for indexing."""

    source_id: NonBlank
    source_type: Literal["chunk", "table"]
    text: NonBlank
    chunk_index: Count | None = None
    extraction_method: NonBlank | None = None
    is_partial_page: bool = False


class VectorSearchHit(PageSource):
    """Ranked vector search hit retaining permanent chunk identity and page coordinates."""

    chunk_id: NonBlank
    chunk_index: Count
    source_id: NonBlank
    source_type: Literal["chunk", "table"] = "chunk"
    score: float = Field(allow_inf_nan=False)
    rank: PageNumber
    snippet: NonBlank
    extraction_method: NonBlank | None = None
    is_partial_page: bool = False
    page_status: Literal["processed", "failed", "missing"] = "processed"


class BM25SearchHit(PageSource):
    """Ranked SQLite FTS5 BM25 keyword search hit retaining permanent chunk identity."""

    chunk_id: NonBlank
    chunk_index: Count
    source_id: NonBlank
    source_type: Literal["chunk", "table"] = "chunk"
    bm25_score: float = Field(allow_inf_nan=False)
    score: float = Field(ge=0.0, allow_inf_nan=False)
    rank: PageNumber
    snippet: NonBlank
    extraction_method: NonBlank | None = None
    is_partial_page: bool = False
    page_status: Literal["processed", "failed", "missing"] = "processed"


class RetrievalFilter(Contract):
    """Metadata constraints applied during vector, keyword, and hybrid retrieval."""

    document_ids: Annotated[tuple[NonBlank, ...], Field(min_length=1)] | None = None
    min_page: PageNumber | None = None
    max_page: PageNumber | None = None
    source_types: Annotated[tuple[Literal["chunk", "table"], ...], Field(min_length=1)] | None = None
    extraction_methods: Annotated[tuple[NonBlank, ...], Field(min_length=1)] | None = None

    @model_validator(mode="after")
    def validate_page_bounds(self) -> Self:
        if self.min_page is not None and self.max_page is not None and self.min_page > self.max_page:
            raise ValueError("min_page must not exceed max_page")
        return self


class RetrievedEvidence(PageSource):
    """Evidence unit returned by retrieval and hydrated from PageRecord."""

    source_id: NonBlank
    source_type: Literal["chunk", "table"]
    chunk_index: Count | None = None
    snippet: NonBlank
    page_text: str = ""
    rrf_score: float = Field(ge=0.0, allow_inf_nan=False)
    vector_rank: PageNumber | None = None
    bm25_rank: PageNumber | None = None
    extraction_method: NonBlank | None = None
    is_partial_page: bool = False
    page_status: Literal["processed", "failed", "missing"]
    source_page_verified: bool = False

    @model_validator(mode="after")
    def validate_source_verification(self) -> Self:
        if self.page_status != "processed" and self.source_page_verified:
            raise ValueError(
                f"Cannot mark evidence source_page_verified=True when page_status={self.page_status!r}"
            )
        return self


class RetrievalResult(Contract):
    """Collection-scoped hybrid retrieval output."""

    collection_id: NonBlank
    query: NonBlank
    hits: tuple[RetrievedEvidence, ...] = ()
    index_stale: bool = False
    corpus_fingerprint: NonBlank
    mode: Literal["hybrid", "vector", "bm25"] = "hybrid"
    degraded: bool = False
    engine_errors: tuple[NonBlank, ...] = ()
    warnings: tuple[NonBlank, ...] = ()

    @model_validator(mode="after")
    def validate_collection_isolation(self) -> Self:
        for hit in self.hits:
            if hit.collection_id != self.collection_id:
                raise ValueError(
                    f"Hit {hit.source_id} belongs to {hit.collection_id!r}, expected {self.collection_id!r}"
                )
        return self


class VerificationOutcome(PageSource):
    """Verification decision for a FactRecord stored in IntelligenceStore."""

    fact_id: NonBlank
    status: Literal["unverified", "verified", "rejected"]
    method: Literal["deterministic_check", "llm_check"]
    rationale: NonBlank
    page_hash: NonBlank


class CitationRef(PageSource):
    """Explicit 1-based page citation paired with verbatim or normalized evidence."""

    quote: NonBlank
    fact_id: NonBlank | None = None
    verified_on_page: bool = False


class SummaryClaim(Contract):
    """A single summarized claim backed by one or more page-level citations and fact IDs."""

    text: NonBlank
    citations: Annotated[tuple[CitationRef, ...], Field(min_length=1)]
    fact_ids: tuple[NonBlank, ...] = ()
    verification_status: Literal["verified", "unverified"] = "unverified"

    @model_validator(mode="after")
    def validate_claim_verification(self) -> Self:
        if self.verification_status == "verified" and any(
            not cit.verified_on_page for cit in self.citations
        ):
            raise ValueError(
                "A SummaryClaim marked verified requires all citations to have verified_on_page=True"
            )
        return self


class DocumentSummary(Contract):
    """Hierarchical summary for a single source document."""

    collection_id: NonBlank
    document_id: NonBlank
    display_name: NonBlank
    claims: tuple[SummaryClaim, ...] = ()
    fact_ledger: tuple[FactRecord, ...] = ()
    coverage_note: str = ""

    @model_validator(mode="after")
    def validate_citation_scope(self) -> Self:
        for claim in self.claims:
            for cit in claim.citations:
                if cit.collection_id != self.collection_id or cit.document_id != self.document_id:
                    raise ValueError(
                        f"Citation {(cit.collection_id, cit.document_id)} does not match document "
                        f"{(self.collection_id, self.document_id)}"
                    )
        for fact in self.fact_ledger:
            if fact.collection_id != self.collection_id or fact.document_id != self.document_id:
                raise ValueError(
                    f"Ledger fact {fact.fact_id} belongs to {(fact.collection_id, fact.document_id)!r}, "
                    f"expected {(self.collection_id, self.document_id)!r}"
                )
            if fact.verification_status == "rejected":
                raise ValueError(f"Rejected fact {fact.fact_id} cannot be included in fact_ledger")
        return self


class CollectionSummaryReport(Contract):
    """Collection-level executive summary paired with ProcessingCoverage and DocumentSummary items."""

    collection_id: NonBlank
    corpus_fingerprint: NonBlank
    coverage_summary: CoverageSummary
    executive_claims: tuple[SummaryClaim, ...] = ()
    documents: tuple[DocumentSummary, ...] = ()
    fact_ledger: tuple[FactRecord, ...] = ()
    warnings: tuple[NonBlank, ...] = ()
    usage: TokenUsage | None = None

    @property
    def coverage(self) -> ProcessingCoverage:
        """Expose underlying ProcessingCoverage without duplicating it in serialized form."""
        return self.coverage_summary.coverage

    @model_validator(mode="after")
    def validate_collection_scope(self) -> Self:
        for claim in self.executive_claims:
            for cit in claim.citations:
                if cit.collection_id != self.collection_id:
                    raise ValueError(
                        f"Executive citation belongs to {cit.collection_id!r}, expected {self.collection_id!r}"
                    )
        for doc in self.documents:
            if doc.collection_id != self.collection_id:
                raise ValueError(
                    f"Document summary {doc.document_id} belongs to {doc.collection_id!r}, "
                    f"expected {self.collection_id!r}"
                )
        for fact in self.fact_ledger:
            if fact.collection_id != self.collection_id:
                raise ValueError(
                    f"Ledger fact {fact.fact_id} belongs to {fact.collection_id!r}, "
                    f"expected {self.collection_id!r}"
                )
            if fact.verification_status == "rejected":
                raise ValueError(f"Rejected fact {fact.fact_id} cannot be included in fact_ledger")
        return self


class ContradictionSide(Contract):
    """One side of a detected contradiction anchored to a document and 1-based page."""

    document_id: NonBlank
    page_number: PageNumber
    fact_id: NonBlank | None = None
    claim: NonBlank
    evidence_text: NonBlank
    raw_value: NonBlank | None = None
    normalized_value: NonBlank | None = None
    unit: NonBlank | None = None
    period: NonBlank | None = None
    condition: NonBlank | None = None
    verification_status: Literal["verified", "unverified"] = "unverified"


class ContradictionItem(Contract):
    """A conflict between two evidence-backed statements within a collection."""

    contradiction_id: NonBlank
    collection_id: NonBlank
    kind: Literal["numerical", "qualitative", "temporal", "condition"]
    severity: Literal["high", "medium", "low"]
    status: Literal["verified_conflict", "unverified_conflict", "uncertain"] = "unverified_conflict"
    topic: NonBlank
    explanation: NonBlank
    side_a: ContradictionSide
    side_b: ContradictionSide

    @model_validator(mode="after")
    def validate_distinct_sides(self) -> Self:
        if self.side_a == self.side_b:
            raise ValueError("Contradiction sides must be distinct")
        if self.status == "verified_conflict" and (
            self.side_a.verification_status != "verified"
            or self.side_b.verification_status != "verified"
        ):
            raise ValueError(
                "Cannot mark ContradictionItem status='verified_conflict' when either side is unverified"
            )
        return self


class ContradictionReport(Contract):
    """Collection-wide contradiction analysis output."""

    collection_id: NonBlank
    corpus_fingerprint: NonBlank
    fact_state_digest: NonBlank | None = None
    items: tuple[ContradictionItem, ...] = ()
    warnings: tuple[NonBlank, ...] = ()
    usage: TokenUsage | None = None

    @model_validator(mode="after")
    def validate_collection_scope(self) -> Self:
        for item in self.items:
            if item.collection_id != self.collection_id:
                raise ValueError(
                    f"Contradiction {item.contradiction_id} belongs to {item.collection_id!r}, "
                    f"expected {self.collection_id!r}"
                )
        return self


class QAResponse(Contract):
    """Evidence-grounded question answering output with citation verification."""

    collection_id: NonBlank
    question: NonBlank
    status: Literal["answered", "insufficient_evidence"]
    answer: NonBlank
    citations: tuple[CitationRef, ...] = ()
    retrieved_evidence: tuple[RetrievedEvidence, ...] = ()
    coverage_warnings: tuple[NonBlank, ...] = ()
    usage: TokenUsage | None = None

    @model_validator(mode="after")
    def validate_grounding_and_scope(self) -> Self:
        if self.status == "answered" and not self.citations:
            raise ValueError("An answered QAResponse must include at least one citation")
        for cit in self.citations:
            if cit.collection_id != self.collection_id:
                raise ValueError(
                    f"Citation belongs to {cit.collection_id!r}, expected {self.collection_id!r}"
                )
        for ev in self.retrieved_evidence:
            if ev.collection_id != self.collection_id:
                raise ValueError(
                    f"Retrieved evidence {ev.source_id} belongs to {ev.collection_id!r}, "
                    f"expected {self.collection_id!r}"
                )
        return self


class NumericalObservation(Contract):
    """Single numerical fact observation with full source provenance."""

    fact_id: NonBlank
    document_id: NonBlank
    page_number: int = Field(ge=1)
    raw_value: NonBlank
    normalized_value: NonBlank
    unit: str | None = None
    evidence_text: NonBlank
    verification_status: Literal["unverified", "verified", "rejected"]


class NumericalMetricSummary(Contract):
    """Aggregated statistics for a comparable (metric, entity, period, unit, basis, condition) group."""

    collection_id: NonBlank
    metric: NonBlank
    entity: str | None = None
    period: str | None = None
    unit: NonBlank
    basis_signature: str = ""
    condition: str = ""
    observation_count: int = Field(ge=1)
    min_value: NonBlank
    max_value: NonBlank
    mean_value: NonBlank
    median_value: NonBlank
    sum_value: str | None = None
    sum_omitted_reason: str | None = None
    latest_value: str | None = None
    verification_status: Literal["verified", "unverified", "mixed"]
    observations: tuple[NumericalObservation, ...] = Field(min_length=1)


class NumericalTrend(Contract):
    """Period-over-period numerical comparison for a comparable series."""

    collection_id: NonBlank
    metric: NonBlank
    entity: str | None = None
    unit: NonBlank
    basis_signature: str = ""
    condition: str = ""
    from_period: NonBlank
    to_period: NonBlank
    from_value: NonBlank
    to_value: NonBlank
    absolute_change: NonBlank
    percentage_change: str | None = None
    percentage_change_note: str | None = None
    direction: Literal["increase", "decrease", "stable"]
    verification_status: Literal["verified", "unverified", "mixed"]
    supporting_observations: tuple[NumericalObservation, ...] = Field(min_length=2)


class NumericalOutlier(Contract):
    """Conservative statistical outlier observation (never proof of error)."""

    collection_id: NonBlank
    metric: NonBlank
    entity: str | None = None
    period: str | None = None
    unit: NonBlank
    method: NonBlank
    observation: NumericalObservation
    group_median: NonBlank
    group_observation_count: int = Field(ge=4)
    note: NonBlank


class NumericalCoverageStats(Contract):
    """Collection-level numerical coverage and exclusion counts."""

    facts_considered: int = Field(ge=0)
    rejected_excluded: int = Field(ge=0)
    unverified_count: int = Field(ge=0)
    non_comparable_excluded: int = Field(ge=0)
    comparable_groups: int = Field(ge=0)
    insufficient_data_groups: int = Field(ge=0)
    trend_groups: int = Field(ge=0)
    outliers_detected: int = Field(ge=0)


class NumericalAnalyticsReport(Contract):
    """Evidence-grounded numerical analytics report for a collection."""

    collection_id: NonBlank
    corpus_fingerprint: NonBlank
    fact_state_digest: NonBlank
    include_unverified: bool = True
    metric_summaries: tuple[NumericalMetricSummary, ...] = ()
    trends: tuple[NumericalTrend, ...] = ()
    outliers: tuple[NumericalOutlier, ...] = ()
    coverage: NumericalCoverageStats
    warnings: tuple[str, ...] = ()
