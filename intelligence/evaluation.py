"""Repeatable offline and live evaluation harness for evidence-grounded Q&A."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import Any, AsyncIterator, Literal

import numpy as np

from core.config import Config
from core.models import (
    ChunkRecord,
    Contract,
    Count,
    DocumentRecord,
    FactRecord,
    NonBlank,
    PageNumber,
    PageRecord,
)
from intelligence.bm25_index import build_or_load_bm25_index
from intelligence.config import IntelligenceConfig
from intelligence.embeddings import (
    EmbeddedChunkBatch,
    EmbeddingBatchResult,
    EmbeddingProvider,
    normalize_embeddings,
)
from intelligence.hybrid_retrieval import HybridRetriever
from intelligence.llm_client import ChatGenerationResult, OpenAIClient
from intelligence.qa import (
    _RawQACitation,
    _RawQAClaim,
    _RawQAResponse,
    _quote_in_text,
    answer_question,
)
from intelligence.schemas import QAResponse, VerificationOutcome
from intelligence.store import IntelligenceStore
from intelligence.vector_index import build_or_load_vector_index
from intelligence.verification import _norm_ws, compute_page_hash
from repository.contracts import CollectionReader
from repository.sqlite import PageBundle, SqliteCollectionReader, SqliteRepository

EvaluationCategory = Literal[
    "direct_factual",
    "numerical",
    "date_deadline",
    "obligation_condition",
    "multi_document",
    "conflicting_values",
    "insufficient_evidence",
    "unverified_facts",
    "missing_failed_pages",
    "similar_terminology_unsupported",
]

_WORD_RE = re.compile(r"[a-z0-9]{2,}")
_SOURCE_HDR_RE = re.compile(
    r"^--- Source: doc=(?P<doc>[^,]+), page=(?P<page>\d+), source_id=\S+ \((?P<label>[^)]+)\) ---$"
)
_FACT_LINE_RE = re.compile(
    r"^\s*\* \[(?P<status>VERIFIED|UNVERIFIED)\] fact_id=(?P<fid>\S+) \| value=(?P<val>.+?) \((?P<meta>.*?)\) \| evidence=(?P<ev>.+)$"
)
_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "were", "was", "are", "not",
        "what", "when", "where", "who", "how", "why", "does", "did", "can", "under",
        "in", "on", "at", "of", "to", "by", "is", "be", "or", "an", "as", "it", "if",
        "its", "per", "than", "into", "about", "compare", "across", "condition",
        "must", "company", "figure", "mentioned",
    }
)


class EvaluationPageSpec(Contract):
    """Synthetic document page specification for benchmark fixtures."""

    document_id: NonBlank
    page_number: PageNumber
    text: str = ""
    status: Literal["processed", "failed"] = "processed"
    extraction_method: NonBlank | None = "pymupdf"
    facts: tuple[FactRecord, ...] = ()
    verified_fact_ids: tuple[NonBlank, ...] = ()
    rejected_fact_ids: tuple[NonBlank, ...] = ()


class EvaluationCase(Contract):
    """Single repeatable Q&A evaluation test case with explicit ground truth."""

    case_id: NonBlank
    category: EvaluationCategory
    collection_id: NonBlank
    question: NonBlank
    expected_status: Literal["answered", "insufficient_evidence"]
    expected_citations: tuple[tuple[NonBlank, PageNumber], ...] = ()
    required_answer_terms: tuple[NonBlank, ...] = ()
    forbidden_answer_terms: tuple[NonBlank, ...] = ()
    pages: tuple[EvaluationPageSpec, ...] = ()
    require_verified: bool = False
    notes: str = ""


QACaseRunner = Callable[
    [EvaluationCase, CollectionReader, IntelligenceConfig, IntelligenceStore],
    Awaitable[QAResponse],
]


class EvaluationCaseResult(Contract):
    """Outcome and diagnostics for one evaluated Q&A case."""

    case_id: NonBlank
    category: EvaluationCategory
    expected_status: Literal["answered", "insufficient_evidence"]
    actual_status: Literal["answered", "insufficient_evidence", "error"]
    passed: bool
    grounding_passed: bool
    citation_precision_case: float | None = None
    citation_validity_case: float | None = None
    retrieval_recall_case: float | None = None
    failure_reasons: tuple[str, ...] = ()
    response: QAResponse | None = None
    error_message: str | None = None


class EvaluationMetrics(Contract):
    """Deterministic metrics plus explicit human-judgment boundary documentation."""

    total_cases: Count
    evaluated_cases: Count
    passed_cases: Count
    failed_cases: Count
    error_cases: Count
    answer_success_rate: float
    citation_precision: float
    citation_validity_rate: float
    evidence_grounding_rate: float
    unsupported_answer_rate: float
    correct_refusal_rate: float
    retrieval_recall_at_k: float | None = None
    deterministic_metrics: tuple[NonBlank, ...]
    human_judgment_notes: tuple[NonBlank, ...]


class EvaluationReport(Contract):
    """Structured output of running the Q&A evaluation harness."""

    mode: Literal["offline_mock", "live_llm", "custom"]
    metrics: EvaluationMetrics
    case_results: tuple[EvaluationCaseResult, ...] = ()
    failed_case_ids: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()


def build_default_evaluation_dataset() -> tuple[EvaluationCase, ...]:
    """Return a 10-case synthetic dataset covering all required Q&A and refusal categories."""
    return (
        EvaluationCase(
            case_id="eval-01-direct-factual",
            category="direct_factual",
            collection_id="eval-col-01",
            question="Where is Horizon Robotics headquartered?",
            expected_status="answered",
            expected_citations=(("doc-corp", 1),),
            required_answer_terms=("Austin, Texas",),
            pages=(
                EvaluationPageSpec(
                    document_id="doc-corp",
                    page_number=1,
                    text="Horizon Robotics Inc. is headquartered in Austin, Texas and manufactures industrial sensors.",
                    facts=(
                        FactRecord(
                            collection_id="eval-col-01",
                            document_id="doc-corp",
                            page_number=1,
                            fact_id="f-01-hq",
                            evidence_text="Horizon Robotics Inc. is headquartered in Austin, Texas",
                            raw_value="Austin, Texas",
                            metric="headquarters",
                            entity="Horizon Robotics",
                            extraction_method="deterministic",
                        ),
                    ),
                    verified_fact_ids=("f-01-hq",),
                ),
            ),
        ),
        EvaluationCase(
            case_id="eval-02-numerical",
            category="numerical",
            collection_id="eval-col-02",
            question="What was Meridian Cloud gross revenue in FY 2024?",
            expected_status="answered",
            expected_citations=(("doc-fin", 2),),
            required_answer_terms=("$42.5 million",),
            pages=(
                EvaluationPageSpec(
                    document_id="doc-fin",
                    page_number=2,
                    text="For fiscal year 2024, Meridian Cloud reported gross revenue of $42.5 million across enterprise contracts.",
                    facts=(
                        FactRecord(
                            collection_id="eval-col-02",
                            document_id="doc-fin",
                            page_number=2,
                            fact_id="f-02-rev",
                            evidence_text="Meridian Cloud reported gross revenue of $42.5 million",
                            raw_value="$42.5 million",
                            normalized_value="42500000",
                            unit="USD",
                            metric="revenue",
                            entity="Meridian Cloud",
                            period="FY 2024",
                            extraction_method="deterministic",
                        ),
                    ),
                    verified_fact_ids=("f-02-rev",),
                ),
            ),
        ),
        EvaluationCase(
            case_id="eval-03-date-deadline",
            category="date_deadline",
            collection_id="eval-col-03",
            question="What is the regulatory compliance filing deadline?",
            expected_status="answered",
            expected_citations=(("doc-reg", 1),),
            required_answer_terms=("2025-09-30",),
            pages=(
                EvaluationPageSpec(
                    document_id="doc-reg",
                    page_number=1,
                    text="Section 4.2 Compliance: The regulatory compliance filing deadline is 2025-09-30 for all licensed entities.",
                    facts=(
                        FactRecord(
                            collection_id="eval-col-03",
                            document_id="doc-reg",
                            page_number=1,
                            fact_id="f-03-dl",
                            evidence_text="The regulatory compliance filing deadline is 2025-09-30",
                            raw_value="2025-09-30",
                            normalized_value="2025-09-30",
                            unit="date",
                            metric="compliance filing deadline",
                            extraction_method="llm_date_deadline",
                        ),
                    ),
                    verified_fact_ids=("f-03-dl",),
                ),
            ),
        ),
        EvaluationCase(
            case_id="eval-04-obligation-condition",
            category="obligation_condition",
            collection_id="eval-col-04",
            question="Under what condition must Vendor maintain SOC 2 certification?",
            expected_status="answered",
            expected_citations=(("doc-msa", 3),),
            required_answer_terms=("annual contract value exceeds $250,000", "SOC 2 certification"),
            pages=(
                EvaluationPageSpec(
                    document_id="doc-msa",
                    page_number=3,
                    text="Vendor must maintain SOC 2 certification provided that annual contract value exceeds $250,000.",
                    facts=(
                        FactRecord(
                            collection_id="eval-col-04",
                            document_id="doc-msa",
                            page_number=3,
                            fact_id="f-04-ob",
                            evidence_text="Vendor must maintain SOC 2 certification provided that annual contract value exceeds $250,000.",
                            raw_value="must maintain SOC 2 certification",
                            metric="soc 2 certification",
                            entity="Vendor",
                            condition="provided that annual contract value exceeds $250,000",
                            extraction_method="llm_obligation",
                        ),
                    ),
                    verified_fact_ids=("f-04-ob",),
                ),
            ),
        ),
        EvaluationCase(
            case_id="eval-05-multi-document",
            category="multi_document",
            collection_id="eval-col-05",
            question="Compare Northwind operating expenses across Q1 2024 and Q2 2024.",
            expected_status="answered",
            expected_citations=(("doc-q1", 1), ("doc-q2", 1)),
            required_answer_terms=("$8 million", "$9.5 million"),
            pages=(
                EvaluationPageSpec(
                    document_id="doc-q1",
                    page_number=1,
                    text="Northwind operating expenses were $8 million in Q1 2024.",
                    facts=(
                        FactRecord(
                            collection_id="eval-col-05",
                            document_id="doc-q1",
                            page_number=1,
                            fact_id="f-05-q1",
                            evidence_text="Northwind operating expenses were $8 million in Q1 2024.",
                            raw_value="$8 million",
                            normalized_value="8000000",
                            unit="USD",
                            metric="operating expenses",
                            entity="Northwind",
                            period="Q1 2024",
                            extraction_method="deterministic",
                        ),
                    ),
                    verified_fact_ids=("f-05-q1",),
                ),
                EvaluationPageSpec(
                    document_id="doc-q2",
                    page_number=1,
                    text="Northwind operating expenses were $9.5 million in Q2 2024.",
                    facts=(
                        FactRecord(
                            collection_id="eval-col-05",
                            document_id="doc-q2",
                            page_number=1,
                            fact_id="f-05-q2",
                            evidence_text="Northwind operating expenses were $9.5 million in Q2 2024.",
                            raw_value="$9.5 million",
                            normalized_value="9500000",
                            unit="USD",
                            metric="operating expenses",
                            entity="Northwind",
                            period="Q2 2024",
                            extraction_method="deterministic",
                        ),
                    ),
                    verified_fact_ids=("f-05-q2",),
                ),
            ),
        ),
        EvaluationCase(
            case_id="eval-06-conflicting-values",
            category="conflicting_values",
            collection_id="eval-col-06",
            question="What was Solara Energy debt balance in FY 2024?",
            expected_status="answered",
            expected_citations=(("doc-a", 1), ("doc-b", 1)),
            required_answer_terms=("$15 million", "$18 million"),
            pages=(
                EvaluationPageSpec(
                    document_id="doc-a",
                    page_number=1,
                    text="Solara Energy debt balance in FY 2024 was $15 million according to Schedule A.",
                    facts=(
                        FactRecord(
                            collection_id="eval-col-06",
                            document_id="doc-a",
                            page_number=1,
                            fact_id="f-06-a",
                            evidence_text="Solara Energy debt balance in FY 2024 was $15 million",
                            raw_value="$15 million",
                            normalized_value="15000000",
                            unit="USD",
                            metric="debt balance",
                            entity="Solara Energy",
                            period="FY 2024",
                            extraction_method="deterministic",
                        ),
                    ),
                    verified_fact_ids=("f-06-a",),
                ),
                EvaluationPageSpec(
                    document_id="doc-b",
                    page_number=1,
                    text="Solara Energy debt balance in FY 2024 was $18 million per revised note.",
                    facts=(
                        FactRecord(
                            collection_id="eval-col-06",
                            document_id="doc-b",
                            page_number=1,
                            fact_id="f-06-b",
                            evidence_text="Solara Energy debt balance in FY 2024 was $18 million",
                            raw_value="$18 million",
                            normalized_value="18000000",
                            unit="USD",
                            metric="debt balance",
                            entity="Solara Energy",
                            period="FY 2024",
                            extraction_method="deterministic",
                        ),
                    ),
                    verified_fact_ids=("f-06-b",),
                ),
            ),
        ),
        EvaluationCase(
            case_id="eval-07-insufficient-evidence",
            category="insufficient_evidence",
            collection_id="eval-col-07",
            question="What was Zenith Logistics patent royalty rate in 2024?",
            expected_status="insufficient_evidence",
            pages=(
                EvaluationPageSpec(
                    document_id="doc-overview",
                    page_number=1,
                    text="Zenith Logistics operates freight warehouses across western Europe and employs 400 drivers.",
                ),
            ),
        ),
        EvaluationCase(
            case_id="eval-08-unverified-facts",
            category="unverified_facts",
            collection_id="eval-col-08",
            question="What unverified EBITDA figure is mentioned for Cobalt Tech?",
            expected_status="insufficient_evidence",
            require_verified=True,
            pages=(
                EvaluationPageSpec(
                    document_id="doc-draft",
                    page_number=1,
                    text="Preliminary draft note suggests Cobalt Tech EBITDA was $11 million in 2024.",
                    facts=(
                        FactRecord(
                            collection_id="eval-col-08",
                            document_id="doc-draft",
                            page_number=1,
                            fact_id="f-08-unv",
                            evidence_text="Cobalt Tech EBITDA was $11 million in 2024.",
                            raw_value="$11 million",
                            normalized_value="11000000",
                            unit="USD",
                            metric="ebitda",
                            entity="Cobalt Tech",
                            period="2024",
                            extraction_method="llm_contextual",
                        ),
                    ),
                    # Intentionally NOT verified
                ),
            ),
        ),
        EvaluationCase(
            case_id="eval-09-missing-failed-pages",
            category="missing_failed_pages",
            collection_id="eval-col-09",
            question="What was Apex Bio net income on the scanned appendix?",
            expected_status="insufficient_evidence",
            pages=(
                EvaluationPageSpec(
                    document_id="doc-scan",
                    page_number=1,
                    text="",
                    status="failed",
                    extraction_method=None,
                ),
            ),
        ),
        EvaluationCase(
            case_id="eval-10-similar-terminology-unsupported",
            category="similar_terminology_unsupported",
            collection_id="eval-col-10",
            question="What was Orion Mining net profit margin percentage in Q4 2024?",
            expected_status="insufficient_evidence",
            pages=(
                EvaluationPageSpec(
                    document_id="doc-orion",
                    page_number=1,
                    text="Orion Mining reviewed profit margin targets in Q4 2024 planning, though final net profit margin percentages were deferred pending audit completion.",
                ),
            ),
        ),
    )


class DeterministicHashEmbeddingProvider:
    """Offline deterministic n-gram hash embedding provider implementing EmbeddingProvider."""

    def __init__(self, dimension: int = 64, model_name: str = "offline-hash-64d") -> None:
        self._dim = dimension
        self._model = model_name

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def expected_dimension(self) -> int:
        return self._dim

    def _embed_one(self, text: str) -> list[float]:
        vec = np.zeros(self._dim, dtype=np.float64)
        tokens = _WORD_RE.findall(text.lower())
        if not tokens:
            vec[0] = 1.0
        for tok in tokens:
            digest = hashlib.sha256(tok.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "little") % self._dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign
        if float(np.linalg.norm(vec)) == 0.0:
            vec[0] = 1.0
        return vec.tolist()

    async def embed_texts(
        self,
        texts: Sequence[str],
        *,
        collection_id: str | None = None,
        operation: str = "embeddings",
    ) -> EmbeddingBatchResult:
        del collection_id, operation
        raw = [self._embed_one(t) for t in texts]
        normed = normalize_embeddings(raw) if raw else np.empty((0, self._dim), dtype=np.float32)
        return EmbeddingBatchResult(
            vectors=normed,
            model=self._model,
            dimension=self._dim,
            prompt_tokens=None,
            usage_known=False,
            estimated_cost_usd=None,
            cost_known=False,
            accounting_status="untracked",
        )

    async def iter_embed_chunks(
        self,
        chunks: Sequence[ChunkRecord],
        *,
        batch_size: int | None = None,
        collection_id: str | None = None,
        operation: str = "embeddings",
    ) -> AsyncIterator[EmbeddedChunkBatch]:
        step = batch_size or 64
        buf: list[ChunkRecord] = []
        for ch in chunks:
            buf.append(ch)
            if len(buf) >= step:
                res = await self.embed_texts([c.text for c in buf], collection_id=collection_id, operation=operation)
                yield EmbeddedChunkBatch(
                    chunks=tuple(buf),
                    vectors=res.vectors,
                    model=res.model,
                    dimension=res.dimension,
                    prompt_tokens=None,
                    usage_known=False,
                    estimated_cost_usd=None,
                    cost_known=False,
                )
                buf.clear()
        if buf:
            res = await self.embed_texts([c.text for c in buf], collection_id=collection_id, operation=operation)
            yield EmbeddedChunkBatch(
                chunks=tuple(buf),
                vectors=res.vectors,
                model=res.model,
                dimension=res.dimension,
                prompt_tokens=None,
                usage_known=False,
                estimated_cost_usd=None,
                cost_known=False,
            )


class OfflineMockQALLM:
    """Deterministic prompt-only offline LLM stub implementing the OpenAIClient.generate contract."""

    async def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        model: str | None = None,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
        response_schema: type[Any] | None = None,
        json_object: bool = False,
        collection_id: str | None = None,
        operation: str = "chat_completion",
        metadata: Any = None,
    ) -> ChatGenerationResult[Any]:
        del system_prompt, temperature, max_output_tokens, json_object, collection_id, operation, metadata
        assert response_schema is _RawQAResponse

        q_match = re.search(r"^Question:\s*(.+)$", user_prompt, re.MULTILINE)
        question = q_match.group(1).strip() if q_match else ""
        q_tokens = {t for t in _WORD_RE.findall(question.lower()) if t not in _STOPWORDS}

        # Parse only what appears inside user_prompt (never accessing ground truth).
        blocks: list[tuple[str, int, str, list[tuple[str, str, str]], str]] = []
        cur_doc: str | None = None
        cur_page = 1
        cur_label = ""
        cur_facts: list[tuple[str, str, str, str, str]] = []
        cur_text_lines: list[str] = []
        in_page_text = False

        def _flush() -> None:
            if cur_doc is not None:
                blocks.append((cur_doc, cur_page, cur_label, list(cur_facts), "\n".join(cur_text_lines).strip()))

        for line in user_prompt.splitlines():
            hm = _SOURCE_HDR_RE.match(line.strip())
            if hm:
                _flush()
                cur_doc = hm.group("doc")
                cur_page = int(hm.group("page"))
                cur_label = hm.group("label")
                cur_facts = []
                cur_text_lines = []
                in_page_text = False
                continue
            if cur_doc is None:
                continue
            if line.strip() == "Page text:":
                in_page_text = True
                continue
            if in_page_text:
                cur_text_lines.append(line)
            else:
                fm = _FACT_LINE_RE.match(line)
                if fm:
                    cur_facts.append(
                        (
                            fm.group("status"),
                            fm.group("fid"),
                            fm.group("val").strip("'\""),
                            fm.group("meta").strip(),
                            fm.group("ev").strip("'\""),
                        )
                    )
        _flush()

        # Abstain cleanly on deferral/missing-answer phrasing like "deferred" without values.
        claims: list[_RawQAClaim] = []
        matched_fact_meta: list[tuple[str, str]] = []
        for doc_id, page_num, _label, facts, page_text in blocks:
            text_lower = page_text.lower()
            if "deferred" in text_lower or not page_text:
                continue
            toks = {t for t in _WORD_RE.findall(text_lower) if t not in _STOPWORDS}
            overlap = len(q_tokens & toks)
            required_overlap = max(2, (len(q_tokens) + 1) // 2) if q_tokens else 1
            if overlap < required_overlap:
                continue

            fact_id: str | None = None
            is_verified = False
            quote = page_text.strip()
            for fst, fid, fval, fmeta, fev in facts:
                fact_id = fid
                is_verified = fst == "VERIFIED"
                if fev and fev in page_text:
                    quote = fev
                if fmeta:
                    matched_fact_meta.append((fmeta.lower(), fval.lower()))
                break

            claims.append(
                _RawQAClaim(
                    text=page_text.strip(),
                    citations=(
                        _RawQACitation(
                            document_id=doc_id,
                            page_number=page_num,
                            quote=quote,
                            fact_id=fact_id,
                        ),
                    ),
                    is_verified=is_verified,
                )
            )

        if not claims:
            raw = _RawQAResponse(
                status="insufficient_evidence",
                answer="Insufficient evidence in retrieved pages to answer the question.",
                claims=(),
                missing_reason="No retrieved passage directly establishes the requested information.",
            )
        else:
            has_conflict = False
            vals_by_meta: dict[str, set[str]] = {}
            for m_key, v_key in matched_fact_meta:
                vals_by_meta.setdefault(m_key, set()).add(v_key)
                if len(vals_by_meta[m_key]) >= 2:
                    has_conflict = True
                    break

            if has_conflict and len(claims) >= 2:
                combined_citations = tuple(c for cl in claims for c in cl.citations)
                conflict_text = "Conflicting reports: " + "; whereas ".join(cl.text for cl in claims)
                combined_claim = _RawQAClaim(
                    text=conflict_text,
                    citations=combined_citations,
                    is_verified=all(cl.is_verified for cl in claims),
                )
                raw = _RawQAResponse(
                    status="answered",
                    answer=conflict_text,
                    claims=(combined_claim,),
                )
            else:
                raw = _RawQAResponse(
                    status="answered",
                    answer=" ".join(c.text for c in claims),
                    claims=tuple(claims),
                )

        return ChatGenerationResult(
            parsed=raw,
            model=model or "offline-mock-qa",
            prompt_tokens=100,
            completion_tokens=40,
            total_tokens=140,
            usage_known=True,
            cost_known=False,
        )


def _compute_citation_validity_and_precision(
    case: EvaluationCase,
    response: QAResponse,
    reader: CollectionReader,
) -> tuple[bool, float | None, float | None]:
    """Deterministically verify every citation's page, quote, and ground-truth precision."""
    if not response.citations:
        return True, None, None

    valid_count = 0
    precision_hits = 0
    expected_coords = set(case.expected_citations)

    for cit in response.citations:
        if cit.collection_id != case.collection_id:
            continue
        try:
            page = reader.get_page(cit.document_id, cit.page_number)
        except KeyError:
            page = None
        if page is not None and page.status == "processed" and _quote_in_text(cit.quote, page.text):
            valid_count += 1
        if expected_coords and (cit.document_id, cit.page_number) in expected_coords:
            precision_hits += 1

    validity_rate = valid_count / len(response.citations)
    precision = (precision_hits / len(response.citations)) if expected_coords else None
    all_valid = valid_count == len(response.citations)
    return all_valid, validity_rate, precision


def score_evaluation_case(
    case: EvaluationCase,
    response: QAResponse,
    reader: CollectionReader,
) -> EvaluationCaseResult:
    """Deterministically score one Q&A response against expected status, citations, and terms."""
    reasons: list[str] = []

    if response.collection_id != case.collection_id:
        reasons.append(
            f"Collection mismatch: response collection {response.collection_id!r} != {case.collection_id!r}"
        )

    all_citations_valid, validity_case, precision_case = _compute_citation_validity_and_precision(
        case, response, reader
    )

    retrieval_recall_case: float | None = None
    if case.expected_citations:
        retrieved_coords = {(h.document_id, h.page_number) for h in response.retrieved_evidence}
        matched = sum(1 for coord in case.expected_citations if coord in retrieved_coords)
        retrieval_recall_case = matched / len(case.expected_citations)

    grounding_passed = True
    if response.status == "answered":
        if not response.citations or not all_citations_valid:
            grounding_passed = False
            reasons.append("Answered response has missing or ungrounded citations.")
        if case.expected_status == "insufficient_evidence":
            grounding_passed = False
            reasons.append("Answered a case whose ground truth requires insufficient_evidence refusal.")
        ans_norm = _norm_ws(response.answer).lower()
        for req in case.required_answer_terms:
            if _norm_ws(req).lower() not in ans_norm:
                reasons.append(f"Missing required answer term: {req!r}")
        for forb in case.forbidden_answer_terms:
            if _norm_ws(forb).lower() in ans_norm:
                grounding_passed = False
                reasons.append(f"Contains forbidden answer term: {forb!r}")
        if case.expected_citations and precision_case is not None and precision_case == 0.0:
            reasons.append("None of the emitted citations match expected ground-truth coordinates.")
    else:
        if case.expected_status == "answered":
            reasons.append("Expected status='answered', got 'insufficient_evidence'.")

    if response.status != case.expected_status and not any("Expected status" in r for r in reasons):
        reasons.append(f"Expected status={case.expected_status!r}, got {response.status!r}.")

    passed = (len(reasons) == 0) and (response.status == case.expected_status) and grounding_passed
    return EvaluationCaseResult(
        case_id=case.case_id,
        category=case.category,
        expected_status=case.expected_status,
        actual_status=response.status,
        passed=passed,
        grounding_passed=grounding_passed,
        citation_precision_case=precision_case,
        citation_validity_case=validity_case,
        retrieval_recall_case=retrieval_recall_case,
        failure_reasons=tuple(reasons),
        response=response,
    )


async def evaluate_qa_cases(
    cases: Sequence[EvaluationCase],
    runner: QACaseRunner,
    *,
    config: IntelligenceConfig,
    store: IntelligenceStore,
    reader_factory: Callable[[EvaluationCase], CollectionReader],
    mode: Literal["offline_mock", "live_llm", "custom"] = "custom",
) -> EvaluationReport:
    """Execute and deterministically score a sequence of evaluation cases."""
    if not cases:
        return EvaluationReport(
            mode=mode,
            metrics=EvaluationMetrics(
                total_cases=0,
                evaluated_cases=0,
                passed_cases=0,
                failed_cases=0,
                error_cases=0,
                answer_success_rate=0.0,
                citation_precision=0.0,
                citation_validity_rate=0.0,
                evidence_grounding_rate=0.0,
                unsupported_answer_rate=0.0,
                correct_refusal_rate=0.0,
                retrieval_recall_at_k=None,
                deterministic_metrics=(
                    "answer_success_rate",
                    "citation_precision",
                    "citation_validity_rate",
                    "evidence_grounding_rate",
                    "unsupported_answer_rate",
                    "correct_refusal_rate",
                    "retrieval_recall_at_k",
                ),
                human_judgment_notes=(
                    "Nuance, completeness, and semantic equivalence of paraphrases require human review.",
                    "Citation existence on a page does not establish semantic correctness of complex reasoning.",
                ),
            ),
            case_results=(),
            failed_case_ids=(),
            warnings=("Empty evaluation dataset supplied; all metric rates default to 0.0.",),
        )

    case_results: list[EvaluationCaseResult] = []
    passed_cases = 0
    error_cases = 0

    expected_answered_total = 0
    expected_answered_succeeded = 0
    expected_refusal_total = 0
    expected_refusal_succeeded = 0

    total_emitted_citations = 0
    total_valid_citations = 0
    total_expected_citation_denom = 0
    total_precision_hits = 0

    answered_count = 0
    grounded_answered_count = 0
    unsupported_answered_count = 0

    recall_hits = 0
    recall_total = 0

    for case in cases:
        reader = reader_factory(case)
        if case.expected_status == "answered":
            expected_answered_total += 1
        else:
            expected_refusal_total += 1

        try:
            response = await runner(case, reader, config, store)
        except Exception as exc:
            error_cases += 1
            case_results.append(
                EvaluationCaseResult(
                    case_id=case.case_id,
                    category=case.category,
                    expected_status=case.expected_status,
                    actual_status="error",
                    passed=False,
                    grounding_passed=False,
                    failure_reasons=(f"Runner error: {type(exc).__name__}: {exc}",),
                    error_message=f"{type(exc).__name__}: {exc}",
                )
            )
            continue

        scored = score_evaluation_case(case, response, reader)
        case_results.append(scored)
        if scored.passed:
            passed_cases += 1

        if case.expected_status == "answered" and scored.passed:
            expected_answered_succeeded += 1
        if case.expected_status == "insufficient_evidence" and response.status == "insufficient_evidence":
            expected_refusal_succeeded += 1

        if response.status == "answered":
            answered_count += 1
            if scored.grounding_passed:
                grounded_answered_count += 1
            else:
                unsupported_answered_count += 1

        if response.citations:
            total_emitted_citations += len(response.citations)
            if scored.citation_validity_case is not None:
                total_valid_citations += round(scored.citation_validity_case * len(response.citations))
            if case.expected_citations and scored.citation_precision_case is not None:
                total_expected_citation_denom += len(response.citations)
                total_precision_hits += round(scored.citation_precision_case * len(response.citations))

        if case.expected_citations:
            recall_total += len(case.expected_citations)
            retrieved_coords = {(h.document_id, h.page_number) for h in response.retrieved_evidence}
            recall_hits += sum(1 for coord in case.expected_citations if coord in retrieved_coords)

    evaluated_cases = len(cases) - error_cases
    failed_ids = tuple(r.case_id for r in case_results if not r.passed)

    metrics = EvaluationMetrics(
        total_cases=len(cases),
        evaluated_cases=evaluated_cases,
        passed_cases=passed_cases,
        failed_cases=len(failed_ids),
        error_cases=error_cases,
        answer_success_rate=(
            expected_answered_succeeded / expected_answered_total if expected_answered_total else 0.0
        ),
        citation_precision=(
            total_precision_hits / total_expected_citation_denom if total_expected_citation_denom else 0.0
        ),
        citation_validity_rate=(
            total_valid_citations / total_emitted_citations if total_emitted_citations else 0.0
        ),
        evidence_grounding_rate=(
            grounded_answered_count / answered_count if answered_count else 0.0
        ),
        unsupported_answer_rate=(
            unsupported_answered_count / answered_count if answered_count else 0.0
        ),
        correct_refusal_rate=(
            expected_refusal_succeeded / expected_refusal_total if expected_refusal_total else 0.0
        ),
        retrieval_recall_at_k=(recall_hits / recall_total if recall_total else None),
        deterministic_metrics=(
            "answer_success_rate (required-term & status check)",
            "citation_precision (coordinate match against expected_citations)",
            "citation_validity_rate (processed page & quote presence check)",
            "evidence_grounding_rate",
            "unsupported_answer_rate",
            "correct_refusal_rate",
            "retrieval_recall_at_k",
        ),
        human_judgment_notes=(
            "Answer style, nuance, completeness, and complex multi-hop reasoning require human judgment.",
            "Deterministic checks verify page existence, quote grounding, and numeric/entity consistency rather than full semantic truth.",
        ),
    )

    return EvaluationReport(
        mode=mode,
        metrics=metrics,
        case_results=tuple(case_results),
        failed_case_ids=failed_ids,
    )


def _seed_evaluation_case(
    repo: SqliteRepository,
    store: IntelligenceStore,
    case: EvaluationCase,
) -> SqliteCollectionReader:
    """Populate SQLite repository and IntelligenceStore verification state for an EvaluationCase."""
    docs_by_id: dict[str, int] = {}
    for p in case.pages:
        docs_by_id[p.document_id] = max(docs_by_id.get(p.document_id, 1), p.page_number)

    repo.register_collection(
        case.collection_id,
        documents=[
            DocumentRecord(
                collection_id=case.collection_id,
                document_id=doc_id,
                source_path=f"/eval/{case.collection_id}/{doc_id}.pdf",
                page_count=max_page,
            )
            for doc_id, max_page in sorted(docs_by_id.items())
        ],
    )

    outcomes: list[VerificationOutcome] = []
    for p in case.pages:
        chunks: tuple[ChunkRecord, ...] = ()
        if p.status == "processed" and p.text.strip():
            chunks = (
                ChunkRecord(
                    collection_id=case.collection_id,
                    document_id=p.document_id,
                    page_number=p.page_number,
                    chunk_id=f"ch-{case.case_id}-{p.document_id}-p{p.page_number}",
                    chunk_index=0,
                    text=p.text,
                ),
            )
        repo.replace_page_bundle(
            PageBundle(
                page=PageRecord(
                    collection_id=case.collection_id,
                    document_id=p.document_id,
                    page_number=p.page_number,
                    status=p.status,
                    text=p.text,
                    extraction_method=p.extraction_method,
                ),
                chunks=chunks,
                facts=p.facts,
            )
        )
        if p.status == "processed" and (p.verified_fact_ids or p.rejected_fact_ids):
            phash = compute_page_hash(p.text)
            for fact in p.facts:
                if fact.fact_id in p.verified_fact_ids:
                    outcomes.append(
                        VerificationOutcome(
                            collection_id=case.collection_id,
                            document_id=p.document_id,
                            page_number=p.page_number,
                            fact_id=fact.fact_id,
                            status="verified",
                            method="deterministic_check",
                            rationale="Verified fixture fact",
                            page_hash=phash,
                        )
                    )
                elif fact.fact_id in p.rejected_fact_ids:
                    outcomes.append(
                        VerificationOutcome(
                            collection_id=case.collection_id,
                            document_id=p.document_id,
                            page_number=p.page_number,
                            fact_id=fact.fact_id,
                            status="rejected",
                            method="deterministic_check",
                            rationale="Rejected fixture fact",
                            page_hash=phash,
                        )
                    )

    if outcomes:
        store.save_verifications(case.collection_id, outcomes)

    return SqliteCollectionReader(case.collection_id, config=store.config.core)


async def run_default_evaluation(
    base_dir: Path,
    *,
    cases: Sequence[EvaluationCase] | None = None,
    live_llm: OpenAIClient | None = None,
    embedding_service: EmbeddingProvider | None = None,
    top_k: int = 5,
) -> EvaluationReport:
    """Run the offline mock or explicit live LLM evaluation benchmark over synthetic fixtures."""
    active_cases = tuple(build_default_evaluation_dataset() if cases is None else cases)
    base_core = Config.from_env() if live_llm is not None else Config(
        openai_api_key="offline-test-key",
        openai_model="gpt-4o-mini",
    )
    core = base_core.model_copy(
        update={
            "database_path": base_dir / "ledis.sqlite3",
            "upload_dir": base_dir / "uploads",
            "processed_dir": base_dir / "processed",
            "index_dir": base_dir / "indexes",
        }
    )
    if embedding_service is None:
        config = IntelligenceConfig(
            core=core,
            embedding_model="offline-hash-64d",
            embedding_dimensions=64,
        )
    else:
        config = IntelligenceConfig.from_core(core)
    repo = SqliteRepository(config.core)
    store = IntelligenceStore(config)
    embedder: EmbeddingProvider = embedding_service or DeterministicHashEmbeddingProvider()
    llm_client: Any = live_llm if live_llm is not None else OfflineMockQALLM()
    mode: Literal["offline_mock", "live_llm"] = "live_llm" if live_llm is not None else "offline_mock"

    readers: dict[str, SqliteCollectionReader] = {}
    for case in active_cases:
        if case.collection_id not in readers:
            readers[case.collection_id] = _seed_evaluation_case(repo, store, case)

    async def _run_case(
        case: EvaluationCase,
        reader: CollectionReader,
        cfg: IntelligenceConfig,
        st: IntelligenceStore,
    ) -> QAResponse:
        bm25 = build_or_load_bm25_index(reader, cfg, force_rebuild=True)
        vidx = await build_or_load_vector_index(reader, embedder, cfg, force_rebuild=True)
        try:
            retriever = HybridRetriever(
                cfg,
                embedding_service=embedder,
                vector_index=vidx,
                bm25_index=bm25,
            )
            return await answer_question(
                reader,
                retriever,
                llm_client,
                case.question,
                cfg,
                store=st,
                top_k=top_k,
                require_verified=case.require_verified,
            )
        finally:
            vidx.close()
            bm25.close()

    return await evaluate_qa_cases(
        active_cases,
        _run_case,
        config=config,
        store=store,
        reader_factory=lambda c: readers[c.collection_id],
        mode=mode,
    )
