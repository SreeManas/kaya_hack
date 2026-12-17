"""Evidence-grounded Question Answering with deterministic citation verification and refusal."""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Annotated, Literal

from pydantic import Field

from core.models import Contract, FactRecord, NonBlank, PageNumber, PageRecord
from intelligence.bm25_index import BM25IndexCompatibilityError, BM25IndexConflictError
from intelligence.config import IntelligenceConfig
from intelligence.hybrid_retrieval import HybridRetrievalError, HybridRetriever, RetrievalMode
from intelligence.llm_client import (
    OpenAIAuthenticationError,
    OpenAIBudgetExceededError,
    OpenAIClient,
    OpenAIConfigurationError,
)
from intelligence.schemas import (
    CitationRef,
    QAResponse,
    RetrievalFilter,
    RetrievalResult,
    RetrievedEvidence,
    TokenUsage,
)
from intelligence.store import IntelligenceStore
from intelligence.vector_index import VectorIndexCompatibilityError, VectorIndexConflictError
from intelligence.verification import (
    _extract_dates,
    _norm_ws,
    _parse_decimal_candidates,
    _phrase_in_text,
    _split_evidence_clauses,
    _token_overlap_ratio,
)
from repository.contracts import CollectionReader

logger = logging.getLogger(__name__)

_SECRET_RE = re.compile(
    r"(sk-[A-Za-z0-9_\-]+|Bearer\s+\S+|api[_-]?key\s*[=:]\s*\S+)",
    re.IGNORECASE,
)
_WORD_RE = re.compile(r"[a-z0-9]{2,}")
_YEAR_INT_RE = re.compile(r"^(?:19|20)\d{2}$")
_CAPITALIZED_ENTITY_RE = re.compile(r"\b[A-Z][a-zA-Z0-9&.\-]{2,}(?:\s+[A-Z][a-zA-Z0-9&.\-]{2,})*\b")
_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "were", "was", "are", "not",
        "but", "have", "has", "had", "into", "their", "they", "which", "about", "what",
        "when", "where", "who", "how", "why", "does", "did", "can", "could", "should",
        "would", "will", "shall", "must", "may", "only", "also", "such", "than", "then",
        "page", "document", "according", "reported", "stated", "states", "based",
        "evidence", "unverified", "verified", "per", "under", "within", "between",
        "whereas", "however", "meanwhile", "conversely", "moreover", "therefore",
    }
)

_QA_SYSTEM_PROMPT = """You are an evidence-grounded financial and legal document analyst.

Rules:
1. Answer the user's question ONLY using the provided retrieved document pages and listed facts.
2. NEVER invent facts, numbers, dates, deadlines, obligations, entities, document IDs, page numbers, fact IDs, or quotes.
3. If the retrieved evidence does not contain enough information to answer the question cleanly, or relies on missing/failed pages or unsupported inference, set status="insufficient_evidence" and briefly state what evidence is missing.
4. For status="answered", provide structured claims in `claims`. Every claim MUST include at least one citation referencing an exact document_id and 1-based page_number from the context, plus a verbatim quote appearing on that page, and relevant fact_id when supported by a listed fact.
5. Distinguish verified facts ([VERIFIED]) from unverified claims ([UNVERIFIED]). Never rely on rejected content.
6. Preserve exact numerical values with units, dates/deadlines, obligations, conditions, and exceptions. If sources conflict, state both values explicitly instead of picking one."""


class QuestionAnsweringError(RuntimeError):
    """Raised when retrieval or LLM execution fails unrecoverably during Q&A."""


class _RawQACitation(Contract):
    collection_id: NonBlank | None = None
    document_id: NonBlank
    page_number: PageNumber
    quote: NonBlank
    fact_id: NonBlank | None = None


class _RawQAClaim(Contract):
    text: NonBlank
    citations: Annotated[tuple[_RawQACitation, ...], Field(min_length=1)]
    is_verified: bool = False


class _RawQAResponse(Contract):
    status: Literal["answered", "insufficient_evidence"]
    answer: NonBlank
    claims: tuple[_RawQAClaim, ...] = ()
    missing_reason: str | None = None


@dataclass(frozen=True, slots=True)
class CitationCheckDetail:
    """Detailed validation outcome for a single candidate citation."""

    citation: CitationRef
    valid: bool
    quote_grounded: bool
    page_processed: bool
    fact_status: Literal["verified", "unverified", "rejected", "none", "missing_or_mismatch"]
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class QAValidationResult:
    """Deterministic validation result for a candidate Q&A output."""

    status: Literal["answered", "insufficient_evidence"]
    answer: str
    citations: tuple[CitationRef, ...]
    citation_details: tuple[CitationCheckDetail, ...]
    rejected_claim_reasons: tuple[str, ...]
    warnings: tuple[str, ...]


def _redact_error(exc: BaseException) -> str:
    cleaned = _SECRET_RE.sub("[REDACTED]", f"{type(exc).__name__}: {exc}")
    collapsed = " ".join(cleaned.split())
    return collapsed[:237] + "..." if len(collapsed) > 240 else collapsed


def _merge_usage(acc: TokenUsage | None, add: TokenUsage | None) -> TokenUsage | None:
    if add is None:
        return acc
    if acc is None:
        return add
    return TokenUsage(
        prompt_tokens=acc.prompt_tokens + add.prompt_tokens,
        completion_tokens=acc.completion_tokens + add.completion_tokens,
        total_tokens=acc.total_tokens + add.total_tokens,
        estimated_cost_usd=acc.estimated_cost_usd + add.estimated_cost_usd,
        model=add.model,
    )


def _quote_in_text(quote: str, text: str) -> bool:
    if not quote.strip() or not text.strip():
        return False
    if quote.strip() in text:
        return True
    if _norm_ws(quote).lower() in _norm_ws(text).lower():
        return True
    return _phrase_in_text(quote, text)


def _significant_claim_tokens(text: str) -> list[str]:
    return [
        tok
        for tok in _WORD_RE.findall(_norm_ws(text).lower())
        if tok not in _STOPWORDS and not _YEAR_INT_RE.match(tok)
    ]


def _numeric_values_supported(claim_text: str, evidence_haystack: str) -> tuple[bool, str | None]:
    """Verify every numerical value claimed appears in the cited evidence haystack."""
    claim_cands = _parse_decimal_candidates(claim_text)
    if not claim_cands:
        return True, None
    ev_cands = _parse_decimal_candidates(evidence_haystack)
    ev_values = {val for val, _, _ in ev_cands}

    # Also allow normalized/scaled equivalents if present as plain integers/decimals in text.
    for val, _unit, _has_pct in claim_cands:
        if val in ev_values:
            continue
        # Allow standalone 4-digit year if the exact year digits appear in evidence (e.g., 2024).
        if val == val.to_integral_value() and Decimal("1900") <= val <= Decimal("2100"):
            if str(int(val)) in evidence_haystack:
                continue
        return False, f"Claimed numeric value '{val}' is not present in cited evidence."
    return True, None


def _dates_supported(claim_text: str, evidence_haystack: str) -> tuple[bool, str | None]:
    claim_dates = _extract_dates(claim_text)
    if not claim_dates:
        return True, None
    ev_dates = _extract_dates(evidence_haystack)
    missing = claim_dates - ev_dates
    if missing:
        return False, f"Claimed date(s) {sorted(missing)} not present in cited evidence."
    return True, None


_PERIOD_TOKEN_RE = re.compile(r"\b(?:FY\s*\d{4}|Q[1-4]\s*\d{4}|\d{4}\s*Q[1-4])\b", re.IGNORECASE)
_NON_ENTITY_PHRASES = frozenset({"fiscal year", "financial year", "doc a", "doc b"})


_SECTION_NUM_RE = re.compile(r"\b(?:section|clause|article|appendix|schedule|table|page)\s+\d+(?:\.\d+)*\b", re.IGNORECASE)


def _non_year_decimals(text: str, page_context: str = "") -> set[Decimal]:
    """Return normalized numeric values excluding standalone 4-digit calendar years and section labels in context."""
    cleaned = text
    if page_context:
        for m in _SECTION_NUM_RE.finditer(text):
            if _phrase_in_text(m.group(0), page_context):
                cleaned = cleaned.replace(m.group(0), " ")
    vals: set[Decimal] = set()
    for val, _unit, _has_scale in _parse_decimal_candidates(cleaned):
        if (
            val == val.to_integral_value()
            and Decimal("1900") <= val <= Decimal("2100")
            and (str(int(val)) in page_context or not page_context)
        ):
            year_s = str(int(val))
            if re.search(
                rf"(?:FY\s*{year_s}|Q[1-4]\s*{year_s}|(?:fiscal|financial)\s+year\s+{year_s}|\b(?:in|of|year)\s+{year_s}\b|{year_s}-\d{{2}}-\d{{2}})",
                text,
                re.IGNORECASE,
            ):
                continue
        vals.add(val)
    return vals


def _extract_clause_entities(clause: str, known_entities: Iterable[str] = ()) -> list[str]:
    """Extract multi-word capitalized entities and known fact entities from a clause."""
    found: list[str] = []
    seen: set[str] = set()
    for ent in _CAPITALIZED_ENTITY_RE.findall(clause):
        ent_norm = _norm_ws(ent).lower()
        if (
            ent_norm in _STOPWORDS
            or ent_norm in _NON_ENTITY_PHRASES
            or ent_norm == "unverified"
            or _PERIOD_TOKEN_RE.fullmatch(ent.strip())
        ):
            continue
        if len(ent_norm.split()) >= 2 and ent_norm not in seen:
            seen.add(ent_norm)
            found.append(ent.strip())
    for known in known_entities:
        kn = _norm_ws(known).lower()
        if kn and kn not in seen and _phrase_in_text(known, clause):
            seen.add(kn)
            found.append(known.strip())
    return found


def _split_evidence_units(texts: Sequence[str]) -> list[str]:
    """Split texts into individual sentences, bullets, and table rows."""
    units: list[str] = []
    for text in texts:
        if not text or not text.strip():
            continue
        for line in text.splitlines():
            line_s = line.strip()
            if not line_s:
                continue
            for clause in _split_evidence_clauses(line_s):
                if clause.strip():
                    units.append(clause.strip())
    return units


_ORG_ENTITY_HINT_RE = re.compile(
    r"\b(?:inc|corp|corporation|ltd|llc|llp|plc|co|company|group|holdings|bank|capital|partners|ventures|industries|systems|solutions|technologies|tech|energy|logistics|mining|robotics|cloud|bio)\b",
    re.IGNORECASE,
)


def _entity_matches_explicit(ent: str, fact_entity: str) -> bool:
    ent_norm = _norm_ws(ent).lower()
    fact_norm = _norm_ws(fact_entity).lower()
    return (
        ent_norm == fact_norm
        or _phrase_in_text(ent, fact_entity)
        or _phrase_in_text(fact_entity, ent)
    )


def _fact_supports_entities(
    clause: str,
    fact: FactRecord,
    clause_entities: Sequence[str],
    known_entities: Iterable[str],
) -> tuple[bool, str | None]:
    """Check whether linked fact strictly supports the entity reference(s) in clause."""
    if not clause_entities:
        return True, None

    known_norm = {_norm_ws(k).lower() for k in known_entities if k and k.strip()}

    if fact.entity:
        # At least one entity in the clause must explicitly match fact.entity.
        matched_fact_ent = any(_entity_matches_explicit(ent, fact.entity) for ent in clause_entities)
        if not matched_fact_ent:
            return (
                False,
                f"Claimed entity {clause_entities[0]!r} does not match linked fact {fact.fact_id!r} entity {fact.entity!r}.",
            )
        # Reject if the clause names another distinct organization/known entity besides fact.entity,
        # even if that other entity appears in fact.evidence_text.
        for ent in clause_entities:
            if _entity_matches_explicit(ent, fact.entity):
                continue
            ent_norm = _norm_ws(ent).lower()
            is_distinct_entity = (ent_norm in known_norm) or bool(_ORG_ENTITY_HINT_RE.search(ent))
            if is_distinct_entity:
                return (
                    False,
                    f"Claimed entity {ent!r} does not match linked fact {fact.fact_id!r} entity {fact.entity!r}.",
                )
        return True, None

    # Linked fact has NO explicit entity field:
    # Do not accept an entity-specific numerical claim unless a single sentence in evidence_text
    # unambiguously associates ONLY the claimed entity with the numeric value (no competing entities).
    clause_nums = _non_year_decimals(clause, fact.evidence_text)
    if not clause_nums:
        return True, None

    ev_clauses = _split_evidence_units([fact.evidence_text])
    ev_entities_all = _extract_clause_entities(fact.evidence_text, known_entities)
    # Require that fact.evidence_text does not mention competing entities and has unambiguous co-location.
    matching_ev_units = [
        unit
        for unit in ev_clauses
        if clause_nums.issubset({v for v, _, _ in _parse_decimal_candidates(unit)})
        and any(_entity_matches_explicit(c_ent, ev_ent) for c_ent in clause_entities for ev_ent in _extract_clause_entities(unit, known_entities))
    ]
    if len(matching_ev_units) == 1:
        unit_ents = _extract_clause_entities(matching_ev_units[0], known_entities)
        if len(ev_entities_all) == 1 and len(unit_ents) == 1 and any(_entity_matches_explicit(c_ent, unit_ents[0]) for c_ent in clause_entities):
            return True, None

    return (
        False,
        f"Linked fact {fact.fact_id!r} has missing entity and cannot unambiguously support entity-specific claim for {clause_entities[0]!r}.",
    )


def _fact_supports_clause(
    clause: str,
    fact: FactRecord,
    known_entities: Iterable[str],
    *,
    page_context: str = "",
) -> tuple[bool, str | None]:
    """Check whether a specific FactRecord supports the entity, period, and numerical values in clause."""
    clause_nums = _non_year_decimals(clause, page_context or fact.evidence_text)
    fact_nums: set[Decimal] = set()
    for src in (fact.raw_value, fact.evidence_text):
        for v, _, _ in _parse_decimal_candidates(src):
            fact_nums.add(v)
    if fact.normalized_value:
        for v, _, _ in _parse_decimal_candidates(fact.normalized_value):
            fact_nums.add(v)
        try:
            fact_nums.add(Decimal(fact.normalized_value).normalize())
        except Exception:
            pass

    if clause_nums and not clause_nums.issubset(fact_nums):
        missing = sorted(str(v) for v in (clause_nums - fact_nums))
        return False, f"Claimed numeric value(s) {missing} are not supported by linked fact {fact.fact_id!r}."

    clause_entities = _extract_clause_entities(clause, known_entities)
    ent_ok, ent_reason = _fact_supports_entities(clause, fact, clause_entities, known_entities)
    if not ent_ok:
        return False, ent_reason

    if fact.period:
        fact_per_norm = re.sub(r"\s+", "", fact.period.strip().lower())
        for pm in _PERIOD_TOKEN_RE.findall(clause):
            pm_norm = re.sub(r"\s+", "", pm.strip().lower())
            if pm_norm != fact_per_norm and not _phrase_in_text(pm, fact.evidence_text):
                return (
                    False,
                    f"Claimed period {pm!r} conflicts with linked fact {fact.fact_id!r} period {fact.period!r}.",
                )

    return True, None


def _claim_supported_by_evidence(
    claim_text: str,
    cited_haystacks: Sequence[str],
    linked_facts: Sequence[FactRecord],
    *,
    cited_quotes: Sequence[str] = (),
    known_entities: Iterable[str] = (),
) -> tuple[bool, str | None]:
    """Deterministically verify that claimed entities, values, dates, and clauses are co-located in evidence."""
    combined_parts = list(cited_haystacks)
    for fact in linked_facts:
        combined_parts.append(fact.evidence_text)
        combined_parts.append(fact.raw_value)
        if fact.normalized_value:
            combined_parts.append(fact.normalized_value)
    combined = "\n".join(p for p in combined_parts if p and p.strip())
    if not combined:
        return False, "No grounded evidence text available to support claim."

    num_ok, num_reason = _numeric_values_supported(claim_text, combined)
    if not num_ok:
        return False, num_reason

    date_ok, date_reason = _dates_supported(claim_text, combined)
    if not date_ok:
        return False, date_reason

    # Reject invented capitalized entities completely absent from the cited evidence.
    ev_lower = _norm_ws(combined).lower()
    for ent in _CAPITALIZED_ENTITY_RE.findall(claim_text):
        ent_norm = _norm_ws(ent).lower()
        if ent_norm in _STOPWORDS or ent_norm in _NON_ENTITY_PHRASES or ent_norm == "unverified":
            continue
        words = ent_norm.split()
        if len(words) >= 2 and ent_norm not in ev_lower:
            if not all(_phrase_in_text(w, ev_lower) for w in words if w not in _STOPWORDS):
                return False, f"Claimed entity '{ent}' is not supported by cited evidence."

    # Build individual sentence/bullet/row evidence units so unrelated entities/values on the same page don't cross-match.
    evidence_units = _split_evidence_units(list(cited_quotes) + list(cited_haystacks))
    all_known = set(known_entities)
    for f in linked_facts:
        if f.entity:
            all_known.add(f.entity)

    claim_clauses = _split_evidence_units([claim_text])

    # 1. When linked facts are present, validate numeric/entity/period alignment against the linked FactRecord(s).
    if linked_facts:
        for c_clause in claim_clauses:
            c_nums = _non_year_decimals(c_clause, combined)
            c_ents = _extract_clause_entities(c_clause, all_known)
            if not c_nums and not c_ents:
                continue
            if c_nums:
                if len(linked_facts) == 1:
                    ok, reason = _fact_supports_clause(
                        c_clause, linked_facts[0], all_known, page_context=combined
                    )
                    if not ok:
                        return False, reason
                else:
                    # Multi-fact claim: every claimed numeric value must be supported by a linked fact
                    # that ALSO passes strict entity validation for the clause.
                    supported_nums: set[Decimal] = set()
                    last_ent_reason: str | None = None
                    for lf in linked_facts:
                        ent_ok, ent_reason = _fact_supports_entities(
                            c_clause, lf, c_ents, all_known
                        )
                        if not ent_ok:
                            last_ent_reason = ent_reason
                            continue
                        for src in (lf.raw_value, lf.evidence_text):
                            for v, _, _ in _parse_decimal_candidates(src):
                                supported_nums.add(v)
                        if lf.normalized_value:
                            try:
                                supported_nums.add(Decimal(lf.normalized_value).normalize())
                            except Exception:
                                pass
                    if not c_nums.issubset(supported_nums):
                        if last_ent_reason is not None and not supported_nums:
                            return False, last_ent_reason
                        _, reason = _fact_supports_clause(
                            c_clause, linked_facts[0], all_known, page_context=combined
                        )
                        return False, reason
            elif c_ents:
                ent_matched_fact = any(
                    _fact_supports_entities(c_clause, f, c_ents, all_known)[0]
                    for f in linked_facts
                )
                if not ent_matched_fact:
                    _, reason = _fact_supports_clause(
                        c_clause, linked_facts[0], all_known, page_context=combined
                    )
                    return False, reason
    else:
        # 2. Without a linked fact_id: require entity and numeric value in the SAME supporting sentence/row/unit.
        for c_clause in claim_clauses:
            c_nums = _non_year_decimals(c_clause, combined)
            c_ents = _extract_clause_entities(c_clause, all_known)
            if c_nums and c_ents:
                co_located = False
                for ev_unit in evidence_units:
                    unit_nums = {v for v, _, _ in _parse_decimal_candidates(ev_unit)}
                    if c_nums.issubset(unit_nums) and all(_phrase_in_text(ent, ev_unit) for ent in c_ents):
                        co_located = True
                        break
                if not co_located:
                    return (
                        False,
                        f"Entity/value association {c_ents} + {sorted(str(v) for v in c_nums)} is not established within the same supporting sentence or row.",
                    )

    claim_tokens = _significant_claim_tokens(claim_text)
    if len(claim_tokens) >= 4:
        overlap = _token_overlap_ratio(" ".join(claim_tokens), combined)
        if overlap < 0.30:
            return (
                False,
                f"Claim lacks sufficient lexical support in cited evidence (token overlap {overlap:.2f} < 0.30).",
            )

    return True, None


_CONFLICT_ACK_RE = re.compile(
    r"\b(?:conflict(?:s|ing)?|contradict(?:s|ory|ion)?|disagree(?:s|ment)?|differ(?:s|ent|ence)?|versus|whereas|however|disputed?|inconsistent|uncertain)\b",
    re.IGNORECASE,
)


def _detect_retrieved_conflicts(
    facts: Iterable[FactRecord],
) -> list[tuple[str, tuple[str, ...], tuple[tuple[str, int], ...]]]:
    """Identify conflicting normalized values among comparable facts on retrieved pages."""
    buckets: dict[tuple[str, str, str, str, str], dict[str, FactRecord]] = {}
    for fact in facts:
        if fact.verification_status == "rejected":
            continue
        if not fact.metric or not fact.entity or not fact.period or not fact.normalized_value:
            continue
        period_norm = re.sub(r"[\s\-_/]+", "", fact.period.strip().lower())
        period_norm = period_norm.replace("fiscalyear", "fy").replace("financialyear", "fy")
        key = (
            _norm_ws(fact.metric).lower(),
            _norm_ws(fact.entity).lower(),
            period_norm,
            _norm_ws(fact.unit or "").lower(),
            _norm_ws(fact.condition or "").lower(),
        )
        raw_norm = _norm_ws(fact.normalized_value).lower()
        try:
            dec_key = f"dec:{Decimal(fact.normalized_value).normalize():f}"
            val_key = dec_key
        except Exception:
            val_key = f"str:{raw_norm}"
        buckets.setdefault(key, {}).setdefault(val_key, fact)

    conflicts: list[tuple[str, tuple[str, ...], tuple[tuple[str, int], ...]]] = []
    for (metric, entity, period, _unit, _cond), val_map in buckets.items():
        if len(val_map) >= 2:
            raw_vals = tuple(dict.fromkeys(f.raw_value for f in val_map.values()))
            coords = tuple(dict.fromkeys((f.document_id, f.page_number) for f in val_map.values()))
            conflicts.append((f"{metric} ({entity}, {period})", raw_vals, coords))
    return conflicts


def _value_disclosed_in_answer(
    raw_val: str,
    norm_ans: str,
    ans_decimals: set[Decimal],
) -> bool:
    if _norm_ws(raw_val).lower() in norm_ans:
        return True
    val_cands = {v for v, _, _ in _parse_decimal_candidates(raw_val)}
    if val_cands and val_cands.issubset(ans_decimals):
        return True
    return False


def _answer_acknowledges_conflict(
    answer_text: str,
    conflict_vals: tuple[str, ...],
) -> bool:
    """Require explicit conflict explanation AND disclosure of every distinct conflicting value."""
    if not _CONFLICT_ACK_RE.search(answer_text):
        return False
    norm_ans = _norm_ws(answer_text).lower()
    ans_decimals = {v for v, _, _ in _parse_decimal_candidates(answer_text)}
    return all(
        _value_disclosed_in_answer(rv, norm_ans, ans_decimals)
        for rv in conflict_vals
    )


def validate_qa_claims(
    *,
    collection_id: str,
    raw_response: _RawQAResponse,
    retrieved_evidence: Sequence[RetrievedEvidence],
    hydrated_pages: dict[tuple[str, int], PageRecord],
    facts_by_id: dict[str, FactRecord],
    facts_by_page: dict[tuple[str, int], tuple[FactRecord, ...]],
    index_stale: bool = False,
    require_verified: bool = False,
    retrieved_conflicts: Sequence[
        tuple[str, tuple[str, ...]] | tuple[str, tuple[str, ...], tuple[tuple[str, int], ...]]
    ] = (),
) -> QAValidationResult:
    """Deterministically validate LLM QA claims and citations against retrieved source pages."""
    warnings: list[str] = []
    rejected_reasons: list[str] = []
    citation_details: list[CitationCheckDetail] = []

    if raw_response.status == "insufficient_evidence":
        reason = (raw_response.missing_reason or raw_response.answer).strip()
        return QAValidationResult(
            status="insufficient_evidence",
            answer=reason,
            citations=(),
            citation_details=(),
            rejected_claim_reasons=(),
            warnings=(),
        )

    evidence_by_page: dict[tuple[str, int], list[RetrievedEvidence]] = {}
    for ev in retrieved_evidence:
        if ev.collection_id != collection_id:
            raise ValueError(
                f"Retrieved evidence {ev.source_id} belongs to {ev.collection_id!r}, expected {collection_id!r}"
            )
        evidence_by_page.setdefault((ev.document_id, ev.page_number), []).append(ev)

    valid_claim_texts: list[str] = []
    accepted_citations: list[CitationRef] = []
    seen_cit_keys: set[tuple[str, str, int, str, str | None]] = set()
    used_unverified = False
    has_any_verified = False

    for claim in raw_response.claims:
        claim_citations: list[CitationRef] = []
        claim_haystacks: list[str] = []
        claim_facts: list[FactRecord] = []
        claim_has_verified = False
        claim_uses_unverified = False

        for raw_cit in claim.citations:
            cit_collection = raw_cit.collection_id or collection_id
            if cit_collection != collection_id:
                rejected_reasons.append(
                    f"Rejected citation for wrong collection {cit_collection!r} (expected {collection_id!r})."
                )
                citation_details.append(
                    CitationCheckDetail(
                        citation=CitationRef(
                            collection_id=cit_collection,
                            document_id=raw_cit.document_id,
                            page_number=raw_cit.page_number,
                            quote=raw_cit.quote,
                            fact_id=raw_cit.fact_id,
                            verified_on_page=False,
                        ),
                        valid=False,
                        quote_grounded=False,
                        page_processed=False,
                        fact_status="none",
                        reason="Cross-collection citation rejected.",
                    )
                )
                continue

            coord = (raw_cit.document_id, raw_cit.page_number)
            page_hits = evidence_by_page.get(coord, [])
            if not page_hits:
                rejected_reasons.append(
                    f"Rejected citation ({raw_cit.document_id} p.{raw_cit.page_number}): coordinate not in retrieved evidence."
                )
                citation_details.append(
                    CitationCheckDetail(
                        citation=CitationRef(
                            collection_id=collection_id,
                            document_id=raw_cit.document_id,
                            page_number=raw_cit.page_number,
                            quote=raw_cit.quote,
                            fact_id=raw_cit.fact_id,
                            verified_on_page=False,
                        ),
                        valid=False,
                        quote_grounded=False,
                        page_processed=False,
                        fact_status="none",
                        reason="Cited document/page is not present in retrieved evidence.",
                    )
                )
                continue

            page_rec = hydrated_pages.get(coord)
            if page_rec is None or page_rec.status != "processed":
                rejected_reasons.append(
                    f"Rejected citation ({raw_cit.document_id} p.{raw_cit.page_number}): source page missing or failed."
                )
                citation_details.append(
                    CitationCheckDetail(
                        citation=CitationRef(
                            collection_id=collection_id,
                            document_id=raw_cit.document_id,
                            page_number=raw_cit.page_number,
                            quote=raw_cit.quote,
                            fact_id=raw_cit.fact_id,
                            verified_on_page=False,
                        ),
                        valid=False,
                        quote_grounded=False,
                        page_processed=False,
                        fact_status="none",
                        reason="Source page is missing or not processed.",
                    )
                )
                continue

            # Check quote grounding against actual hydrated page text (or processed snippet for table-only pages).
            quote_in_page = _quote_in_text(raw_cit.quote, page_rec.text)
            quote_in_snippet = any(
                h.page_status == "processed" and _quote_in_text(raw_cit.quote, h.snippet)
                for h in page_hits
            )
            quote_grounded = quote_in_page or (not page_rec.text.strip() and quote_in_snippet)
            if not quote_grounded:
                rejected_reasons.append(
                    f"Rejected citation ({raw_cit.document_id} p.{raw_cit.page_number}): quote not found on source page."
                )
                citation_details.append(
                    CitationCheckDetail(
                        citation=CitationRef(
                            collection_id=collection_id,
                            document_id=raw_cit.document_id,
                            page_number=raw_cit.page_number,
                            quote=raw_cit.quote,
                            fact_id=raw_cit.fact_id,
                            verified_on_page=False,
                        ),
                        valid=False,
                        quote_grounded=False,
                        page_processed=True,
                        fact_status="none",
                        reason="Quoted text was not found on the hydrated source page.",
                    )
                )
                continue

            fact_status: Literal["verified", "unverified", "rejected", "none", "missing_or_mismatch"] = "none"
            linked_fact: FactRecord | None = None
            verified_on_page = False

            if raw_cit.fact_id is not None:
                linked_fact = facts_by_id.get(raw_cit.fact_id)
                if (
                    linked_fact is None
                    or linked_fact.collection_id != collection_id
                    or (linked_fact.document_id, linked_fact.page_number) != coord
                ):
                    rejected_reasons.append(
                        f"Rejected citation ({raw_cit.document_id} p.{raw_cit.page_number}): invalid or mismatched fact_id {raw_cit.fact_id!r}."
                    )
                    citation_details.append(
                        CitationCheckDetail(
                            citation=CitationRef(
                                collection_id=collection_id,
                                document_id=raw_cit.document_id,
                                page_number=raw_cit.page_number,
                                quote=raw_cit.quote,
                                fact_id=raw_cit.fact_id,
                                verified_on_page=False,
                            ),
                            valid=False,
                            quote_grounded=True,
                            page_processed=True,
                            fact_status="missing_or_mismatch",
                            reason="Provided fact_id does not exist on the cited page.",
                        )
                    )
                    continue
                if linked_fact.verification_status == "rejected":
                    rejected_reasons.append(
                        f"Rejected citation referencing rejected fact {raw_cit.fact_id!r}."
                    )
                    citation_details.append(
                        CitationCheckDetail(
                            citation=CitationRef(
                                collection_id=collection_id,
                                document_id=raw_cit.document_id,
                                page_number=raw_cit.page_number,
                                quote=raw_cit.quote,
                                fact_id=raw_cit.fact_id,
                                verified_on_page=False,
                            ),
                            valid=False,
                            quote_grounded=True,
                            page_processed=True,
                            fact_status="rejected",
                            reason="Referenced fact has rejected verification status.",
                        )
                    )
                    continue
                fact_status = linked_fact.verification_status
                claim_facts.append(linked_fact)
                verified_on_page = (
                    not index_stale
                    and linked_fact.verification_status == "verified"
                    and any(h.source_page_verified for h in page_hits)
                )
                if linked_fact.verification_status == "verified" and not index_stale:
                    claim_has_verified = True
                else:
                    claim_uses_unverified = True
            else:
                # No fact_id provided: check if matching unverified/verified facts exist on that page.
                page_facts = facts_by_page.get(coord, ())
                matching_verified = any(
                    f.verification_status == "verified"
                    and (_quote_in_text(raw_cit.quote, f.evidence_text) or _quote_in_text(f.evidence_text, raw_cit.quote))
                    for f in page_facts
                )
                matching_unverified = any(
                    f.verification_status == "unverified"
                    and (_quote_in_text(raw_cit.quote, f.evidence_text) or _quote_in_text(f.evidence_text, raw_cit.quote))
                    for f in page_facts
                )
                if matching_verified and not index_stale:
                    fact_status = "verified"
                    verified_on_page = any(h.source_page_verified for h in page_hits)
                    claim_has_verified = True
                elif matching_unverified or index_stale or not any(h.source_page_verified for h in page_hits):
                    fact_status = "unverified" if matching_unverified else "none"
                    verified_on_page = False
                    claim_uses_unverified = True
                else:
                    # Quote is verbatim on a processed, non-stale, verified source page without conflicting unverified fact.
                    verified_on_page = True
                    claim_has_verified = True

            cit_ref = CitationRef(
                collection_id=collection_id,
                document_id=raw_cit.document_id,
                page_number=raw_cit.page_number,
                quote=raw_cit.quote.strip(),
                fact_id=raw_cit.fact_id,
                verified_on_page=verified_on_page,
            )
            claim_citations.append(cit_ref)
            claim_haystacks.append(raw_cit.quote)
            if page_rec.text.strip():
                claim_haystacks.append(page_rec.text)
            for h in page_hits:
                claim_haystacks.append(h.snippet)
            citation_details.append(
                CitationCheckDetail(
                    citation=cit_ref,
                    valid=True,
                    quote_grounded=True,
                    page_processed=True,
                    fact_status=fact_status,
                )
            )

        if not claim_citations:
            rejected_reasons.append(f"Dropped claim with no valid citations: {claim.text!r}")
            continue

        known_entities = {
            f.entity
            for cit in claim_citations
            for f in facts_by_page.get((cit.document_id, cit.page_number), ())
            if f.entity
        }
        supported, support_reason = _claim_supported_by_evidence(
            claim.text,
            claim_haystacks,
            claim_facts,
            cited_quotes=[cit.quote for cit in claim_citations],
            known_entities=known_entities,
        )
        if not supported:
            rejected_reasons.append(f"Dropped unsupported claim: {support_reason}")
            continue

        if require_verified and not claim_has_verified:
            rejected_reasons.append(
                f"Dropped unverified claim under require_verified=True: {claim.text!r}"
            )
            continue

        for cit in claim_citations:
            dedup_key = (
                cit.collection_id,
                cit.document_id,
                cit.page_number,
                _norm_ws(cit.quote).lower(),
                cit.fact_id,
            )
            if dedup_key not in seen_cit_keys:
                seen_cit_keys.add(dedup_key)
                accepted_citations.append(cit)

        claim_text_out = claim.text.strip()
        if (claim_uses_unverified or index_stale or not claim_has_verified) and not claim_text_out.lower().startswith("[unverified]"):
            if not claim_has_verified:
                claim_text_out = f"[Unverified] {claim_text_out}"
                used_unverified = True
        if claim_has_verified:
            has_any_verified = True
        if claim_uses_unverified:
            used_unverified = True
        valid_claim_texts.append(claim_text_out)

    if not valid_claim_texts or not accepted_citations:
        detail = (
            " ".join(rejected_reasons[:3])
            if rejected_reasons
            else "No valid, grounded claims remained after verification."
        )
        return QAValidationResult(
            status="insufficient_evidence",
            answer=f"Insufficient verified evidence to answer the question: {detail}",
            citations=(),
            citation_details=tuple(citation_details),
            rejected_claim_reasons=tuple(rejected_reasons),
            warnings=tuple(warnings),
        )

    if rejected_reasons:
        warnings.append(
            f"Removed {len(rejected_reasons)} unsupported or improperly cited claim(s)/citation(s)."
        )
    if used_unverified:
        warnings.append(
            "Answer incorporates unverified or stale evidence; treat unverified claims with caution."
        )
    if used_unverified and has_any_verified:
        warnings.append(
            "Answer combines verified and unverified evidence; check per-citation verification flags."
        )

    final_answer = " ".join(valid_claim_texts)
    cited_coords = {(c.document_id, c.page_number) for c in accepted_citations}
    norm_ans = _norm_ws(final_answer).lower()
    ans_cands = {v for v, _, _ in _parse_decimal_candidates(final_answer)}

    for entry in retrieved_conflicts:
        if len(entry) == 3:
            topic, conflict_vals, conflict_coords = entry
        else:
            topic, conflict_vals = entry
            conflict_coords = ()

        warnings.append(
            f"Retrieved evidence contains conflicting values for {topic}: {' vs '.join(conflict_vals)}."
        )
        touches_conflict = (
            any(_value_disclosed_in_answer(rv, norm_ans, ans_cands) for rv in conflict_vals)
            or bool(set(conflict_coords) & cited_coords)
            or bool(_CONFLICT_ACK_RE.search(final_answer))
        )
        if touches_conflict and not _answer_acknowledges_conflict(final_answer, conflict_vals):
            return QAValidationResult(
                status="insufficient_evidence",
                answer=(
                    f"Insufficient resolved evidence for {topic}: retrieved sources report conflicting "
                    f"values ({' vs '.join(conflict_vals)}) without disclosing all conflicting reports."
                ),
                citations=(),
                citation_details=tuple(citation_details),
                rejected_claim_reasons=tuple(rejected_reasons)
                + (f"Undisclosed or unresolved conflict on {topic}: {' vs '.join(conflict_vals)}",),
                warnings=tuple(dict.fromkeys(warnings)),
            )

    return QAValidationResult(
        status="answered",
        answer=final_answer,
        citations=tuple(accepted_citations),
        citation_details=tuple(citation_details),
        rejected_claim_reasons=tuple(rejected_reasons),
        warnings=tuple(dict.fromkeys(warnings)),
    )


def _load_facts_for_retrieved_pages(
    reader: CollectionReader,
    store: IntelligenceStore | None,
    page_coords: set[tuple[str, int]],
    *,
    max_facts_per_page: int,
) -> tuple[dict[str, FactRecord], dict[tuple[str, int], tuple[FactRecord, ...]], int]:
    """Stream facts only for the specific documents present in retrieved evidence."""
    facts_by_id: dict[str, FactRecord] = {}
    grouped: dict[tuple[str, int], list[FactRecord]] = {}
    rejected_excluded = 0
    doc_ids = sorted({doc_id for doc_id, _ in page_coords})

    for doc_id in doc_ids:
        fact_iter: Iterable[FactRecord]
        if store is not None:
            fact_iter = store.iter_merged_facts(reader, document_id=doc_id, include_rejected=True)
        else:
            fact_iter = reader.iter_facts(document_id=doc_id)

        for fact in fact_iter:
            if fact.collection_id != reader.collection_id:
                raise ValueError(
                    f"Fact {fact.fact_id} belongs to {fact.collection_id!r}, expected {reader.collection_id!r}"
                )
            if fact.verification_status == "rejected":
                rejected_excluded += 1
                continue
            coord = (fact.document_id, fact.page_number)
            if coord not in page_coords:
                continue
            if fact.fact_id in facts_by_id:
                continue
            facts_by_id[fact.fact_id] = fact
            grouped.setdefault(coord, []).append(fact)

    bounded_by_page: dict[tuple[str, int], tuple[FactRecord, ...]] = {}
    for coord, flist in grouped.items():
        # Prioritize verified facts over unverified when bounding facts per page.
        flist_sorted = sorted(
            flist,
            key=lambda f: (0 if f.verification_status == "verified" else 1, f.fact_id),
        )
        bounded_by_page[coord] = tuple(flist_sorted[:max_facts_per_page])

    return facts_by_id, bounded_by_page, rejected_excluded


def _build_bounded_qa_prompt(
    *,
    collection_id: str,
    question: str,
    usable_hits: Sequence[RetrievedEvidence],
    hydrated_pages: dict[tuple[str, int], PageRecord],
    facts_by_page: dict[tuple[str, int], tuple[FactRecord, ...]],
    max_prompt_chars: int,
) -> tuple[str, bool]:
    """Construct a bounded prompt preserving doc/page/source IDs without sending full collections."""
    header = (
        f"Collection ID: {collection_id}\n"
        f"Question: {question.strip()}\n\n"
        "Retrieved Evidence (cite ONLY these document_id and 1-based page_number coordinates):\n"
    )
    parts: list[str] = [header]
    used_chars = len(header)
    truncated = False

    # Deduplicate pages in rank order while preserving snippet/source metadata.
    seen_coords: set[tuple[str, int]] = set()
    for hit in usable_hits:
        coord = (hit.document_id, hit.page_number)
        if coord in seen_coords:
            continue
        seen_coords.add(coord)
        page_rec = hydrated_pages[coord]
        page_label = "VERIFIED_PAGE" if hit.source_page_verified else "UNVERIFIED_OR_STALE_PAGE"
        partial_note = " [PARTIAL_PAGE]" if hit.is_partial_page else ""

        raw_page_text = page_rec.text.strip() or hit.snippet.strip()
        remaining = max_prompt_chars - used_chars
        if remaining < 220:
            truncated = True
            break

        block_header = (
            f"\n--- Source: doc={hit.document_id}, page={hit.page_number}, "
            f"source_id={hit.source_id} ({page_label}{partial_note}) ---\n"
        )
        facts_lines: list[str] = []
        for f in facts_by_page.get(coord, ()):
            status_tag = f.verification_status.upper()
            meta = ", ".join(
                p for p in (f.metric, f.entity, f.period, f.condition) if p
            )
            facts_lines.append(
                f"  * [{status_tag}] fact_id={f.fact_id} | value={f.raw_value!r} "
                f"({meta or 'general'}) | evidence={f.evidence_text!r}"
            )
        facts_block = ("Facts:\n" + "\n".join(facts_lines) + "\n") if facts_lines else ""

        overhead = len(block_header) + len(facts_block) + len("Page text:\n\n")
        avail_text = remaining - overhead
        if avail_text < 120:
            truncated = True
            break
        if len(raw_page_text) > avail_text:
            snippet_focus = hit.snippet.strip()
            if snippet_focus and snippet_focus in raw_page_text and avail_text > len(snippet_focus) + 60:
                idx = raw_page_text.index(snippet_focus)
                pad = max(0, (avail_text - len(snippet_focus) - 32) // 2)
                start = max(0, idx - pad)
                end = min(len(raw_page_text), idx + len(snippet_focus) + pad)
                page_excerpt = raw_page_text[start:end].strip() + " [...]"
            else:
                page_excerpt = raw_page_text[: max(80, avail_text - 10)].rstrip() + " [...]"
            truncated = True
        else:
            page_excerpt = raw_page_text

        block = f"{block_header}{facts_block}Page text:\n{page_excerpt}\n"
        parts.append(block)
        used_chars += len(block)

    return "".join(parts), truncated


async def answer_question(
    reader: CollectionReader,
    retriever: HybridRetriever | None,
    llm: OpenAIClient,
    question: str,
    config: IntelligenceConfig | None = None,
    *,
    store: IntelligenceStore | None = None,
    retrieval_result: RetrievalResult | None = None,
    top_k: int | None = None,
    filters: RetrievalFilter | None = None,
    mode: RetrievalMode = "hybrid",
    allow_degraded: bool = True,
    check_staleness: bool = True,
    max_prompt_chars: int = 12_000,
    max_facts_per_page: int = 12,
    model: str | None = None,
    max_output_tokens: int = 900,
    temperature: float | None = None,
    require_verified: bool = False,
) -> QAResponse:
    """Answer a natural-language question using hybrid retrieval, bounded LLM synthesis, and citation verification."""
    collection_id = reader.collection_id
    if not isinstance(collection_id, str) or not collection_id.strip():
        raise ValueError("reader.collection_id must be a nonblank string")
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a nonblank string")
    if retriever is None and retrieval_result is None:
        raise ValueError("Either retriever or retrieval_result must be provided")
    if config is not None and store is not None and store.config.core.processed_dir != config.core.processed_dir:
        raise ValueError("store and config must point to the same processed_dir")
    if type(max_prompt_chars) is not int or max_prompt_chars < 500:
        raise ValueError("max_prompt_chars must be an integer >= 500")
    if type(max_facts_per_page) is not int or max_facts_per_page < 0:
        raise ValueError("max_facts_per_page must be an integer >= 0")
    if type(max_output_tokens) is not int or max_output_tokens < 1:
        raise ValueError("max_output_tokens must be a positive integer")

    effective_config = config
    if effective_config is None and store is not None:
        effective_config = store.config

    coverage = reader.get_coverage()
    coverage_warnings: list[str] = []
    if coverage.pages_failed > 0:
        coverage_warnings.append(
            f"Collection has {coverage.pages_failed} failed page(s); answers reflect processed pages only."
        )

    if retrieval_result is None and (coverage.documents_total == 0 or coverage.pages_processed == 0):
        coverage_warnings.append("Collection contains no processed pages.")
        return QAResponse(
            collection_id=collection_id,
            question=question.strip(),
            status="insufficient_evidence",
            answer="Insufficient evidence to answer the question because the collection has no processed documents or pages.",
            citations=(),
            retrieved_evidence=(),
            coverage_warnings=tuple(dict.fromkeys(coverage_warnings)),
            usage=None,
        )

    if retrieval_result is None:
        assert retriever is not None
        try:
            retrieval_result = await retriever.retrieve(
                reader,
                question.strip(),
                top_k=top_k,
                filters=filters,
                mode=mode,
                allow_degraded=allow_degraded,
                check_staleness=check_staleness,
            )
        except asyncio.CancelledError:
            raise
        except (
            ValueError,
            TypeError,
            VectorIndexCompatibilityError,
            VectorIndexConflictError,
            BM25IndexCompatibilityError,
            BM25IndexConflictError,
        ):
            raise
        except HybridRetrievalError as exc:
            raise QuestionAnsweringError(
                f"Hybrid retrieval failed for collection {collection_id!r}: {_redact_error(exc)}"
            ) from exc
    else:
        if retrieval_result.collection_id != collection_id:
            raise ValueError(
                f"RetrievalResult belongs to collection {retrieval_result.collection_id!r}, expected {collection_id!r}"
            )

    for w in retrieval_result.warnings:
        coverage_warnings.append(w)
    for err in retrieval_result.engine_errors:
        coverage_warnings.append(f"Retrieval degradation: {err}")

    if not retrieval_result.hits:
        return QAResponse(
            collection_id=collection_id,
            question=question.strip(),
            status="insufficient_evidence",
            answer="Insufficient evidence to answer the question: retrieval returned no matching evidence.",
            citations=(),
            retrieved_evidence=(),
            coverage_warnings=tuple(dict.fromkeys(coverage_warnings)),
            usage=None,
        )

    # Hydrate and independently confirm each retrieved coordinate against reader.get_page().
    hydrated_pages: dict[tuple[str, int], PageRecord] = {}
    usable_hits: list[RetrievedEvidence] = []
    skipped_unavailable = 0

    for hit in retrieval_result.hits:
        if hit.collection_id != collection_id:
            raise ValueError(
                f"Retrieved hit {hit.source_id} belongs to {hit.collection_id!r}, expected {collection_id!r}"
            )
        coord = (hit.document_id, hit.page_number)
        if coord not in hydrated_pages:
            try:
                page_rec = reader.get_page(hit.document_id, hit.page_number)
            except KeyError:
                page_rec = None
            if page_rec is not None:
                if page_rec.collection_id != collection_id:
                    raise ValueError(
                        f"Page {coord} belongs to {page_rec.collection_id!r}, expected {collection_id!r}"
                    )
                hydrated_pages[coord] = page_rec

        page_rec = hydrated_pages.get(coord)
        if page_rec is None or page_rec.status != "processed" or hit.page_status != "processed":
            skipped_unavailable += 1
            continue
        usable_hits.append(hit)

    if skipped_unavailable:
        coverage_warnings.append(
            f"Excluded {skipped_unavailable} retrieved hit(s) whose source pages are missing or failed."
        )

    if not usable_hits:
        return QAResponse(
            collection_id=collection_id,
            question=question.strip(),
            status="insufficient_evidence",
            answer="Insufficient evidence to answer the question: all retrieved source pages are missing or failed processing.",
            citations=(),
            retrieved_evidence=retrieval_result.hits,
            coverage_warnings=tuple(dict.fromkeys(coverage_warnings)),
            usage=None,
        )

    usable_coords = {(h.document_id, h.page_number) for h in usable_hits}
    facts_by_id, facts_by_page, rejected_excluded = _load_facts_for_retrieved_pages(
        reader,
        store,
        usable_coords,
        max_facts_per_page=max_facts_per_page,
    )
    if rejected_excluded:
        coverage_warnings.append(
            f"Excluded {rejected_excluded} rejected fact(s) from Q&A evidence context."
        )

    user_prompt, prompt_truncated = _build_bounded_qa_prompt(
        collection_id=collection_id,
        question=question.strip(),
        usable_hits=usable_hits,
        hydrated_pages=hydrated_pages,
        facts_by_page=facts_by_page,
        max_prompt_chars=max_prompt_chars,
    )
    if prompt_truncated:
        coverage_warnings.append(
            f"Evidence prompt truncated to max_prompt_chars={max_prompt_chars}; not all retrieved text was sent."
        )

    try:
        gen_result = await llm.generate(
            system_prompt=_QA_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            model=model,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            response_schema=_RawQAResponse,
            collection_id=collection_id,
            operation="question_answering",
        )
    except asyncio.CancelledError:
        raise
    except (
        OpenAIAuthenticationError,
        OpenAIBudgetExceededError,
        OpenAIConfigurationError,
    ):
        raise
    except Exception as exc:
        raise QuestionAnsweringError(
            f"LLM Q&A generation failed for collection {collection_id!r}: {_redact_error(exc)}"
        ) from exc

    raw_payload = gen_result.parsed
    if not isinstance(raw_payload, _RawQAResponse):
        raw_payload = _RawQAResponse.model_validate(raw_payload)

    retrieved_conflicts = _detect_retrieved_conflicts(facts_by_id.values())

    validation = validate_qa_claims(
        collection_id=collection_id,
        raw_response=raw_payload,
        retrieved_evidence=retrieval_result.hits,
        hydrated_pages=hydrated_pages,
        facts_by_id=facts_by_id,
        facts_by_page=facts_by_page,
        index_stale=retrieval_result.index_stale,
        require_verified=require_verified,
        retrieved_conflicts=retrieved_conflicts,
    )
    coverage_warnings.extend(validation.warnings)

    return QAResponse(
        collection_id=collection_id,
        question=question.strip(),
        status=validation.status,
        answer=validation.answer,
        citations=validation.citations,
        retrieved_evidence=retrieval_result.hits,
        coverage_warnings=tuple(dict.fromkeys(coverage_warnings)),
        usage=gen_result.usage,
    )
