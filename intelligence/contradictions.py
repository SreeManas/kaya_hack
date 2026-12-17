"""Evidence-grounded contradiction detection across documents within a collection."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import sqlite3
import tempfile
from collections.abc import Sequence
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Annotated, Literal
from uuid import NAMESPACE_URL, uuid5

from pydantic import Field

from core.models import Contract, FactRecord, NonBlank
from intelligence.config import IntelligenceConfig
from intelligence.llm_client import (
    OpenAIAuthenticationError,
    OpenAIBudgetExceededError,
    OpenAIClient,
    OpenAIConfigurationError,
)
from intelligence.schemas import (
    ContradictionItem,
    ContradictionReport,
    ContradictionSide,
    TokenUsage,
)
from intelligence.store import IntelligenceStore
from intelligence.vector_index import compute_corpus_fingerprint
from repository.contracts import CollectionReader

logger = logging.getLogger(__name__)

_WS_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"[a-z0-9]{2,}")

_BASIS_GROUPS: tuple[tuple[str, dict[str, re.Pattern[str]]], ...] = (
    (
        "gross_net",
        {
            "gross": re.compile(r"\bgross\b", re.IGNORECASE),
            "net": re.compile(r"\bnet\b", re.IGNORECASE),
        },
    ),
    (
        "accounting_basis",
        {
            "gaap": re.compile(r"\b(?:gaap|ifrs|statutory|audited)\b", re.IGNORECASE),
            "adjusted": re.compile(r"\b(?:non[-\s]?gaap|adjusted|pro[-\s]?forma)\b", re.IGNORECASE),
        },
    ),
    (
        "actual_projected",
        {
            "actual": re.compile(r"\b(?:actual|historical|reported)\b", re.IGNORECASE),
            "projected": re.compile(
                r"\b(?:projected|projection|forecast|estimated|estimate|guidance|target|budgeted|planned)\b",
                re.IGNORECASE,
            ),
            "revised": re.compile(r"\b(?:revised|restated|amended)\b", re.IGNORECASE),
        },
    ),
)

_METRIC_ALIASES: dict[str, str] = {
    "total revenue": "revenue",
    "annual revenue": "revenue",
    "sales": "revenue",
    "turnover": "revenue",
    "ebitda": "ebitda",
    "adjusted ebitda": "adjusted ebitda",
    "net income": "net income",
    "net profit": "net income",
    "gross profit": "gross profit",
    "gross margin": "gross margin",
    "net margin": "net margin",
    "interest rate": "interest rate",
    "leverage ratio": "leverage ratio",
    "capital expenditure": "capital expenditure",
    "capex": "capital expenditure",
}

_PERIOD_TEXT_RE = re.compile(
    r"\b(?:Q[1-4]\s*(?:FY|fiscal\s+year|financial\s+year)?\s*(?:20\d{2}|\d{2})|"
    r"(?:FY|fiscal\s+year|financial\s+year)\s*(?:20\d{2}|\d{2})(?:\s*[-/–]\s*(?:20\d{2}|\d{2}))?)\b",
    re.IGNORECASE,
)

_SCALE_POWERS: dict[str, int] = {
    "k": 3,
    "thousand": 3,
    "thousands": 3,
    "m": 6,
    "mn": 6,
    "mm": 6,
    "million": 6,
    "millions": 6,
    "b": 9,
    "bn": 9,
    "billion": 9,
    "billions": 9,
    "t": 12,
    "tn": 12,
    "trillion": 12,
    "trillions": 12,
    "lakh": 5,
    "lakhs": 5,
    "cr": 7,
    "crore": 7,
    "crores": 7,
}

_UNIT_FAMILY_MAP: dict[str, tuple[str, Decimal]] = {
    "$": ("USD", Decimal("1")),
    "us$": ("USD", Decimal("1")),
    "usd": ("USD", Decimal("1")),
    "€": ("EUR", Decimal("1")),
    "eur": ("EUR", Decimal("1")),
    "£": ("GBP", Decimal("1")),
    "gbp": ("GBP", Decimal("1")),
    "₹": ("INR", Decimal("1")),
    "rs": ("INR", Decimal("1")),
    "rs.": ("INR", Decimal("1")),
    "inr": ("INR", Decimal("1")),
    "¥": ("JPY", Decimal("1")),
    "jpy": ("JPY", Decimal("1")),
    "%": ("rate_bps", Decimal("100")),
    "％": ("rate_bps", Decimal("100")),
    "pct": ("rate_bps", Decimal("100")),
    "percent": ("rate_bps", Decimal("100")),
    "percentage": ("rate_bps", Decimal("100")),
    "per cent": ("rate_bps", Decimal("100")),
    "bps": ("rate_bps", Decimal("1")),
    "bp": ("rate_bps", Decimal("1")),
    "basis point": ("rate_bps", Decimal("1")),
    "basis points": ("rate_bps", Decimal("1")),
    "pp": ("percentage_points", Decimal("1")),
    "day": ("duration_days", Decimal("1")),
    "days": ("duration_days", Decimal("1")),
    "business day": ("duration_days", Decimal("1")),
    "business days": ("duration_days", Decimal("1")),
    "calendar day": ("duration_days", Decimal("1")),
    "calendar days": ("duration_days", Decimal("1")),
    "week": ("duration_days", Decimal("7")),
    "weeks": ("duration_days", Decimal("7")),
    "month": ("duration_months", Decimal("1")),
    "months": ("duration_months", Decimal("1")),
    "year": ("duration_months", Decimal("12")),
    "years": ("duration_months", Decimal("12")),
    "hour": ("duration_hours", Decimal("1")),
    "hours": ("duration_hours", Decimal("1")),
    "x": ("multiple_x", Decimal("1")),
}

_CURRENCY_EXPR = r"(?:US\$|Rs\.?|INR|USD|EUR|GBP|JPY|[₹$€£¥])"
_SCALE_EXPR = (
    r"(?:trillions?|billions?|millions?|thousands?|crores?|lakhs?|"
    r"tn|bn|mn|mm|cr|[kKmMbBtT])"
)
_VALUE_RE = re.compile(
    rf"""
    (?P<sign>[+−-])?\s*
    (?:(?P<cur>{_CURRENCY_EXPR})\s*)?
    (?P<num>\d[\d,]*(?:\.\d+)?|\.\d+)
    (?:\s*(?P<scale>{_SCALE_EXPR})(?![a-zA-Z]))?
    (?:\s*(?P<unit>%|％|bps?|basis\s+points?|percent(?:age)?|pct|days?|weeks?|months?|years?|hours?|USD|EUR|GBP|INR|JPY|x)(?![a-zA-Z0-9]))?
    """,
    re.VERBOSE | re.IGNORECASE,
)

_POS_OBLIGATION_RE = re.compile(
    r"\b(?:shall|must|is\s+required\s+to|are\s+required\s+to|obligated\s+to|"
    r"covenants?\s+to|will\s+deliver|required\s+to|mandatory)\b",
    re.IGNORECASE,
)
_NEG_OBLIGATION_RE = re.compile(
    r"\b(?:shall\s+not|must\s+not|need\s+not|not\s+required|no\s+obligation|"
    r"exempt(?:ed)?\s+from|waived|prohibited\s+from|may\s+not|is\s+not\s+obligated)\b",
    re.IGNORECASE,
)
_OBLIGATION_STOPWORDS = frozenset(
    {
        "shall",
        "must",
        "not",
        "need",
        "will",
        "may",
        "are",
        "is",
        "to",
        "be",
        "the",
        "and",
        "or",
        "for",
        "of",
        "in",
        "on",
        "by",
        "no",
        "required",
        "obligated",
        "obligation",
        "exempt",
        "exempted",
        "waived",
        "prohibited",
        "mandatory",
        "from",
        "under",
        "any",
        "all",
        "company",
        "borrower",
        "party",
    }
)

_ISO_DATE_RE = re.compile(r"\b(\d{4})[-/](\d{1,2})[-/](\d{1,2})\b")

_CONTEXTUAL_SYSTEM_PROMPT = """You assess candidate pairs of statements from the same document collection to identify genuine contradictions.

Rules:
1. Flag decision='conflict' ONLY when both statements clearly refer to the same entity, obligation/topic, and period yet make mutually inconsistent assertions.
2. Mark decision='compatible' if differences stem from different entities, periods, conditions, calculation bases (e.g. gross vs net), or unit conversions.
3. Mark decision='uncertain' whenever comparability cannot be determined reliably from the snippets.
4. Reference ONLY the exact pair_index values provided. Never invent fact IDs, values, documents, or pages."""


class ContradictionDetectionError(RuntimeError):
    """Raised when contradiction detection fails unrecoverably."""


class _ContextualPairJudgment(Contract):
    pair_index: int = Field(ge=0)
    decision: Literal["conflict", "compatible", "uncertain"]
    kind: Literal["numerical", "qualitative", "temporal", "condition"] = "qualitative"
    explanation: NonBlank


class _ContextualConflictBatchResponse(Contract):
    judgments: tuple[_ContextualPairJudgment, ...] = ()


def _norm_ws(text: str) -> str:
    return _WS_RE.sub(" ", text).strip()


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


def _norm_entity(raw: str | None) -> str | None:
    if raw is None or not raw.strip():
        return None
    cleaned = re.sub(r"[.,;:]+$", "", _norm_ws(raw).lower())
    return cleaned or None


def _norm_metric(raw: str | None) -> str | None:
    if raw is None or not raw.strip():
        return None
    cleaned = _norm_ws(raw).lower()
    return _METRIC_ALIASES.get(cleaned, cleaned)


def _norm_period(fact: FactRecord) -> str | None:
    raw = fact.period
    if raw is None or not raw.strip():
        match = _PERIOD_TEXT_RE.search(fact.evidence_text)
        raw = match.group(0) if match else None
    if raw is None or not raw.strip():
        return None
    collapsed = re.sub(r"[\s\-_/]+", "", raw.strip().lower())
    collapsed = collapsed.replace("fiscalyear", "fy").replace("financialyear", "fy")
    return collapsed or None


def _periods_compatible(a: FactRecord, b: FactRecord) -> tuple[bool, bool]:
    """Return (compatible, comparable_confirmed) for reporting periods."""
    per_a = _norm_period(a)
    per_b = _norm_period(b)
    if per_a is not None and per_b is not None:
        return (per_a == per_b), (per_a == per_b)
    # Missing period is unknown, never an implicit shared period.
    return True, False


def _norm_condition(raw: str | None) -> str:
    if raw is None or not raw.strip():
        return ""
    return _norm_ws(raw).lower()


def _extract_basis_profile(fact: FactRecord) -> dict[str, str]:
    haystack = " ".join(
        p for p in (fact.metric or "", fact.evidence_text, fact.raw_value, fact.condition or "") if p
    )
    profile: dict[str, str] = {}
    for group_name, patterns in _BASIS_GROUPS:
        matched_tags = sorted(tag for tag, rx in patterns.items() if rx.search(haystack))
        if matched_tags:
            profile[group_name] = "|".join(matched_tags)
    return profile


def _basis_compatible(a: FactRecord, b: FactRecord) -> bool:
    prof_a = _extract_basis_profile(a)
    prof_b = _extract_basis_profile(b)
    for group_name in set(prof_a) & set(prof_b):
        if prof_a[group_name] != prof_b[group_name]:
            return False
    return True


def _entities_compatible(a: FactRecord, b: FactRecord) -> tuple[bool, bool]:
    """Return (compatible, comparable_confirmed)."""
    ent_a = _norm_entity(a.entity)
    ent_b = _norm_entity(b.entity)
    if ent_a is not None and ent_b is not None:
        return (ent_a == ent_b), (ent_a == ent_b)
    if ent_a is None and ent_b is None:
        return True, False
    named = ent_a or ent_b
    other_ev = (b.evidence_text if ent_a is not None else a.evidence_text).lower()
    if named is not None and re.search(rf"\b{re.escape(named)}\b", _norm_ws(other_ev)):
        return True, True
    return True, False


def _canonical_unit_family(unit: str | None) -> tuple[str, Decimal] | None:
    if unit is None or not unit.strip():
        return None
    cleaned = _norm_ws(unit).lower()
    if cleaned in _UNIT_FAMILY_MAP:
        return _UNIT_FAMILY_MAP[cleaned]
    if cleaned in ("date", "period"):
        return None
    return (f"unit:{cleaned}", Decimal("1"))


def _extract_comparable_numeric(
    fact: FactRecord,
) -> tuple[str, tuple[Decimal, ...]] | None:
    """Return (unit_family, normalized_endpoints) for scalar or range numerical facts."""
    unit_info = _canonical_unit_family(fact.unit)
    # Parse normalized_value directly if Developer A / B already normalized it cleanly.
    if fact.normalized_value and unit_info is not None:
        family, factor = unit_info
        parts = fact.normalized_value.split("..") if ".." in fact.normalized_value else [fact.normalized_value]
        endpoints: list[Decimal] = []
        valid = True
        for p in parts:
            cleaned = re.sub(r"[,\s]", "", p.strip())
            try:
                val = (Decimal(cleaned) * factor).normalize()
            except InvalidOperation:
                valid = False
                break
            endpoints.append(val)
        if valid and endpoints:
            return family, tuple(endpoints)

    # Fall back to parsing raw_value cleanly with scale + unit extraction.
    m = _VALUE_RE.search(fact.raw_value)
    if m is None:
        return None
    try:
        base = Decimal(m.group("num").replace(",", ""))
    except InvalidOperation:
        return None
    if m.group("sign") in ("-", "−"):
        base = -base
    scale_raw = (m.group("scale") or "").strip().lower()
    if scale_raw and scale_raw in _SCALE_POWERS:
        base = base * (Decimal(10) ** _SCALE_POWERS[scale_raw])
    raw_unit = m.group("unit") or m.group("cur") or fact.unit
    parsed_unit_info = _canonical_unit_family(raw_unit)
    if parsed_unit_info is None:
        return None
    family, factor = parsed_unit_info
    return family, ((base * factor).normalize(),)


def _ranges_conflict(a_vals: tuple[Decimal, ...], b_vals: tuple[Decimal, ...]) -> bool:
    a_lo, a_hi = (min(a_vals), max(a_vals))
    b_lo, b_hi = (min(b_vals), max(b_vals))
    return a_hi < b_lo or b_hi < a_lo


def _extract_iso_date(fact: FactRecord) -> str | None:
    if _norm_ws(fact.unit or "").lower() != "date" and not fact.extraction_method.endswith("date_deadline"):
        return None
    candidate = fact.normalized_value or fact.raw_value
    m = _ISO_DATE_RE.search(candidate)
    if m is None:
        return None
    try:
        return date(int(m.group(1)), int(m.group(2)), int(m.group(3))).isoformat()
    except ValueError:
        return None


def _side_from_fact(fact: FactRecord) -> ContradictionSide:
    ver_status: Literal["verified", "unverified"] = (
        "verified" if fact.verification_status == "verified" else "unverified"
    )
    claim_parts: list[str] = []
    if fact.entity:
        claim_parts.append(fact.entity)
    if fact.metric:
        claim_parts.append(fact.metric)
    core = " ".join(claim_parts) if claim_parts else "Statement"
    claim_text = f"{core}: {fact.raw_value}"
    if fact.period:
        claim_text = f"{claim_text} ({fact.period})"
    return ContradictionSide(
        document_id=fact.document_id,
        page_number=fact.page_number,
        fact_id=fact.fact_id,
        claim=claim_text,
        evidence_text=fact.evidence_text,
        raw_value=fact.raw_value,
        normalized_value=fact.normalized_value,
        unit=fact.unit,
        period=fact.period,
        condition=fact.condition,
        verification_status=ver_status,
    )


def _deterministic_conflict_id(
    collection_id: str,
    kind: str,
    fact_a: FactRecord,
    fact_b: FactRecord,
) -> str:
    pair_ids = sorted([fact_a.fact_id, fact_b.fact_id])
    digest = uuid5(
        NAMESPACE_URL,
        json.dumps(["contradiction", collection_id, kind, pair_ids[0], pair_ids[1]], ensure_ascii=True),
    ).hex
    return f"con-{digest[:20]}"


def _conflict_status_and_severity(
    fact_a: FactRecord,
    fact_b: FactRecord,
    *,
    verified_severity: Literal["high", "medium", "low"] = "high",
    uncertain: bool = False,
) -> tuple[Literal["verified_conflict", "unverified_conflict", "uncertain"], Literal["high", "medium", "low"]]:
    if uncertain:
        return "uncertain", "low"
    both_verified = (
        fact_a.verification_status == "verified" and fact_b.verification_status == "verified"
    )
    if both_verified:
        return "verified_conflict", verified_severity
    return "unverified_conflict", ("medium" if verified_severity == "high" else "low")


def _ordered_pair(a: FactRecord, b: FactRecord) -> tuple[FactRecord, FactRecord]:
    key_a = (a.document_id, a.page_number, a.fact_id)
    key_b = (b.document_id, b.page_number, b.fact_id)
    return (a, b) if key_a <= key_b else (b, a)


def _obligation_polarity(fact: FactRecord) -> Literal["positive", "negative"] | None:
    text = f"{fact.raw_value} {fact.condition or ''} {fact.evidence_text}"
    has_neg = _NEG_OBLIGATION_RE.search(text) is not None
    has_pos = _POS_OBLIGATION_RE.search(text) is not None
    if has_neg:
        return "negative"
    if has_pos:
        return "positive"
    return None


def _subject_tokens(fact: FactRecord) -> set[str]:
    text = " ".join(p for p in (fact.metric or "", fact.raw_value, fact.evidence_text) if p)
    return {t for t in _WORD_RE.findall(text.lower()) if t not in _OBLIGATION_STOPWORDS}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _build_contradiction_item(
    *,
    collection_id: str,
    kind: Literal["numerical", "qualitative", "temporal", "condition"],
    topic: str,
    explanation: str,
    fact_a: FactRecord,
    fact_b: FactRecord,
    verified_severity: Literal["high", "medium", "low"] = "high",
    uncertain: bool = False,
) -> ContradictionItem:
    first, second = _ordered_pair(fact_a, fact_b)
    status, severity = _conflict_status_and_severity(
        first,
        second,
        verified_severity=verified_severity,
        uncertain=uncertain,
    )
    suffix = (
        ""
        if status == "verified_conflict"
        else " [Involves unverified fact(s); treat with lower confidence.]"
    )
    return ContradictionItem(
        contradiction_id=_deterministic_conflict_id(collection_id, kind, first, second),
        collection_id=collection_id,
        kind=kind,
        severity=severity,
        status=status,
        topic=topic,
        explanation=f"{explanation.strip()}{suffix}",
        side_a=_side_from_fact(first),
        side_b=_side_from_fact(second),
    )


def _fact_state_digest_entry(fact: FactRecord) -> str:
    """Return a deterministic canonical JSON representation of all contradiction-relevant fields."""
    payload = {
        "collection_id": fact.collection_id,
        "document_id": fact.document_id,
        "page_number": fact.page_number,
        "fact_id": fact.fact_id,
        "evidence_text": fact.evidence_text,
        "raw_value": fact.raw_value,
        "normalized_value": fact.normalized_value,
        "unit": fact.unit,
        "metric": fact.metric,
        "entity": fact.entity,
        "period": fact.period,
        "condition": fact.condition,
        "extraction_method": fact.extraction_method,
        "verification_status": fact.verification_status,
    }
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


async def detect_contradictions(
    reader: CollectionReader,
    store: IntelligenceStore,
    config: IntelligenceConfig | None = None,
    *,
    llm: OpenAIClient | None = None,
    document_id: str | None = None,
    force_rebuild: bool = False,
    pairs_per_batch: int = 8,
    max_chars_per_batch: int = 8000,
    max_candidate_pairs: int = 5000,
    include_uncertain: bool = False,
    skip_failed_llm_batches: bool = False,
    model: str | None = None,
    max_output_tokens: int = 1200,
    temperature: float | None = None,
) -> ContradictionReport:
    """Detect evidence-grounded contradictions across comparable facts within a collection."""
    collection_id = reader.collection_id
    if not isinstance(collection_id, str) or not collection_id.strip():
        raise ValueError("reader.collection_id must be a nonblank string")
    if document_id is not None and (not isinstance(document_id, str) or not document_id.strip()):
        raise ValueError("document_id must be nonblank when provided")
    if config is not None and store.config.core.processed_dir != config.core.processed_dir:
        raise ValueError("store and config must point to the same processed_dir")
    if type(pairs_per_batch) is not int or pairs_per_batch < 1:
        raise ValueError("pairs_per_batch must be a positive integer")
    if type(max_chars_per_batch) is not int or max_chars_per_batch < 300:
        raise ValueError("max_chars_per_batch must be an integer >= 300")
    if type(max_candidate_pairs) is not int or max_candidate_pairs < 1:
        raise ValueError("max_candidate_pairs must be a positive integer")

    corpus_fingerprint = compute_corpus_fingerprint(reader)

    # Stream merged facts once (excluding rejected facts cleanly, counting rejected for transparency).
    comparable_facts: list[FactRecord] = []
    seen_fact_ids: set[str] = set()
    seen_content_idx: dict[tuple[str, int, str, str], int] = {}
    rejected_count = 0
    state_entries: list[str] = []

    for fact in store.iter_merged_facts(reader, document_id=document_id, include_rejected=True):
        if fact.collection_id != collection_id:
            raise ValueError(
                f"Fact {fact.fact_id} belongs to {fact.collection_id!r}, expected {collection_id!r}"
            )
        state_entries.append(_fact_state_digest_entry(fact))
        if fact.verification_status == "rejected":
            rejected_count += 1
            continue
        if fact.fact_id in seen_fact_ids:
            continue
        seen_fact_ids.add(fact.fact_id)

        content_key = (
            fact.document_id,
            fact.page_number,
            _norm_ws(fact.evidence_text).lower(),
            _norm_ws(fact.raw_value).lower(),
        )
        prev_idx = seen_content_idx.get(content_key)
        if prev_idx is not None:
            if (
                comparable_facts[prev_idx].verification_status != "verified"
                and fact.verification_status == "verified"
            ):
                comparable_facts[prev_idx] = fact
            continue
        seen_content_idx[content_key] = len(comparable_facts)
        comparable_facts.append(fact)

    state_hasher = hashlib.sha256()
    for entry_json in sorted(state_entries):
        state_hasher.update(entry_json.encode("utf-8"))
        state_hasher.update(b"\n")
    fact_state_digest = state_hasher.hexdigest()

    if document_id is None and not force_rebuild:
        cached = store.get_contradictions(collection_id)
        if (
            cached is not None
            and cached.corpus_fingerprint == corpus_fingerprint
            and cached.fact_state_digest == fact_state_digest
        ):
            return cached

    warnings: list[str] = []
    if rejected_count:
        warnings.append(f"Excluded {rejected_count} rejected fact(s) from contradiction analysis.")

    if not comparable_facts:
        report = ContradictionReport(
            collection_id=collection_id,
            corpus_fingerprint=corpus_fingerprint,
            fact_state_digest=fact_state_digest,
            items=(),
            warnings=tuple(warnings),
            usage=None,
        )
        if document_id is None:
            store.save_contradictions(report)
        return report

    detected: list[ContradictionItem] = []
    seen_pairs: set[tuple[str, str]] = set()
    seen_semantic_signatures: set[tuple[str, str, str, str, str, str]] = set()
    candidate_pairs_evaluated = 0
    budget_exhausted = False

    def _consume_pair_budget() -> bool:
        nonlocal candidate_pairs_evaluated, budget_exhausted
        if candidate_pairs_evaluated >= max_candidate_pairs:
            budget_exhausted = True
            return False
        candidate_pairs_evaluated += 1
        return True

    def _try_add(item: ContradictionItem) -> None:
        fid_a = item.side_a.fact_id or item.side_a.document_id
        fid_b = item.side_b.fact_id or item.side_b.document_id
        pair_key = (min(fid_a, fid_b), max(fid_a, fid_b))
        if pair_key in seen_pairs:
            return
        sig = (
            item.kind,
            item.topic.lower(),
            item.side_a.document_id,
            _norm_ws(item.side_a.raw_value or item.side_a.evidence_text).lower(),
            item.side_b.document_id,
            _norm_ws(item.side_b.raw_value or item.side_b.evidence_text).lower(),
        )
        if sig in seen_semantic_signatures:
            return
        seen_pairs.add(pair_key)
        seen_semantic_signatures.add(sig)
        detected.append(item)

    # 1. Numerical & financial comparisons grouped deterministically by (metric, unit_family, period).
    numeric_buckets: dict[tuple[str, str, str], list[tuple[FactRecord, tuple[Decimal, ...]]]] = {}
    date_buckets: dict[tuple[str, str], list[tuple[FactRecord, str]]] = {}
    obligation_facts: list[FactRecord] = []

    for fact in comparable_facts:
        metric = _norm_metric(fact.metric)
        period_key = _norm_period(fact) or ""

        parsed_date = _extract_iso_date(fact)
        if parsed_date is not None and metric is not None:
            date_buckets.setdefault((metric, period_key), []).append((fact, parsed_date))
            continue

        parsed_num = _extract_comparable_numeric(fact)
        if parsed_num is not None and metric is not None:
            unit_family, endpoints = parsed_num
            numeric_buckets.setdefault((metric, unit_family, period_key), []).append((fact, endpoints))

        if (
            fact.extraction_method in ("llm_obligation", "llm_condition")
            or _obligation_polarity(fact) is not None
        ):
            obligation_facts.append(fact)

    # Compare distinct value representatives inside each numeric bucket to avoid O(N^2) blowups.
    for (metric, unit_family, _period_key), entries in numeric_buckets.items():
        if budget_exhausted:
            break
        if len(entries) < 2:
            continue
        by_value: dict[tuple[Decimal, ...], FactRecord] = {}
        for f, vals in entries:
            prev = by_value.get(vals)
            if prev is None or (prev.verification_status != "verified" and f.verification_status == "verified"):
                by_value[vals] = f
        if len(by_value) < 2:
            continue
        distinct_items = list(by_value.items())
        for i in range(len(distinct_items)):
            if budget_exhausted:
                break
            vals_a, fact_a = distinct_items[i]
            for j in range(i + 1, len(distinct_items)):
                if not _consume_pair_budget():
                    break
                vals_b, fact_b = distinct_items[j]
                if not _ranges_conflict(vals_a, vals_b):
                    continue
                if _norm_condition(fact_a.condition) != _norm_condition(fact_b.condition):
                    continue
                ent_ok, ent_confirmed = _entities_compatible(fact_a, fact_b)
                if not ent_ok:
                    continue
                per_ok, per_confirmed = _periods_compatible(fact_a, fact_b)
                if not per_ok:
                    continue
                if not _basis_compatible(fact_a, fact_b):
                    continue

                topic_label = f"{metric} ({fact_a.entity or fact_b.entity or unit_family})"
                explanation = (
                    f"Conflicting {metric} values reported: {fact_a.raw_value} "
                    f"({fact_a.document_id} p.{fact_a.page_number}) vs {fact_b.raw_value} "
                    f"({fact_b.document_id} p.{fact_b.page_number})."
                )
                _try_add(
                    _build_contradiction_item(
                        collection_id=collection_id,
                        kind="numerical",
                        topic=topic_label,
                        explanation=explanation,
                        fact_a=fact_a,
                        fact_b=fact_b,
                        verified_severity="high",
                        uncertain=(not ent_confirmed or not per_confirmed),
                    )
                )

    # 2. Temporal / deadline comparisons within same (metric, period).
    for (metric, _period_key), date_entries in date_buckets.items():
        if budget_exhausted:
            break
        if len(date_entries) < 2:
            continue
        by_date: dict[str, FactRecord] = {}
        for f, iso_d in date_entries:
            prev = by_date.get(iso_d)
            if prev is None or (prev.verification_status != "verified" and f.verification_status == "verified"):
                by_date[iso_d] = f
        if len(by_date) < 2:
            continue
        distinct_dates = list(by_date.items())
        for i in range(len(distinct_dates)):
            if budget_exhausted:
                break
            date_a, fact_a = distinct_dates[i]
            for j in range(i + 1, len(distinct_dates)):
                if not _consume_pair_budget():
                    break
                date_b, fact_b = distinct_dates[j]
                if date_a == date_b:
                    continue
                if _norm_condition(fact_a.condition) != _norm_condition(fact_b.condition):
                    continue
                ent_ok, ent_confirmed = _entities_compatible(fact_a, fact_b)
                if not ent_ok:
                    continue
                per_ok, per_confirmed = _periods_compatible(fact_a, fact_b)
                if not per_ok:
                    continue
                if not _basis_compatible(fact_a, fact_b):
                    continue
                explanation = (
                    f"Conflicting {metric} dates/deadlines: {fact_a.raw_value} ({date_a}, "
                    f"{fact_a.document_id} p.{fact_a.page_number}) vs {fact_b.raw_value} ({date_b}, "
                    f"{fact_b.document_id} p.{fact_b.page_number})."
                )
                _try_add(
                    _build_contradiction_item(
                        collection_id=collection_id,
                        kind="temporal",
                        topic=metric,
                        explanation=explanation,
                        fact_a=fact_a,
                        fact_b=fact_b,
                        verified_severity="high",
                        uncertain=(not ent_confirmed or not per_confirmed),
                    )
                )

    # 3. Deterministic obligation polarity checks + bounded contextual candidate collection for optional LLM.
    ambiguous_pairs: list[tuple[FactRecord, FactRecord]] = []
    seen_ambiguous_ids: set[tuple[str, str]] = set()
    # Group obligations by canonical entity so unrelated entities are not crossed.
    ob_by_entity: dict[str, list[FactRecord]] = {}
    for f in obligation_facts:
        ob_by_entity.setdefault(_norm_entity(f.entity) or "", []).append(f)

    for ob_group in ob_by_entity.values():
        if budget_exhausted:
            break
        if len(ob_group) < 2:
            continue
        tokens_cache = {f.fact_id: _subject_tokens(f) for f in ob_group}
        polarity_cache = {f.fact_id: _obligation_polarity(f) for f in ob_group}

        for i in range(len(ob_group)):
            if budget_exhausted:
                break
            fact_a = ob_group[i]
            for j in range(i + 1, len(ob_group)):
                if not _consume_pair_budget():
                    break
                fact_b = ob_group[j]
                per_ok, per_confirmed = _periods_compatible(fact_a, fact_b)
                if not per_ok:
                    continue
                ent_ok, ent_confirmed = _entities_compatible(fact_a, fact_b)
                if not ent_ok:
                    continue
                pair_id = (min(fact_a.fact_id, fact_b.fact_id), max(fact_a.fact_id, fact_b.fact_id))
                if pair_id in seen_pairs:
                    continue

                pol_a = polarity_cache[fact_a.fact_id]
                pol_b = polarity_cache[fact_b.fact_id]
                overlap = _jaccard(tokens_cache[fact_a.fact_id], tokens_cache[fact_b.fact_id])

                if pol_a is not None and pol_b is not None and pol_a != pol_b and overlap >= 0.45:
                    topic = fact_a.metric or fact_b.metric or "Contractual obligation"
                    explanation = (
                        f"Opposite obligation polarity detected between {fact_a.document_id} "
                        f"p.{fact_a.page_number} and {fact_b.document_id} p.{fact_b.page_number}."
                    )
                    _try_add(
                        _build_contradiction_item(
                            collection_id=collection_id,
                            kind="qualitative",
                            topic=topic,
                            explanation=explanation,
                            fact_a=fact_a,
                            fact_b=fact_b,
                            verified_severity="high",
                            uncertain=(not ent_confirmed or not per_confirmed),
                        )
                    )
                elif (
                    llm is not None
                    and fact_a.document_id != fact_b.document_id
                    and pair_id not in seen_ambiguous_ids
                    and (
                        (ent_confirmed and overlap >= 0.35)
                        or (
                            _norm_metric(fact_a.metric) is not None
                            and _norm_metric(fact_a.metric) == _norm_metric(fact_b.metric)
                            and overlap >= 0.35
                        )
                        or overlap >= 0.55
                    )
                ):
                    seen_ambiguous_ids.add(pair_id)
                    ambiguous_pairs.append((fact_a, fact_b))

    if budget_exhausted:
        warnings.append(
            f"Candidate-pair budget ({max_candidate_pairs}) reached; contradiction analysis may be incomplete."
        )

    # 4. Optional bounded LLM evaluation ONLY for ambiguous cross-document obligation/condition pairs.
    total_usage: TokenUsage | None = None
    if llm is not None and ambiguous_pairs:
        idx_cursor = 0
        while idx_cursor < len(ambiguous_pairs):
            batch_pairs: list[tuple[FactRecord, FactRecord]] = []
            lines: list[str] = [
                "Evaluate each numbered candidate pair for genuine contradiction within this collection."
            ]
            cur_chars = len(lines[0])
            while idx_cursor < len(ambiguous_pairs) and len(batch_pairs) < pairs_per_batch:
                fa, fb = ambiguous_pairs[idx_cursor]
                entry = (
                    f"\nPAIR {len(batch_pairs)}:\n"
                    f"  A ({fa.fact_id}, {fa.document_id} p.{fa.page_number}, {fa.verification_status}): "
                    f"value={fa.raw_value!r} | cond={fa.condition!r} | evidence={fa.evidence_text!r}\n"
                    f"  B ({fb.fact_id}, {fb.document_id} p.{fb.page_number}, {fb.verification_status}): "
                    f"value={fb.raw_value!r} | cond={fb.condition!r} | evidence={fb.evidence_text!r}"
                )
                if batch_pairs and cur_chars + len(entry) > max_chars_per_batch:
                    break
                lines.append(entry)
                cur_chars += len(entry)
                batch_pairs.append((fa, fb))
                idx_cursor += 1

            prompt = "\n".join(lines)
            try:
                res = await llm.generate(
                    system_prompt=_CONTEXTUAL_SYSTEM_PROMPT,
                    user_prompt=prompt,
                    model=model,
                    temperature=temperature,
                    max_output_tokens=max_output_tokens,
                    response_schema=_ContextualConflictBatchResponse,
                    collection_id=collection_id,
                    operation="contradiction_detection",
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
                if not skip_failed_llm_batches:
                    raise ContradictionDetectionError(
                        f"Contextual contradiction analysis failed for {collection_id!r}: "
                        f"{type(exc).__name__}: {exc}"
                    ) from exc
                warnings.append(
                    f"Skipped contextual contradiction batch due to LLM error ({type(exc).__name__}); deterministic findings retained."
                )
                continue

            total_usage = _merge_usage(total_usage, res.usage)
            payload = res.parsed
            if not isinstance(payload, _ContextualConflictBatchResponse):
                payload = _ContextualConflictBatchResponse.model_validate(payload)

            for judgment in payload.judgments:
                if not (0 <= judgment.pair_index < len(batch_pairs)):
                    continue
                if judgment.decision == "compatible":
                    continue
                if judgment.decision == "uncertain" and not include_uncertain:
                    continue
                fa, fb = batch_pairs[judgment.pair_index]
                topic = fa.metric or fb.metric or "Contextual contractual commitment"
                _try_add(
                    _build_contradiction_item(
                        collection_id=collection_id,
                        kind=judgment.kind,
                        topic=topic,
                        explanation=judgment.explanation,
                        fact_a=fa,
                        fact_b=fb,
                        verified_severity="high" if judgment.decision == "conflict" else "low",
                        uncertain=(judgment.decision == "uncertain"),
                    )
                )

    ordered_items = tuple(
        sorted(
            detected,
            key=lambda item: (
                item.kind,
                item.status,
                item.topic.lower(),
                item.side_a.document_id,
                item.side_a.page_number,
                item.side_b.document_id,
                item.side_b.page_number,
                item.contradiction_id,
            ),
        )
    )
    report = ContradictionReport(
        collection_id=collection_id,
        corpus_fingerprint=corpus_fingerprint,
        fact_state_digest=fact_state_digest,
        items=ordered_items,
        warnings=tuple(dict.fromkeys(warnings)),
        usage=total_usage,
    )
    if document_id is None:
        store.save_contradictions(report)
    return report
