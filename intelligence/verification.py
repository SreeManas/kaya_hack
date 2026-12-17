"""Conservative deterministic fact grounding and evidence verification."""

from __future__ import annotations

import logging
import re
from collections import OrderedDict
from collections.abc import Sequence
from datetime import date
from decimal import Decimal, InvalidOperation
from typing import Literal

from core.models import Contract, Count, FactRecord, NonBlank, PageRecord, TableRecord
from intelligence.config import IntelligenceConfig
from intelligence.fact_extraction import ContextualFactResult, extract_contextual_facts
from intelligence.llm_client import OpenAIClient
from intelligence.schemas import VerificationOutcome
from intelligence.store import IntelligenceStore, compute_page_hash
from repository.contracts import CollectionReader

logger = logging.getLogger(__name__)

VerificationStatus = Literal["verified", "rejected", "unverified"]

_WS_RE = re.compile(r"\s+")
_WORD_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")
_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "that",
        "with",
        "from",
        "this",
        "were",
        "was",
        "are",
        "has",
        "have",
        "had",
        "shall",
        "will",
        "must",
        "may",
        "not",
        "per",
        "any",
        "all",
        "under",
        "into",
        "upon",
        "than",
        "its",
        "our",
    }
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

_UNIT_CANONICAL: dict[str, str] = {
    "$": "USD",
    "us$": "USD",
    "usd": "USD",
    "dollar": "USD",
    "dollars": "USD",
    "€": "EUR",
    "eur": "EUR",
    "euro": "EUR",
    "euros": "EUR",
    "£": "GBP",
    "gbp": "GBP",
    "₹": "INR",
    "rs": "INR",
    "rs.": "INR",
    "inr": "INR",
    "rupee": "INR",
    "rupees": "INR",
    "¥": "JPY",
    "jpy": "JPY",
    "%": "%",
    "％": "%",
    "pct": "%",
    "percent": "%",
    "percentage": "%",
    "per cent": "%",
    "bps": "bps",
    "bp": "bps",
    "basis point": "bps",
    "basis points": "bps",
    "pp": "pp",
    "percent point": "pp",
    "percent points": "pp",
    "percentage point": "pp",
    "percentage points": "pp",
    "day": "days",
    "days": "days",
    "business day": "days",
    "business days": "days",
    "calendar day": "days",
    "calendar days": "days",
    "working day": "days",
    "working days": "days",
    "week": "weeks",
    "weeks": "weeks",
    "month": "months",
    "months": "months",
    "year": "years",
    "years": "years",
    "hour": "hours",
    "hours": "hours",
    "minute": "minutes",
    "minutes": "minutes",
    "second": "seconds",
    "seconds": "seconds",
    "mw": "MW",
    "mwh": "MWh",
    "kw": "kW",
    "kwh": "kWh",
    "km": "km",
    "kg": "kg",
    "tonne": "tonnes",
    "tonnes": "tonnes",
    "x": "x",
}

_CURRENCY_EXPR = r"(?:US\$|Rs\.?|INR|USD|EUR|GBP|JPY|[₹$€£¥])"
_SCALE_EXPR = (
    r"(?:trillions?|billions?|millions?|thousands?|crores?|lakhs?|"
    r"tn|bn|mn|mm|cr|[kKmMbBtT])"
)
_UNIT_EXPR = (
    r"(?:percentage\s+points?|percent\s+points?|basis\s+points?|bps?|pp|"
    r"per\s*cent(?:age)?|percent|pct|[%％]|"
    r"MWh|kWh|MW|kW|km|kg|tonnes?|"
    r"(?:(?:business|working|calendar)\s+)?(?:hours?|days?|weeks?|months?|years?|minutes?|seconds?)|"
    r"USD|EUR|GBP|INR|JPY|Rs\.?|[₹$€£¥])"
)

_NUM_EXPR_RE = re.compile(
    rf"""
    (?P<open>\()?\s*
    (?P<sign>[+−-])?\s*
    (?:(?P<cur>{_CURRENCY_EXPR})\s*)?
    (?P<num>\d[\d,\s]*(?:\.\d+)?|\.\d+)
    (?:\s*(?P<scale>{_SCALE_EXPR})(?![a-zA-Z]))?
    (?:\s*(?P<unit>{_UNIT_EXPR})(?![a-zA-Z0-9]))?
    (?P<close>\))?
    """,
    re.VERBOSE | re.IGNORECASE,
)

_EXPLICIT_UNIT_RE = re.compile(
    rf"(?<!\w)({_UNIT_EXPR})(?!\w)|([%％₹$€£¥])|(?<=\d)\s*(x)(?![a-zA-Z0-9])",
    re.IGNORECASE,
)

_ISO_DATE_RE = re.compile(r"\b(\d{4})[-/](\d{1,2})[-/](\d{1,2})\b")
_SLASH_DATE_RE = re.compile(r"\b(\d{1,2})[-/](\d{1,2})[-/](\d{4})\b")
_MONTH_MAP: dict[str, int] = {
    "jan": 1,
    "january": 1,
    "feb": 2,
    "february": 2,
    "mar": 3,
    "march": 3,
    "apr": 4,
    "april": 4,
    "may": 5,
    "jun": 6,
    "june": 6,
    "jul": 7,
    "july": 7,
    "aug": 8,
    "august": 8,
    "sep": 9,
    "sept": 9,
    "september": 9,
    "oct": 10,
    "october": 10,
    "nov": 11,
    "november": 11,
    "dec": 12,
    "december": 12,
}
_TEXT_DATE_DMY_RE = re.compile(
    r"\b(\d{1,2})(?:st|nd|rd|th)?[\s-]+(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|"
    r"jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|"
    r"dec(?:ember)?)\.?,?[\s-]+((?:19|20|21)\d{2})\b",
    re.IGNORECASE,
)
_TEXT_DATE_MDY_RE = re.compile(
    r"\b(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
    r"aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
    r"\.?\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+((?:19|20|21)\d{2})\b",
    re.IGNORECASE,
)


class VerificationBatchResult(Contract):
    """Aggregate summary and persisted outcomes for collection fact verification."""

    collection_id: NonBlank
    facts_evaluated: Count
    verified_count: Count
    rejected_count: Count
    unverified_count: Count
    stale_invalidated_count: Count
    persisted_count: Count
    warnings: tuple[NonBlank, ...] = ()
    outcomes: tuple[VerificationOutcome, ...] = ()


def _norm_ws(text: str) -> str:
    return _WS_RE.sub(" ", text).strip()


_PHRASE_PART_RE = re.compile(r"[a-z0-9]+")
_CLAUSE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\s*;\s*|\n+\s*[-*•]\s+")


def _phrase_in_text(phrase: str, target: str) -> bool:
    """Return True if phrase matches target by normalized substring or punctuation-tolerant boundary."""
    p_norm = _norm_ws(phrase).lower()
    t_norm = _norm_ws(target).lower()
    if not p_norm or not t_norm:
        return False
    if p_norm in t_norm:
        return True
    parts = _PHRASE_PART_RE.findall(p_norm)
    if not parts:
        return False
    pattern = r"(?<![a-z0-9])" + r"[\s.,'&/$€£¥%()\-–—]*".join(re.escape(part) for part in parts) + r"(?![a-z0-9])"
    return re.search(pattern, t_norm) is not None


def _split_evidence_clauses(text: str) -> list[str]:
    parts = [part.strip() for part in _CLAUSE_SPLIT_RE.split(text.strip()) if part.strip()]
    return parts if parts else [text.strip()]


def _associate_attribute(
    *,
    label: str,
    value: str,
    ev_raw: str,
    combined_text: str,
    ev_clauses: Sequence[str],
    claimed_nums: set[Decimal],
    is_partial_page: bool,
) -> tuple[VerificationStatus, str] | None:
    """Verify an entity, period, or condition attribute against exact evidence_text first."""
    in_evidence = _phrase_in_text(value, ev_raw)
    if in_evidence:
        if len(ev_clauses) > 1 and claimed_nums:
            co_located = any(
                _phrase_in_text(value, clause)
                and claimed_nums.issubset({v for v, _, _ in _parse_decimal_candidates(clause)})
                for clause in ev_clauses
            )
            if not co_located:
                return (
                    "unverified",
                    f"Claimed {label} {value!r} and numerical value appear in separate sentences of evidence_text; association cannot be verified.",
                )
        return None

    # Prefer evidence_text grounding: if present on page but not in quote, keep unverified.
    if _phrase_in_text(value, combined_text):
        return (
            "unverified",
            f"Claimed {label} {value!r} appears on source page but not within evidence_text; keeping unverified.",
        )

    if is_partial_page or _token_overlap_ratio(value, combined_text) >= 0.70:
        return (
            "unverified",
            f"Claimed {label} {value!r} could not be confirmed within evidence_text; keeping unverified.",
        )

    return (
        "rejected",
        f"Claimed {label} {value!r} does not appear on source page.",
    )


def _canonical_unit(raw: str | None) -> str | None:
    if raw is None or not raw.strip():
        return None
    cleaned = _norm_ws(raw).lower()
    if cleaned in _UNIT_CANONICAL:
        return _UNIT_CANONICAL[cleaned]
    return cleaned


_RANGE_SHARED_SCALE_RE = re.compile(
    rf"\b(?P<first>\d[\d,]*(?:\.\d+)?)\s*(?:to|through|[-–—]|and)\s*"
    rf"\d[\d,]*(?:\.\d+)?\s*(?P<scale>thousands?|millions?|billions?|trillions?|crores?|lakhs?|mn|bn|tn)\b",
    re.IGNORECASE,
)


def _parse_decimal_candidates(text: str) -> list[tuple[Decimal, str | None, bool]]:
    """Extract (decimal_value, canonical_unit, had_scale) tuples from text."""
    results: list[tuple[Decimal, str | None, bool]] = []
    for m in _NUM_EXPR_RE.finditer(text):
        raw_num = re.sub(r"[,\s]", "", m.group("num"))
        try:
            base = Decimal(raw_num)
        except InvalidOperation:
            continue
        is_neg = bool(
            (m.group("sign") in ("-", "−"))
            or (m.group("open") and m.group("close") and m.group("cur") is not None)
        )
        if is_neg:
            base = -base

        scale_raw = (m.group("scale") or "").strip().lower()
        unit_raw = m.group("unit") or m.group("cur")
        # Distinguish trailing "M" as millions only when paired with a currency or explicit unitless scale.
        had_scale = False
        scaled = base
        if scale_raw:
            power = _SCALE_POWERS.get(scale_raw)
            if power is not None and (
                len(scale_raw) > 1 or m.group("cur") is not None or scale_raw in ("k", "m", "b", "t")
            ):
                scaled = base * (Decimal(10) ** power)
                had_scale = True

        canon_unit = _canonical_unit(unit_raw)
        if had_scale:
            results.append((scaled.normalize(), canon_unit, True))
        else:
            results.append((base.normalize(), canon_unit, False))

    for rm in _RANGE_SHARED_SCALE_RE.finditer(text):
        try:
            first_base = Decimal(rm.group("first").replace(",", ""))
        except InvalidOperation:
            continue
        power = _SCALE_POWERS.get(rm.group("scale").strip().lower())
        if power is not None:
            results.append(((first_base * (Decimal(10) ** power)).normalize(), None, True))
    return results


def _extract_explicit_units(text: str) -> set[str]:
    units: set[str] = set()
    for m in _EXPLICIT_UNIT_RE.finditer(text):
        raw = m.group(1) or m.group(2) or m.group(3)
        canon = _canonical_unit(raw)
        if canon is not None:
            units.add(canon)
    return units


def _extract_dates(text: str) -> set[str]:
    found: set[str] = set()
    for m in _ISO_DATE_RE.finditer(text):
        try:
            found.add(date(int(m.group(1)), int(m.group(2)), int(m.group(3))).isoformat())
        except ValueError:
            pass
    for m in _SLASH_DATE_RE.finditer(text):
        a, b, yr = int(m.group(1)), int(m.group(2)), int(m.group(3))
        for mo, dy in ((a, b), (b, a)):
            try:
                found.add(date(yr, mo, dy).isoformat())
            except ValueError:
                pass
    for m in _TEXT_DATE_DMY_RE.finditer(text):
        month = _MONTH_MAP.get(m.group(2).lower().rstrip("."))
        if month is not None:
            try:
                found.add(date(int(m.group(3)), month, int(m.group(1))).isoformat())
            except ValueError:
                pass
    for m in _TEXT_DATE_MDY_RE.finditer(text):
        month = _MONTH_MAP.get(m.group(1).lower().rstrip("."))
        if month is not None:
            try:
                found.add(date(int(m.group(3)), month, int(m.group(2))).isoformat())
            except ValueError:
                pass
    return found


def _table_rows_strings(tables: Sequence[TableRecord]) -> list[str]:
    rows: list[str] = []
    for tbl in tables:
        for row in tbl.rows:
            rows.append(" | ".join((cell or "").strip() for cell in row))
    return rows


def _table_headers_text(tables: Sequence[TableRecord]) -> str:
    parts: list[str] = []
    for tbl in tables:
        for row in tbl.rows[:2]:
            parts.append(" ".join((cell or "").strip() for cell in row if cell))
    return " ".join(parts)


def _table_header_scales(tables: Sequence[TableRecord]) -> set[int]:
    header_txt = _table_headers_text(tables).lower()
    powers: set[int] = set()
    for word, pwr in _SCALE_POWERS.items():
        if len(word) >= 4 and re.search(rf"\b{re.escape(word)}\b", header_txt):
            powers.add(pwr)
    return powers


def _token_overlap_ratio(query_text: str, haystack_text: str) -> float:
    q_tokens = {tok for tok in _WORD_TOKEN_RE.findall(query_text.lower()) if tok not in _STOPWORDS}
    if not q_tokens:
        q_tokens = set(_WORD_TOKEN_RE.findall(query_text.lower()))
    if not q_tokens:
        return 0.0
    h_tokens = set(_WORD_TOKEN_RE.findall(haystack_text.lower()))
    matched = sum(1 for tok in q_tokens if tok in h_tokens)
    return matched / len(q_tokens)


def _parse_normalized_range(value: str) -> list[Decimal] | None:
    parts = value.split("..") if ".." in value else [value]
    decimals: list[Decimal] = []
    for p in parts:
        cleaned = re.sub(r"[,\s]", "", p.strip())
        try:
            decimals.append(Decimal(cleaned).normalize())
        except InvalidOperation:
            return None
    return decimals


def verify_fact_record(
    fact: FactRecord,
    page: PageRecord | None,
    *,
    tables: Sequence[TableRecord] = (),
    is_partial_page: bool = False,
) -> tuple[VerificationStatus, str]:
    """Deterministically verify one FactRecord against its exact original PageRecord.

    Verification stays strictly conservative:
    - Missing or failed pages remain ``unverified``.
    - Fabricated or numerically/unit-contradicted claims on processed pages are ``rejected``.
    - Paraphrased or ambiguous evidence without clear contradiction remains ``unverified``.
    """
    if page is None:
        return (
            "unverified",
            f"Source page ({fact.document_id}, p.{fact.page_number}) is missing; keeping unverified.",
        )
    if (page.collection_id, page.document_id, page.page_number) != (
        fact.collection_id,
        fact.document_id,
        fact.page_number,
    ):
        return ("rejected", "Fact coordinates do not match source PageRecord coordinates.")
    if page.status != "processed":
        return (
            "unverified",
            f"Source page ({fact.document_id}, p.{fact.page_number}) has status {page.status!r}; keeping unverified.",
        )

    ev_raw = fact.evidence_text.strip()
    ev_norm = _norm_ws(ev_raw).lower()
    page_norm = _norm_ws(page.text).lower()
    table_rows = _table_rows_strings(tables)
    table_rows_norm = [_norm_ws(r).lower() for r in table_rows]

    grounded_direct = (
        ev_raw in page.text
        or (ev_norm in page_norm if ev_norm else False)
        or any(ev_norm in r for r in table_rows_norm)
    )

    if not grounded_direct:
        combined_text = f"{page.text}\n" + "\n".join(table_rows)
        if not combined_text.strip():
            return (
                "rejected",
                "Processed source page is blank; claimed evidence text is fabricated.",
            )
        if is_partial_page:
            return (
                "unverified",
                "Evidence quote could not be matched verbatim on partially extracted page; keeping unverified.",
            )
        overlap = _token_overlap_ratio(ev_raw, combined_text)
        if overlap >= 0.70:
            # Verify any claimed numbers/dates are not contradicted on the page before treating as paraphrase.
            page_nums = {v for v, _, _ in _parse_decimal_candidates(combined_text)}
            claimed_nums = {v for v, _, _ in _parse_decimal_candidates(fact.raw_value)}
            if fact.normalized_value and _canonical_unit(fact.unit) not in ("date", "period"):
                norm_vals = _parse_normalized_range(fact.normalized_value)
                if norm_vals is not None:
                    claimed_nums.update(norm_vals)
            if claimed_nums and not claimed_nums.issubset(page_nums):
                return (
                    "rejected",
                    f"Evidence quote could not be matched verbatim and claimed value {fact.raw_value!r} is absent from source page.",
                )
            return (
                "unverified",
                "Evidence text appears paraphrased rather than verbatim on page; keeping unverified.",
            )
        return (
            "rejected",
            "Claimed evidence_text could not be grounded in the processed source page.",
        )

    # Check entity, period, and condition association cleanly within evidence_text first.
    combined_text = f"{page.text}\n" + "\n".join(table_rows)
    ev_clauses = _split_evidence_clauses(ev_raw)
    claimed_assoc_nums = {v for v, _, _ in _parse_decimal_candidates(fact.raw_value)}
    if fact.normalized_value and _canonical_unit(fact.unit) not in ("date", "period"):
        parsed_norm = _parse_normalized_range(fact.normalized_value)
        if parsed_norm is not None:
            claimed_assoc_nums.update(parsed_norm)

    if fact.entity is not None:
        assoc_res = _associate_attribute(
            label="entity",
            value=fact.entity,
            ev_raw=ev_raw,
            combined_text=combined_text,
            ev_clauses=ev_clauses,
            claimed_nums=claimed_assoc_nums,
            is_partial_page=is_partial_page,
        )
        if assoc_res is not None:
            return assoc_res

    if fact.period is not None:
        assoc_res = _associate_attribute(
            label="period",
            value=fact.period,
            ev_raw=ev_raw,
            combined_text=combined_text,
            ev_clauses=ev_clauses,
            claimed_nums=claimed_assoc_nums,
            is_partial_page=is_partial_page,
        )
        if assoc_res is not None:
            return assoc_res

    if fact.condition is not None:
        cond_res = _associate_attribute(
            label="condition",
            value=fact.condition,
            ev_raw=ev_raw,
            combined_text=combined_text,
            ev_clauses=ev_clauses,
            claimed_nums=claimed_assoc_nums,
            is_partial_page=is_partial_page,
        )
        if cond_res is not None:
            return cond_res

    # Validate dates when unit indicates date or value is ISO date.
    ev_dates = _extract_dates(ev_raw)
    fact_unit_canon = _canonical_unit(fact.unit)

    if fact_unit_canon == "date":
        if fact.normalized_value:
            expected_dates = [d.strip() for d in fact.normalized_value.split("..") if d.strip()]
            if not ev_dates:
                return ("rejected", "Date normalized_value has no parseable date in evidence_text.")
            if any(ed not in ev_dates for ed in expected_dates):
                return (
                    "rejected",
                    f"Normalized date {fact.normalized_value!r} mismatches date(s) {sorted(ev_dates)!r} in evidence.",
                )
        else:
            raw_dates = _extract_dates(fact.raw_value)
            if not raw_dates or not raw_dates.issubset(ev_dates):
                return ("rejected", "Date raw_value does not match dates in evidence_text.")
        return ("verified", "Evidence text and date verified against processed source page.")

    # Validate numerical values and units against grounded evidence_text (plus optional table headers).
    ev_nums = _parse_decimal_candidates(ev_raw)
    table_scales = _table_header_scales(tables)
    ev_decimal_pool: set[Decimal] = {val for val, _, _ in ev_nums}
    for val, _, had_scale in ev_nums:
        if not had_scale:
            for pwr in table_scales:
                ev_decimal_pool.add((val * (Decimal(10) ** pwr)).normalize())

    raw_norm = _norm_ws(fact.raw_value).lower()
    raw_nums = _parse_decimal_candidates(fact.raw_value)
    if raw_nums:
        if not ev_decimal_pool:
            return (
                "rejected",
                f"Claimed numeric value {fact.raw_value!r} has no numbers in evidence_text.",
            )
        for r_val, _, _ in raw_nums:
            if r_val not in ev_decimal_pool:
                return (
                    "rejected",
                    f"Numeric value {fact.raw_value!r} conflicts with numbers in evidence_text.",
                )
    elif raw_norm not in ev_norm:
        raw_overlap = _token_overlap_ratio(fact.raw_value, ev_raw)
        if raw_overlap < 0.60:
            return (
                "unverified",
                "Qualitative raw_value cannot be matched reliably to verbatim evidence_text.",
            )

    if fact.normalized_value is not None and fact_unit_canon != "period":
        norm_range = _parse_normalized_range(fact.normalized_value)
        if norm_range is not None:
            if not ev_decimal_pool:
                return (
                    "rejected",
                    f"Normalized numerical value {fact.normalized_value!r} has no numbers in evidence_text.",
                )
            for nv in norm_range:
                if nv not in ev_decimal_pool:
                    return (
                        "rejected",
                        f"Normalized numerical value {fact.normalized_value!r} mismatches evidence_text.",
                    )

    if fact_unit_canon is not None and fact_unit_canon not in ("period", "year"):
        ev_units = _extract_explicit_units(ev_raw)
        tbl_units = _extract_explicit_units(_table_headers_text(tables))
        if ev_units:
            if fact_unit_canon not in ev_units and fact_unit_canon not in tbl_units:
                return (
                    "rejected",
                    f"Claimed unit {fact.unit!r} conflicts with evidence unit(s) {sorted(ev_units)!r}.",
                )
        elif fact_unit_canon not in tbl_units:
            return (
                "unverified",
                f"Claimed unit {fact.unit!r} is not explicitly confirmed in evidence_text or table headers.",
            )

    return ("verified", "Evidence text, value, and unit verified against processed source page.")


class _PageVerificationCache:
    """Bounded LRU cache for PageRecord and TableRecord verification inputs."""

    def __init__(self, reader: CollectionReader, *, max_entries: int = 256) -> None:
        self._reader = reader
        self._max_entries = max(1, max_entries)
        self._page_cache: OrderedDict[tuple[str, int], tuple[PageRecord | None, str | None]] = OrderedDict()
        self._tables_by_doc: OrderedDict[str, dict[int, list[TableRecord]]] = OrderedDict()

    def get_page_and_tables(
        self,
        document_id: str,
        page_number: int,
    ) -> tuple[PageRecord | None, str | None, tuple[TableRecord, ...]]:
        key = (document_id, page_number)
        if key in self._page_cache:
            self._page_cache.move_to_end(key)
            page, page_hash = self._page_cache[key]
        else:
            try:
                page = self._reader.get_page(document_id, page_number)
            except KeyError:
                page = None
                page_hash = None
            else:
                if page.collection_id != self._reader.collection_id:
                    raise ValueError(
                        f"Page {(document_id, page_number)} belongs to {page.collection_id!r}, "
                        f"expected {self._reader.collection_id!r}"
                    )
                page_hash = compute_page_hash(page.text) if page.status == "processed" else None
            self._page_cache[key] = (page, page_hash)
            if len(self._page_cache) > self._max_entries:
                self._page_cache.popitem(last=False)

        if document_id not in self._tables_by_doc:
            per_page: dict[int, list[TableRecord]] = {}
            for tbl in self._reader.iter_tables(document_id=document_id):
                if tbl.collection_id != self._reader.collection_id:
                    raise ValueError(
                        f"Table {tbl.table_id} belongs to {tbl.collection_id!r}, "
                        f"expected {self._reader.collection_id!r}"
                    )
                per_page.setdefault(tbl.page_number, []).append(tbl)
            self._tables_by_doc[document_id] = per_page
            if len(self._tables_by_doc) > 32:
                self._tables_by_doc.popitem(last=False)
        else:
            self._tables_by_doc.move_to_end(document_id)

        tables = tuple(self._tables_by_doc[document_id].get(page_number, ()))
        return page, page_hash, tables


def verify_collection_facts(
    reader: CollectionReader,
    store: IntelligenceStore,
    config: IntelligenceConfig | None = None,
    *,
    document_id: str | None = None,
    include_llm_facts: bool = True,
    include_deterministic_facts: bool = True,
    force_reverify: bool = False,
) -> VerificationBatchResult:
    """Deterministically verify extracted facts against source pages and persist outcomes."""
    collection_id = reader.collection_id
    if not isinstance(collection_id, str) or not collection_id.strip():
        raise ValueError("reader.collection_id must be a nonblank string")
    if document_id is not None and (not isinstance(document_id, str) or not document_id.strip()):
        raise ValueError("document_id must be nonblank when provided")
    if config is not None and store.config.core.processed_dir != config.core.processed_dir:
        raise ValueError("store and config must point to the same processed_dir")

    stale_report = store.find_stale_facts(reader, document_id=document_id)
    stale_ver_ids = set(stale_report.stale_verification_fact_ids)
    stale_llm_ids = set(stale_report.stale_llm_fact_ids)
    existing_verifications = store.get_verifications(collection_id)

    partial_pages: set[tuple[str, int]] = set()
    for err in reader.iter_errors():
        if err.collection_id != collection_id:
            raise ValueError(
                f"ProcessingError {err.error_id} belongs to {err.collection_id!r}, expected {collection_id!r}"
            )
        if err.document_id is not None and err.page_number is not None and err.stage != "ingestion":
            partial_pages.add((err.document_id, err.page_number))

    cache = _PageVerificationCache(reader)
    warnings: list[str] = []
    if stale_llm_ids:
        warnings.append(
            f"Excluded {len(stale_llm_ids)} stale or unhashed LLM fact(s) pending re-extraction."
        )

    evaluated = 0
    verified_count = 0
    rejected_count = 0
    unverified_count = 0
    stale_invalidated_count = 0
    all_outcomes: list[VerificationOutcome] = []
    to_persist: list[VerificationOutcome] = []
    seen_fact_ids: set[str] = set()

    def _evaluate_fact(fact: FactRecord) -> None:
        nonlocal evaluated, verified_count, rejected_count, unverified_count, stale_invalidated_count
        if fact.collection_id != collection_id:
            raise ValueError(
                f"Fact {fact.fact_id} belongs to {fact.collection_id!r}, expected {collection_id!r}"
            )
        if fact.fact_id in seen_fact_ids:
            return
        seen_fact_ids.add(fact.fact_id)
        evaluated += 1

        prior = existing_verifications.get(fact.fact_id)
        is_stale_prior = prior is not None and fact.fact_id in stale_ver_ids
        if is_stale_prior:
            stale_invalidated_count += 1

        page, page_hash, tables = cache.get_page_and_tables(fact.document_id, fact.page_number)

        # Reuse valid non-stale cached verification unless force_reverify is requested.
        if (
            not force_reverify
            and prior is not None
            and not is_stale_prior
            and page_hash is not None
            and prior.page_hash == page_hash
        ):
            all_outcomes.append(prior)
            if prior.status == "verified":
                verified_count += 1
            elif prior.status == "rejected":
                rejected_count += 1
            else:
                unverified_count += 1
            return

        is_partial = (fact.document_id, fact.page_number) in partial_pages or (
            page is not None
            and page.extraction_method is not None
            and "partial" in page.extraction_method.lower()
        )
        status, rationale = verify_fact_record(
            fact,
            page,
            tables=tables,
            is_partial_page=is_partial,
        )

        if status == "verified":
            verified_count += 1
        elif status == "rejected":
            rejected_count += 1
        else:
            unverified_count += 1

        if page_hash is None:
            warnings.append(
                f"Fact {fact.fact_id} on ({fact.document_id}, p.{fact.page_number}) kept unverified due to missing/failed source page."
            )
            return

        outcome = VerificationOutcome(
            collection_id=collection_id,
            document_id=fact.document_id,
            page_number=fact.page_number,
            fact_id=fact.fact_id,
            status=status,
            method="deterministic_check",
            rationale=rationale,
            page_hash=page_hash,
        )
        all_outcomes.append(outcome)
        to_persist.append(outcome)

    if include_deterministic_facts:
        for det_fact in reader.iter_facts(document_id=document_id):
            _evaluate_fact(det_fact)

    if include_llm_facts:
        for llm_fact in store.iter_llm_facts(collection_id, document_id=document_id):
            if llm_fact.fact_id in stale_llm_ids:
                continue
            _evaluate_fact(llm_fact)

    if to_persist:
        store.save_verifications(collection_id, to_persist)

    # Deduplicate repetitive warnings cleanly while preserving order.
    dedup_warnings = tuple(dict.fromkeys(warnings))
    return VerificationBatchResult(
        collection_id=collection_id,
        facts_evaluated=evaluated,
        verified_count=verified_count,
        rejected_count=rejected_count,
        unverified_count=unverified_count,
        stale_invalidated_count=stale_invalidated_count,
        persisted_count=len(to_persist),
        warnings=dedup_warnings,
        outcomes=tuple(all_outcomes),
    )


async def extract_and_verify_facts(
    reader: CollectionReader,
    llm: OpenAIClient,
    store: IntelligenceStore,
    config: IntelligenceConfig,
    *,
    document_id: str | None = None,
    force_rebuild: bool = False,
    force_reverify: bool = False,
    pages_per_batch: int = 3,
    max_chars_per_batch: int = 8000,
) -> tuple[ContextualFactResult, VerificationBatchResult]:
    """Run B3 end-to-end: extract contextual facts into store and verify all collection facts."""
    extraction = await extract_contextual_facts(
        reader,
        llm,
        store,
        config,
        document_id=document_id,
        force_rebuild=force_rebuild,
        pages_per_batch=pages_per_batch,
        max_chars_per_batch=max_chars_per_batch,
    )
    verification = verify_collection_facts(
        reader,
        store,
        config,
        document_id=document_id,
        force_reverify=force_reverify,
    )
    return extraction, verification
