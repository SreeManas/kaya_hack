"""Contextual LLM fact extraction over processed pages in bounded batches."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from collections.abc import Sequence
from typing import Literal
from uuid import NAMESPACE_URL, uuid5

from pydantic import Field, model_validator

from core.models import Contract, Count, FactRecord, NonBlank, PageNumber, PageRecord
from intelligence.config import IntelligenceConfig
from intelligence.llm_client import (
    OpenAIAuthenticationError,
    OpenAIBudgetExceededError,
    OpenAIConfigurationError,
    OpenAIClient,
)
from intelligence.schemas import TokenUsage
from intelligence.store import IntelligenceStore, compute_page_hash
from repository.contracts import CollectionReader

logger = logging.getLogger(__name__)

FactCategory = Literal[
    "numerical",
    "date_deadline",
    "financial_amount",
    "obligation",
    "entity",
    "condition",
    "reporting_period",
]

LLM_EXTRACTION_METHOD_PREFIX = "llm_"

_SYSTEM_PROMPT = """You extract high-value contextual facts from document pages accurately and conservatively.

Rules:
1. Extract ONLY facts directly stated on the provided pages. Never invent, extrapolate, or guess values, dates, entities, units, or conditions.
2. Focus on:
   - Numerical metrics and quantities with exact units
   - Financial amounts and currencies
   - Dates and compliance/contractual deadlines
   - Obligations and binding commitments
   - Entities and named organizations
   - Conditions, exceptions, caps, and qualifications
   - Reporting periods and fiscal dates
3. Every extracted fact MUST include:
   - exact 1-based page_number from the page header where it appears
   - exact verbatim supporting evidence_text copied from that page
   - raw_value stating the exact value or core obligation/entity phrase
4. Leave normalized_value, unit, metric, entity, period, or condition null if not explicitly supported by the page text.
5. Do not repeat trivial duplicates on the same page."""

_WS_RE = re.compile(r"\s+")


class FactExtractionError(RuntimeError):
    """Raised when contextual LLM fact extraction fails unrecoverably."""


class ExtractedFactCandidate(Contract):
    """Structured single-fact item returned by the OpenAI extraction schema."""

    page_number: PageNumber
    category: FactCategory
    evidence_text: NonBlank
    raw_value: NonBlank
    normalized_value: NonBlank | None = None
    unit: NonBlank | None = None
    metric: NonBlank | None = None
    entity: NonBlank | None = None
    period: NonBlank | None = None
    condition: NonBlank | None = None


class PageFactBatchResponse(Contract):
    """Structured OpenAI response envelope for one bounded batch of pages."""

    facts: tuple[ExtractedFactCandidate, ...] = ()


class ContextualFactResult(Contract):
    """Summary and persisted output of a contextual fact extraction run."""

    collection_id: NonBlank
    pages_inspected: Count
    pages_extracted: Count
    pages_skipped_empty_or_failed: Count
    pages_skipped_fresh: Count
    facts_extracted: Count
    duplicates_skipped: Count
    failed_pages: tuple[NonBlank, ...] = ()
    warnings: tuple[NonBlank, ...] = ()
    usage: TokenUsage | None = None
    facts: tuple[FactRecord, ...] = ()

    @model_validator(mode="after")
    def validate_collection_scope(self) -> ContextualFactResult:
        for fact in self.facts:
            if fact.collection_id != self.collection_id:
                raise ValueError(
                    f"Extracted fact {fact.fact_id} belongs to {fact.collection_id!r}, "
                    f"expected {self.collection_id!r}"
                )
        return self


def is_llm_extracted_fact(fact: FactRecord) -> bool:
    """Return True if a FactRecord originated from Developer B LLM extraction."""
    return fact.extraction_method.startswith(LLM_EXTRACTION_METHOD_PREFIX)


def _norm_ws(text: str) -> str:
    return _WS_RE.sub(" ", text).strip().lower()


def _dedup_signature(fact: FactRecord) -> tuple[str, int, str, str]:
    return (
        fact.document_id,
        fact.page_number,
        _norm_ws(fact.evidence_text),
        _norm_ws(fact.raw_value),
    )


def _deterministic_overlap_key(fact: FactRecord) -> tuple[str, int, str, str | None]:
    norm_or_raw = _norm_ws(fact.normalized_value or fact.raw_value)
    unit_key = _norm_ws(fact.unit) if fact.unit else None
    return (fact.document_id, fact.page_number, norm_or_raw, unit_key)


def _build_llm_fact_id(
    collection_id: str,
    document_id: str,
    candidate: ExtractedFactCandidate,
) -> str:
    digest = uuid5(
        NAMESPACE_URL,
        json.dumps(
            [
                "llm_fact",
                collection_id,
                document_id,
                candidate.page_number,
                candidate.category,
                _norm_ws(candidate.evidence_text),
                _norm_ws(candidate.raw_value),
                candidate.normalized_value,
                candidate.unit,
                candidate.period,
                candidate.condition,
            ],
            ensure_ascii=True,
        ),
    ).hex
    return f"llm-{digest[:24]}"


def _slice_large_page_text(text: str, max_chars: int) -> list[str]:
    """Split an oversized single page along line boundaries into bounded segments."""
    if len(text) <= max_chars:
        return [text]
    segments: list[str] = []
    current_lines: list[str] = []
    current_len = 0
    for line in text.splitlines(keepends=True):
        if len(line) > max_chars:
            if current_lines:
                segments.append("".join(current_lines))
                current_lines = []
                current_len = 0
            for start in range(0, len(line), max_chars):
                segments.append(line[start : start + max_chars])
            continue
        if current_len + len(line) > max_chars and current_lines:
            segments.append("".join(current_lines))
            current_lines = [line]
            current_len = len(line)
        else:
            current_lines.append(line)
            current_len += len(line)
    if current_lines:
        segments.append("".join(current_lines))
    return [seg for seg in segments if seg.strip()]


def _format_batch_prompt(document_id: str, items: Sequence[tuple[PageRecord, str]]) -> str:
    sections: list[str] = [
        f"Extract factual statements from Document `{document_id}` below.",
        "Return strict JSON matching the schema and use the exact 1-based page_number shown in each header.",
    ]
    for page, chunk_text in items:
        sections.append(f"=== PAGE {page.page_number} ===\n{chunk_text}\n=== END PAGE {page.page_number} ===")
    return "\n\n".join(sections)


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


async def extract_contextual_facts(
    reader: CollectionReader,
    llm: OpenAIClient,
    store: IntelligenceStore,
    config: IntelligenceConfig,
    *,
    document_id: str | None = None,
    force_rebuild: bool = False,
    pages_per_batch: int = 3,
    max_chars_per_batch: int = 8000,
    model: str | None = None,
    max_output_tokens: int = 2000,
    temperature: float | None = None,
    skip_failed_batches: bool = False,
) -> ContextualFactResult:
    """Extract and persist contextual LLM facts from processed pages in bounded batches."""
    collection_id = reader.collection_id
    if not isinstance(collection_id, str) or not collection_id.strip():
        raise ValueError("reader.collection_id must be a nonblank string")
    if document_id is not None and (not isinstance(document_id, str) or not document_id.strip()):
        raise ValueError("document_id must be nonblank when provided")
    if type(pages_per_batch) is not int or pages_per_batch < 1:
        raise ValueError("pages_per_batch must be a positive integer")
    if type(max_chars_per_batch) is not int or max_chars_per_batch < 200:
        raise ValueError("max_chars_per_batch must be an integer >= 200")
    if store.config.core.processed_dir != config.core.processed_dir:
        raise ValueError("store and config must point to the same processed_dir")

    stale_report = store.find_stale_facts(reader, document_id=document_id)
    stale_llm_ids = set(stale_report.stale_llm_fact_ids)

    fresh_pages: set[tuple[str, int]] = set()
    stale_pages: set[tuple[str, int]] = set()
    existing_llm_sigs_by_doc: dict[str, set[tuple[str, int, str, str]]] = {}

    if not force_rebuild:
        for stored_fact in store.iter_llm_facts(collection_id, document_id=document_id):
            key = (stored_fact.document_id, stored_fact.page_number)
            if stored_fact.fact_id in stale_llm_ids:
                stale_pages.add(key)
            else:
                fresh_pages.add(key)
                existing_llm_sigs_by_doc.setdefault(stored_fact.document_id, set()).add(
                    _dedup_signature(stored_fact)
                )

    pages_inspected = 0
    pages_extracted = 0
    pages_skipped_empty_or_failed = 0
    pages_skipped_fresh = 0
    duplicates_skipped = 0
    failed_pages: list[str] = []
    warnings: list[str] = []
    persisted_facts: list[FactRecord] = []
    replaced_pages: set[tuple[str, int]] = set()
    total_usage: TokenUsage | None = None

    det_sigs_cache: dict[str, tuple[set[tuple[str, int, str, str]], set[tuple[str, int, str, str | None]]]] = {}

    def _get_deterministic_keys(
        doc_id: str,
    ) -> tuple[set[tuple[str, int, str, str]], set[tuple[str, int, str, str | None]]]:
        if doc_id not in det_sigs_cache:
            exact_sigs: set[tuple[str, int, str, str]] = set()
            overlap_keys: set[tuple[str, int, str, str | None]] = set()
            for df in reader.iter_facts(document_id=doc_id):
                if df.collection_id != collection_id:
                    raise ValueError(
                        f"Reader fact {df.fact_id} belongs to {df.collection_id!r}, expected {collection_id!r}"
                    )
                exact_sigs.add(_dedup_signature(df))
                overlap_keys.add(_deterministic_overlap_key(df))
            det_sigs_cache[doc_id] = (exact_sigs, overlap_keys)
        return det_sigs_cache[doc_id]

    async def _process_batch(
        doc_id: str,
        batch_items: list[tuple[PageRecord, str]],
        page_hashes: dict[tuple[str, int], str],
    ) -> None:
        nonlocal duplicates_skipped, total_usage
        if not batch_items:
            return

        valid_pages = {p.page_number for p, _ in batch_items}
        prompt = _format_batch_prompt(doc_id, batch_items)
        try:
            gen_result = await llm.generate(
                system_prompt=_SYSTEM_PROMPT,
                user_prompt=prompt,
                model=model,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
                response_schema=PageFactBatchResponse,
                collection_id=collection_id,
                operation="fact_extraction",
                metadata={"document_id": doc_id},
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
            if not skip_failed_batches:
                raise FactExtractionError(
                    f"Contextual fact extraction failed for {collection_id!r} document {doc_id!r} "
                    f"pages {sorted(valid_pages)!r}: {type(exc).__name__}: {exc}"
                ) from exc
            warnings.append(
                f"Skipped failed LLM extraction batch for {doc_id} pages {sorted(valid_pages)}: "
                f"{type(exc).__name__}"
            )
            return

        total_usage = _merge_usage(total_usage, gen_result.usage)
        payload = gen_result.parsed
        if not isinstance(payload, PageFactBatchResponse):
            payload = PageFactBatchResponse.model_validate(payload)

        det_exact, det_overlap = _get_deterministic_keys(doc_id)
        existing_llm_sigs = existing_llm_sigs_by_doc.setdefault(doc_id, set())
        seen_batch_ids: set[str] = set()
        new_by_page: dict[int, list[FactRecord]] = {}

        for candidate in payload.facts:
            if candidate.page_number not in valid_pages:
                warnings.append(
                    f"Ignored LLM fact citing unrequested page {candidate.page_number} on {doc_id}."
                )
                continue

            fact = FactRecord(
                collection_id=collection_id,
                document_id=doc_id,
                page_number=candidate.page_number,
                fact_id=_build_llm_fact_id(collection_id, doc_id, candidate),
                evidence_text=candidate.evidence_text,
                raw_value=candidate.raw_value,
                normalized_value=candidate.normalized_value,
                unit=candidate.unit,
                metric=candidate.metric,
                entity=candidate.entity,
                period=candidate.period,
                condition=candidate.condition,
                extraction_method=f"{LLM_EXTRACTION_METHOD_PREFIX}{candidate.category}",
                verification_status="unverified",
            )
            sig = _dedup_signature(fact)
            overlap = _deterministic_overlap_key(fact)
            page_key = (doc_id, fact.page_number)

            if (
                fact.fact_id in seen_batch_ids
                or sig in det_exact
                or overlap in det_overlap
                or (page_key not in stale_pages and not force_rebuild and sig in existing_llm_sigs)
            ):
                duplicates_skipped += 1
                continue

            seen_batch_ids.add(fact.fact_id)
            existing_llm_sigs.add(sig)
            new_by_page.setdefault(fact.page_number, []).append(fact)

        for page_num in sorted(valid_pages):
            page_key = (doc_id, page_num)
            page_facts = new_by_page.get(page_num, [])
            p_hash = page_hashes[page_key]
            needs_replace = (force_rebuild or page_key in stale_pages) and page_key not in replaced_pages
            if needs_replace:
                store.replace_page_llm_facts(
                    collection_id,
                    doc_id,
                    page_num,
                    page_facts,
                    page_hash=p_hash,
                    reader=reader,
                )
                replaced_pages.add(page_key)
            elif page_facts:
                store.save_llm_facts(
                    collection_id,
                    page_facts,
                    page_hashes={page_key: p_hash},
                    reader=reader,
                )
            persisted_facts.extend(page_facts)

    current_doc: str | None = None
    batch_items: list[tuple[PageRecord, str]] = []
    batch_page_nums: set[int] = set()
    batch_chars = 0
    batch_hashes: dict[tuple[str, int], str] = {}
    extracted_page_keys: set[tuple[str, int]] = set()

    async def _flush() -> None:
        nonlocal batch_items, batch_page_nums, batch_chars, batch_hashes
        if batch_items and current_doc is not None:
            await _process_batch(current_doc, batch_items, batch_hashes)
        batch_items = []
        batch_page_nums = set()
        batch_chars = 0
        batch_hashes = {}

    for page in reader.iter_pages(document_id=document_id):
        if page.collection_id != collection_id:
            raise ValueError(
                f"Page {(page.document_id, page.page_number)} belongs to {page.collection_id!r}, "
                f"expected {collection_id!r}"
            )
        pages_inspected += 1

        if page.status != "processed":
            pages_skipped_empty_or_failed += 1
            failed_ref = f"{page.document_id}:{page.page_number}"
            failed_pages.append(failed_ref)
            warnings.append(
                f"Skipped failed source page {page.document_id} p.{page.page_number} during fact extraction."
            )
            continue

        if not page.text.strip():
            pages_skipped_empty_or_failed += 1
            continue

        page_key = (page.document_id, page.page_number)
        if not force_rebuild and page_key in fresh_pages and page_key not in stale_pages:
            pages_skipped_fresh += 1
            continue

        if current_doc is not None and page.document_id != current_doc:
            await _flush()

        current_doc = page.document_id
        page_hash = compute_page_hash(page.text)
        segments = _slice_large_page_text(page.text, max_chars_per_batch)
        if page_key not in extracted_page_keys:
            extracted_page_keys.add(page_key)
            pages_extracted += 1

        for segment in segments:
            would_exceed_pages = (
                page.page_number not in batch_page_nums and len(batch_page_nums) >= pages_per_batch
            )
            would_exceed_chars = batch_items and (batch_chars + len(segment) > max_chars_per_batch)
            if would_exceed_pages or would_exceed_chars:
                await _flush()
                current_doc = page.document_id

            batch_items.append((page, segment))
            batch_page_nums.add(page.page_number)
            batch_hashes[page_key] = page_hash
            batch_chars += len(segment)

    await _flush()

    return ContextualFactResult(
        collection_id=collection_id,
        pages_inspected=pages_inspected,
        pages_extracted=pages_extracted,
        pages_skipped_empty_or_failed=pages_skipped_empty_or_failed,
        pages_skipped_fresh=pages_skipped_fresh,
        facts_extracted=len(persisted_facts),
        duplicates_skipped=duplicates_skipped,
        failed_pages=tuple(failed_pages),
        warnings=tuple(warnings),
        usage=total_usage,
        facts=tuple(persisted_facts),
    )
