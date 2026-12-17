"""Evidence-grounded hierarchical summarization with verification separation and fact ledgers."""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field

from core.models import Contract, DocumentRecord, FactRecord, NonBlank, PageNumber, PageRecord
from engines.coverage import summarize_coverage
from intelligence.config import IntelligenceConfig
from intelligence.llm_client import (
    OpenAIAuthenticationError,
    OpenAIBudgetExceededError,
    OpenAIClient,
    OpenAIConfigurationError,
)
from intelligence.schemas import (
    CitationRef,
    CollectionSummaryReport,
    DocumentSummary,
    SummaryClaim,
    TokenUsage,
)
from intelligence.store import IntelligenceStore
from intelligence.vector_index import compute_corpus_fingerprint
from repository.contracts import CollectionReader

logger = logging.getLogger(__name__)

_WS_RE = re.compile(r"\s+")

_MAP_SYSTEM_PROMPT = """You summarize document pages with strict evidence preservation.

Rules:
1. Base every claim ONLY on the provided page text and listed facts. Never invent facts, numbers, dates, deadlines, entities, obligations, or conditions.
2. Preserve important numerical values (with exact units/scale), dates and deadlines, obligations and commitments, conditions and exceptions, and named entities.
3. Every claim MUST cite at least one valid 1-based page_number from the batch, a verbatim quote from that page, and the relevant supporting fact_ids whenever applicable.
4. Distinguish verified facts from unverified claims: set is_verified=true ONLY if supported by [VERIFIED] facts; set is_verified=false if relying on [UNVERIFIED] facts or general unverified page text. Never rely on [REJECTED] content.
5. Avoid duplicate or repetitive claims within the batch."""

_REDUCE_SYSTEM_PROMPT = """You combine lower-level evidence-backed summary claims into concise higher-level executive claims.

Rules:
1. Combine overlapping or related claims while keeping EVERY critical numerical value, unit, date, deadline, obligation, condition, exception, and named entity intact.
2. Every output claim MUST reference one or more valid source_claim_indices from the input list so all citations and fact_ids survive reduction without hallucination.
3. Every input claim index should be represented in at least one output claim's source_claim_indices unless it is strictly redundant with another covered index.
4. Never introduce new facts, numbers, or citations not present in the input claims."""


class SummarizationError(RuntimeError):
    """Raised when hierarchical summarization fails unrecoverably."""


class _RawSummaryCitation(Contract):
    page_number: PageNumber
    quote: NonBlank
    fact_id: NonBlank | None = None


class _RawSummaryClaim(Contract):
    text: NonBlank
    citations: Annotated[tuple[_RawSummaryCitation, ...], Field(min_length=1)]
    fact_ids: tuple[NonBlank, ...] = ()
    is_verified: bool = False


class _PageBatchSummaryResponse(Contract):
    claims: tuple[_RawSummaryClaim, ...] = ()


class _ReducedClaimDraft(Contract):
    text: NonBlank
    source_claim_indices: Annotated[tuple[int, ...], Field(min_length=1)]


class _ReduceClaimsResponse(Contract):
    claims: tuple[_ReducedClaimDraft, ...] = ()


def _norm_ws(text: str) -> str:
    return _WS_RE.sub(" ", text).strip().lower()


def _quote_present_in_text(quote: str, text: str) -> bool:
    q_norm = _norm_ws(quote)
    t_norm = _norm_ws(text)
    return bool(q_norm) and bool(t_norm) and (quote.strip() in text or q_norm in t_norm)


def _display_name_for_doc(doc: DocumentRecord) -> str:
    name = Path(doc.source_path).name
    return name if name.strip() else doc.document_id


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


def _ensure_unverified_label(text: str, status: Literal["verified", "unverified"]) -> str:
    cleaned = text.strip()
    if status == "unverified" and not cleaned.lower().startswith("[unverified]"):
        return f"[Unverified] {cleaned}"
    return cleaned


def _slice_oversized_text(text: str, max_chars: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    segments: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for line in text.splitlines(keepends=True):
        if len(line) > max_chars:
            if cur:
                segments.append("".join(cur))
                cur = []
                cur_len = 0
            for idx in range(0, len(line), max_chars):
                segments.append(line[idx : idx + max_chars])
            continue
        if cur_len + len(line) > max_chars and cur:
            segments.append("".join(cur))
            cur = [line]
            cur_len = len(line)
        else:
            cur.append(line)
            cur_len += len(line)
    if cur:
        segments.append("".join(cur))
    return [seg for seg in segments if seg.strip()]


def _format_fact_line(fact: FactRecord) -> str:
    tag = "VERIFIED" if fact.verification_status == "verified" else "UNVERIFIED"
    parts = [
        f"[{tag}] fact_id={fact.fact_id}",
        f"p.{fact.page_number}",
        f"value={fact.raw_value!r}",
    ]
    if fact.normalized_value is not None:
        parts.append(f"norm={fact.normalized_value!r}")
    if fact.unit is not None:
        parts.append(f"unit={fact.unit!r}")
    if fact.metric is not None:
        parts.append(f"metric={fact.metric!r}")
    if fact.entity is not None:
        parts.append(f"entity={fact.entity!r}")
    if fact.period is not None:
        parts.append(f"period={fact.period!r}")
    if fact.condition is not None:
        parts.append(f"condition={fact.condition!r}")
    parts.append(f"evidence={fact.evidence_text!r}")
    return " | ".join(parts)


def _format_map_prompt(
    document_id: str,
    display_name: str,
    segments: Sequence[tuple[PageRecord, str]],
    facts_by_page: dict[int, list[FactRecord]],
    max_chars_per_batch: int,
) -> str:
    lines: list[str] = [
        f"Summarize document `{display_name}` (document_id={document_id}).",
        "Cite exact page numbers, verbatim quotes, and supporting fact_ids.",
    ]
    used_chars = sum(len(line) for line in lines)

    rendered_pages: set[int] = set()
    for page, seg_text in segments:
        header = f"\n=== PAGE {page.page_number} ===\n{seg_text}\n=== END PAGE {page.page_number} ==="
        lines.append(header)
        used_chars += len(header)
        if page.page_number not in rendered_pages:
            rendered_pages.add(page.page_number)
            page_facts = facts_by_page.get(page.page_number, [])
            if page_facts:
                lines.append(f"--- FACTS ON PAGE {page.page_number} ---")
                for fact in page_facts:
                    fline = _format_fact_line(fact)
                    if used_chars + len(fline) > max_chars_per_batch + 2500:
                        break
                    lines.append(fline)
                    used_chars += len(fline)
    return "\n".join(lines)


def _ground_map_claims(
    *,
    collection_id: str,
    document_id: str,
    response: _PageBatchSummaryResponse,
    batch_pages: dict[int, PageRecord],
    valid_facts: dict[str, FactRecord],
    rejected_fact_ids: set[str],
    facts_by_page: dict[int, list[FactRecord]],
    warnings: list[str],
) -> list[SummaryClaim]:
    grounded: list[SummaryClaim] = []
    for raw_claim in response.claims:
        # Collect valid non-rejected fact_ids cited for this claim.
        candidate_fact_ids: list[str] = []
        saw_rejected_fact = False
        for fid in (*raw_claim.fact_ids, *(c.fact_id for c in raw_claim.citations if c.fact_id)):
            if fid in rejected_fact_ids:
                saw_rejected_fact = True
                continue
            if fid in valid_facts and fid not in candidate_fact_ids:
                candidate_fact_ids.append(fid)

        if saw_rejected_fact and not candidate_fact_ids:
            warnings.append(
                f"Excluded summary claim on {document_id} referencing rejected fact(s)."
            )
            continue

        cits: list[CitationRef] = []
        for raw_cit in raw_claim.citations:
            if raw_cit.fact_id and raw_cit.fact_id in rejected_fact_ids:
                continue
            page = batch_pages.get(raw_cit.page_number)
            if page is None:
                warnings.append(
                    f"Ignored citation referencing unrequested page {raw_cit.page_number} on {document_id}."
                )
                continue

            cited_fid = raw_cit.fact_id if raw_cit.fact_id in valid_facts else None
            if cited_fid is not None and valid_facts[cited_fid].page_number != page.page_number:
                cited_fid = None

            page_fact_list = facts_by_page.get(page.page_number, [])
            quote_on_page = _quote_present_in_text(raw_cit.quote, page.text) or any(
                _quote_present_in_text(raw_cit.quote, f.evidence_text) for f in page_fact_list
            )

            matching_verified_on_page = [
                fid
                for fid in candidate_fact_ids
                if valid_facts[fid].page_number == page.page_number
                and valid_facts[fid].verification_status == "verified"
            ]
            if cited_fid is None and matching_verified_on_page:
                cited_fid = matching_verified_on_page[0]
            elif cited_fid is None:
                matching_any_on_page = [
                    fid
                    for fid in candidate_fact_ids
                    if valid_facts[fid].page_number == page.page_number
                ]
                if matching_any_on_page:
                    cited_fid = matching_any_on_page[0]

            cit_verified = (
                page.status == "processed"
                and quote_on_page
                and (
                    (cited_fid is not None and valid_facts[cited_fid].verification_status == "verified")
                    or bool(matching_verified_on_page)
                )
            )
            cits.append(
                CitationRef(
                    collection_id=collection_id,
                    document_id=document_id,
                    page_number=page.page_number,
                    quote=raw_cit.quote,
                    fact_id=cited_fid,
                    verified_on_page=cit_verified,
                )
            )

        if not cits:
            continue

        for cit in cits:
            if cit.fact_id is not None and cit.fact_id not in candidate_fact_ids:
                candidate_fact_ids.append(cit.fact_id)

        has_verified = any(valid_facts[fid].verification_status == "verified" for fid in candidate_fact_ids)
        has_unverified = any(
            valid_facts[fid].verification_status == "unverified" for fid in candidate_fact_ids
        )
        all_cits_verified = all(c.verified_on_page for c in cits)
        claim_status: Literal["verified", "unverified"] = (
            "verified"
            if (has_verified and not has_unverified and all_cits_verified and not saw_rejected_fact)
            else "unverified"
        )
        claim_text = _ensure_unverified_label(raw_claim.text, claim_status)
        grounded.append(
            SummaryClaim(
                text=claim_text,
                citations=tuple(cits),
                fact_ids=tuple(candidate_fact_ids),
                verification_status=claim_status,
            )
        )
    return grounded


def _dedup_summary_claims(claims: Sequence[SummaryClaim]) -> tuple[SummaryClaim, ...]:
    """Merge duplicate claims while retaining unique citations and fact IDs."""
    by_key: dict[tuple[str, str], SummaryClaim] = {}
    ordered_keys: list[tuple[str, str]] = []

    for claim in claims:
        key = (claim.verification_status, _norm_ws(claim.text))
        prev = by_key.get(key)
        if prev is None:
            by_key[key] = claim
            ordered_keys.append(key)
            continue

        merged_cits = list(prev.citations)
        for c in claim.citations:
            if c not in merged_cits:
                merged_cits.append(c)
        merged_fids = list(prev.fact_ids)
        for fid in claim.fact_ids:
            if fid not in merged_fids:
                merged_fids.append(fid)
        by_key[key] = SummaryClaim(
            text=prev.text,
            citations=tuple(merged_cits),
            fact_ids=tuple(merged_fids),
            verification_status=prev.verification_status,
        )

    return tuple(by_key[k] for k in ordered_keys)


def _format_reduce_prompt(claims: Sequence[SummaryClaim], *, level: int, scope_label: str) -> str:
    lines: list[str] = [
        f"Hierarchical Reduction Level {level} ({scope_label}).",
        "Merge related claims cleanly while preserving every critical number, date, deadline, obligation, condition, exception, citation, and fact_id.",
        "Input Claims:",
    ]
    for idx, claim in enumerate(claims):
        cits_desc = ", ".join(
            f"{c.document_id} p.{c.page_number}" for c in claim.citations
        )
        fids_desc = ", ".join(claim.fact_ids) if claim.fact_ids else "none"
        lines.append(
            f"[{idx}] ({claim.verification_status.upper()} | citations=[{cits_desc}] | fact_ids=[{fids_desc}]): {claim.text}"
        )
    return "\n".join(lines)


def _partition_claims_for_reduction(
    claims: Sequence[SummaryClaim],
    *,
    reduce_batch_size: int,
    max_chars_per_batch: int,
) -> list[list[SummaryClaim]]:
    batches: list[list[SummaryClaim]] = []
    cur: list[SummaryClaim] = []
    cur_chars = 0
    for claim in claims:
        est = len(claim.text) + 120 + len(claim.fact_ids) * 20 + len(claim.citations) * 40
        if cur and (len(cur) >= reduce_batch_size or cur_chars + est > max_chars_per_batch):
            batches.append(cur)
            cur = [claim]
            cur_chars = est
        else:
            cur.append(claim)
            cur_chars += est
    if cur:
        batches.append(cur)
    return batches


async def _reduce_claims_hierarchically(
    *,
    claims: Sequence[SummaryClaim],
    llm: OpenAIClient,
    collection_id: str,
    operation: str,
    scope_label: str,
    target_max_claims: int,
    reduce_batch_size: int,
    max_chars_per_batch: int,
    model: str | None,
    max_output_tokens: int,
    temperature: float | None,
    always_reduce_once: bool = False,
) -> tuple[tuple[SummaryClaim, ...], TokenUsage | None]:
    current = _dedup_summary_claims(claims)
    if not current:
        return (), None

    total_usage: TokenUsage | None = None
    level = 1

    while len(current) > target_max_claims or (always_reduce_once and level == 1):
        batches = _partition_claims_for_reduction(
            current,
            reduce_batch_size=reduce_batch_size,
            max_chars_per_batch=max_chars_per_batch,
        )
        next_level_claims: list[SummaryClaim] = []
        for batch in batches:
            prompt = _format_reduce_prompt(batch, level=level, scope_label=scope_label)
            try:
                res = await llm.generate(
                    system_prompt=_REDUCE_SYSTEM_PROMPT,
                    user_prompt=prompt,
                    model=model,
                    temperature=temperature,
                    max_output_tokens=max_output_tokens,
                    response_schema=_ReduceClaimsResponse,
                    collection_id=collection_id,
                    operation=operation,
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
                raise SummarizationError(
                    f"Hierarchical reduction failed at level {level} for {collection_id!r} "
                    f"({scope_label}): {type(exc).__name__}: {exc}"
                ) from exc

            total_usage = _merge_usage(total_usage, res.usage)
            payload = res.parsed
            if not isinstance(payload, _ReduceClaimsResponse):
                payload = _ReduceClaimsResponse.model_validate(payload)

            covered_indices: set[int] = set()
            for draft in payload.claims:
                valid_indices = [
                    idx for idx in draft.source_claim_indices if 0 <= idx < len(batch)
                ]
                if not valid_indices:
                    continue
                merged_cits: list[CitationRef] = []
                merged_fids: list[str] = []
                statuses: list[Literal["verified", "unverified"]] = []
                for idx in valid_indices:
                    covered_indices.add(idx)
                    src = batch[idx]
                    statuses.append(src.verification_status)
                    for cit in src.citations:
                        if cit not in merged_cits:
                            merged_cits.append(cit)
                    for fid in src.fact_ids:
                        if fid not in merged_fids:
                            merged_fids.append(fid)

                if not merged_cits:
                    continue
                reduced_status: Literal["verified", "unverified"] = (
                    "verified"
                    if statuses and all(s == "verified" for s in statuses) and all(c.verified_on_page for c in merged_cits)
                    else "unverified"
                )
                next_level_claims.append(
                    SummaryClaim(
                        text=_ensure_unverified_label(draft.text, reduced_status),
                        citations=tuple(merged_cits),
                        fact_ids=tuple(merged_fids),
                        verification_status=reduced_status,
                    )
                )

            # Ensure any omitted source claims, citations, or fact IDs survive reduction.
            represented_fids = {fid for c in next_level_claims for fid in c.fact_ids}
            represented_cits = {cit for c in next_level_claims for cit in c.citations}
            for idx, src in enumerate(batch):
                if idx in covered_indices:
                    continue
                if (
                    not src.fact_ids
                    or any(fid not in represented_fids for fid in src.fact_ids)
                    or any(cit not in represented_cits for cit in src.citations)
                ):
                    next_level_claims.append(src)
                    represented_fids.update(src.fact_ids)
                    represented_cits.update(src.citations)

        reduced_dedup = _dedup_summary_claims(next_level_claims)
        # Preserve all claims cleanly without truncating if reduction fails to shrink.
        if len(reduced_dedup) >= len(current):
            current = reduced_dedup
            break
        current = reduced_dedup
        level += 1
        if len(batches) == 1 and len(current) <= target_max_claims:
            break

    return current, total_usage


async def summarize_document(
    reader: CollectionReader,
    doc: DocumentRecord,
    llm: OpenAIClient,
    store: IntelligenceStore,
    config: IntelligenceConfig,
    *,
    pages_per_batch: int = 3,
    max_chars_per_batch: int = 8000,
    reduce_batch_size: int = 6,
    max_claims_per_document: int = 10,
    model: str | None = None,
    max_output_tokens: int = 1600,
    temperature: float | None = None,
) -> tuple[DocumentSummary, int, TokenUsage | None, list[str]]:
    """Summarize one document stream in bounded batches preserving fact ledger and citations."""
    collection_id = reader.collection_id
    doc_id = doc.document_id
    display_name = _display_name_for_doc(doc)
    warnings: list[str] = []

    # Separate verified, unverified, and rejected facts for this document cleanly.
    valid_facts: dict[str, FactRecord] = {}
    rejected_fact_ids: set[str] = set()
    facts_by_page: dict[int, list[FactRecord]] = {}
    ledger_facts: list[FactRecord] = []

    for fact in store.iter_merged_facts(reader, document_id=doc_id, include_rejected=True):
        if fact.verification_status == "rejected":
            rejected_fact_ids.add(fact.fact_id)
            continue
        if fact.fact_id in valid_facts:
            continue
        valid_facts[fact.fact_id] = fact
        facts_by_page.setdefault(fact.page_number, []).append(fact)
        ledger_facts.append(fact)

    processed_pages = 0
    failed_pages = 0
    empty_pages = 0

    map_claims: list[SummaryClaim] = []
    total_usage: TokenUsage | None = None

    seg_batch: list[tuple[PageRecord, str]] = []
    batch_pages: dict[int, PageRecord] = {}
    batch_chars = 0

    async def _flush_doc_batch() -> None:
        nonlocal seg_batch, batch_pages, batch_chars, total_usage
        if not seg_batch:
            return
        prompt = _format_map_prompt(
            doc_id,
            display_name,
            seg_batch,
            facts_by_page,
            max_chars_per_batch,
        )
        requested_pages = sorted(batch_pages.keys())
        try:
            res = await llm.generate(
                system_prompt=_MAP_SYSTEM_PROMPT,
                user_prompt=prompt,
                model=model,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
                response_schema=_PageBatchSummaryResponse,
                collection_id=collection_id,
                operation="summarization_map",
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
            raise SummarizationError(
                f"Document summarization failed for {doc_id!r} pages {requested_pages!r}: "
                f"{type(exc).__name__}: {exc}"
            ) from exc

        total_usage = _merge_usage(total_usage, res.usage)
        payload = res.parsed
        if not isinstance(payload, _PageBatchSummaryResponse):
            payload = _PageBatchSummaryResponse.model_validate(payload)

        map_claims.extend(
            _ground_map_claims(
                collection_id=collection_id,
                document_id=doc_id,
                response=payload,
                batch_pages=batch_pages,
                valid_facts=valid_facts,
                rejected_fact_ids=rejected_fact_ids,
                facts_by_page=facts_by_page,
                warnings=warnings,
            )
        )
        seg_batch = []
        batch_pages = {}
        batch_chars = 0

    for page in reader.iter_pages(document_id=doc_id):
        if page.collection_id != collection_id:
            raise ValueError(
                f"Page {(doc_id, page.page_number)} belongs to {page.collection_id!r}, expected {collection_id!r}"
            )
        if page.status != "processed":
            failed_pages += 1
            warnings.append(
                f"Failed source page {doc_id} p.{page.page_number} excluded from LLM summarization."
            )
            continue
        if not page.text.strip():
            empty_pages += 1
            continue

        processed_pages += 1
        for seg in _slice_oversized_text(page.text, max_chars_per_batch):
            exceeds_pages = (
                page.page_number not in batch_pages and len(batch_pages) >= pages_per_batch
            )
            exceeds_chars = seg_batch and (batch_chars + len(seg) > max_chars_per_batch)
            if exceeds_pages or exceeds_chars:
                await _flush_doc_batch()

            seg_batch.append((page, seg))
            batch_pages[page.page_number] = page
            batch_chars += len(seg)

    await _flush_doc_batch()

    reduced_claims = _dedup_summary_claims(map_claims)
    if len(reduced_claims) > max_claims_per_document or len(map_claims) > reduce_batch_size:
        reduced_claims, reduce_usage = await _reduce_claims_hierarchically(
            claims=reduced_claims,
            llm=llm,
            collection_id=collection_id,
            operation="summarization_doc_reduce",
            scope_label=f"document {doc_id}",
            target_max_claims=max_claims_per_document,
            reduce_batch_size=reduce_batch_size,
            max_chars_per_batch=max_chars_per_batch,
            model=model,
            max_output_tokens=max_output_tokens,
            temperature=temperature,
            always_reduce_once=False,
        )
        total_usage = _merge_usage(total_usage, reduce_usage)

    note_parts = [f"{processed_pages} processed page(s)"]
    if failed_pages:
        note_parts.append(f"{failed_pages} failed page(s)")
    if empty_pages:
        note_parts.append(f"{empty_pages} blank page(s)")
    if rejected_fact_ids:
        note_parts.append(f"{len(rejected_fact_ids)} rejected fact(s) excluded")
    coverage_note = "; ".join(note_parts) + "."

    doc_summary = DocumentSummary(
        collection_id=collection_id,
        document_id=doc_id,
        display_name=display_name,
        claims=reduced_claims,
        fact_ledger=tuple(ledger_facts),
        coverage_note=coverage_note,
    )
    return doc_summary, len(rejected_fact_ids), total_usage, warnings


def _summary_matches_ledger_state(
    existing: CollectionSummaryReport,
    reader: CollectionReader,
    store: IntelligenceStore,
) -> bool:
    """Return True if cached report matches current corpus fingerprint and non-rejected fact statuses."""
    live_snapshot = [
        (f.fact_id, f.verification_status)
        for f in store.iter_merged_facts(reader, include_rejected=False)
    ]
    cached_snapshot = [(f.fact_id, f.verification_status) for f in existing.fact_ledger]
    return live_snapshot == cached_snapshot


async def summarize_collection(
    reader: CollectionReader,
    llm: OpenAIClient,
    store: IntelligenceStore,
    config: IntelligenceConfig,
    *,
    document_id: str | None = None,
    force_rebuild: bool = False,
    pages_per_batch: int = 3,
    max_chars_per_batch: int = 8000,
    reduce_batch_size: int = 5,
    max_claims_per_document: int = 10,
    max_executive_claims: int = 12,
    model: str | None = None,
    max_output_tokens: int = 1800,
    temperature: float | None = None,
) -> CollectionSummaryReport:
    """Generate and persist a hierarchical, evidence-grounded CollectionSummaryReport."""
    collection_id = reader.collection_id
    if not isinstance(collection_id, str) or not collection_id.strip():
        raise ValueError("reader.collection_id must be a nonblank string")
    if document_id is not None and (not isinstance(document_id, str) or not document_id.strip()):
        raise ValueError("document_id must be nonblank when provided")
    if type(pages_per_batch) is not int or pages_per_batch < 1:
        raise ValueError("pages_per_batch must be a positive integer")
    if type(max_chars_per_batch) is not int or max_chars_per_batch < 300:
        raise ValueError("max_chars_per_batch must be an integer >= 300")
    if type(reduce_batch_size) is not int or reduce_batch_size < 2:
        raise ValueError("reduce_batch_size must be an integer >= 2")
    if store.config.core.processed_dir != config.core.processed_dir:
        raise ValueError("store and config must point to the same processed_dir")

    corpus_fingerprint = compute_corpus_fingerprint(reader)

    if document_id is None and not force_rebuild:
        cached = store.get_summary(collection_id)
        if (
            cached is not None
            and cached.corpus_fingerprint == corpus_fingerprint
            and _summary_matches_ledger_state(cached, reader, store)
        ):
            return cached

    def _iter_filtered_docs() -> list[DocumentRecord]:
        docs: list[DocumentRecord] = []
        for d in reader.iter_documents():
            if d.collection_id != collection_id:
                raise ValueError(
                    f"Document {d.document_id} belongs to {d.collection_id!r}, expected {collection_id!r}"
                )
            if document_id is None or d.document_id == document_id:
                docs.append(d)
        return docs

    documents = _iter_filtered_docs()
    coverage_summary = summarize_coverage(
        documents,
        (
            p.model_copy(update={"text": ""})
            for p in reader.iter_pages(document_id=document_id)
        ),
        (
            e
            for e in reader.iter_errors()
            if document_id is None or e.document_id == document_id
        ),
    )

    warnings: list[str] = []
    if not documents:
        warnings.append("Collection contains no documents to summarize.")
        report = CollectionSummaryReport(
            collection_id=collection_id,
            corpus_fingerprint=corpus_fingerprint,
            coverage_summary=coverage_summary,
            executive_claims=(),
            documents=(),
            fact_ledger=(),
            warnings=tuple(warnings),
            usage=None,
        )
        if document_id is None:
            store.save_summary(report)
        return report

    doc_summaries: list[DocumentSummary] = []
    collection_ledger: list[FactRecord] = []
    seen_ledger_ids: set[str] = set()
    total_rejected_excluded = 0
    total_usage: TokenUsage | None = None

    for doc in documents:
        doc_sum, rejected_cnt, doc_usage, doc_warnings = await summarize_document(
            reader,
            doc,
            llm,
            store,
            config,
            pages_per_batch=pages_per_batch,
            max_chars_per_batch=max_chars_per_batch,
            reduce_batch_size=reduce_batch_size,
            max_claims_per_document=max_claims_per_document,
            model=model,
            max_output_tokens=max_output_tokens,
            temperature=temperature,
        )
        doc_summaries.append(doc_sum)
        total_rejected_excluded += rejected_cnt
        total_usage = _merge_usage(total_usage, doc_usage)
        warnings.extend(doc_warnings)
        for fact in doc_sum.fact_ledger:
            if fact.fact_id not in seen_ledger_ids:
                seen_ledger_ids.add(fact.fact_id)
                collection_ledger.append(fact)

    if total_rejected_excluded:
        warnings.append(
            f"Excluded {total_rejected_excluded} rejected fact(s) from summary claims and fact ledger."
        )

    all_doc_claims = [claim for doc_sum in doc_summaries for claim in doc_sum.claims]
    executive_claims: tuple[SummaryClaim, ...] = ()
    if all_doc_claims:
        if len(doc_summaries) > 1 or len(all_doc_claims) > max_executive_claims:
            executive_claims, col_reduce_usage = await _reduce_claims_hierarchically(
                claims=all_doc_claims,
                llm=llm,
                collection_id=collection_id,
                operation="summarization_collection_reduce",
                scope_label=f"collection {collection_id}",
                target_max_claims=max_executive_claims,
                reduce_batch_size=reduce_batch_size,
                max_chars_per_batch=max_chars_per_batch,
                model=model,
                max_output_tokens=max_output_tokens,
                temperature=temperature,
                always_reduce_once=len(doc_summaries) > 1,
            )
            total_usage = _merge_usage(total_usage, col_reduce_usage)
        else:
            executive_claims = _dedup_summary_claims(all_doc_claims)

    dedup_warnings = tuple(dict.fromkeys(warnings))
    report = CollectionSummaryReport(
        collection_id=collection_id,
        corpus_fingerprint=corpus_fingerprint,
        coverage_summary=coverage_summary,
        executive_claims=executive_claims,
        documents=tuple(doc_summaries),
        fact_ledger=tuple(collection_ledger),
        warnings=dedup_warnings,
        usage=total_usage,
    )
    if document_id is None:
        store.save_summary(report)
    return report
