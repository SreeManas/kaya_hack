"""Offline tests for Sprint B3 contextual fact extraction and deterministic verification."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping
from pathlib import Path
from typing import Any, Literal

import pytest
from pydantic import BaseModel

from core.config import Config
from core.models import (
    DocumentRecord,
    FactRecord,
    PageRecord,
    ProcessingError,
    TableRecord,
)
from intelligence import (
    ContextualFactResult,
    ExtractedFactCandidate,
    FactExtractionError,
    PageFactBatchResponse,
    VerificationBatchResult,
    extract_and_verify_facts,
    extract_contextual_facts,
    is_llm_extracted_fact,
    verify_collection_facts,
    verify_fact_record,
)
from intelligence.config import IntelligenceConfig
from intelligence.llm_client import (
    ChatGenerationResult,
    OpenAIAuthenticationError,
    OpenAIProviderError,
)
from intelligence.store import IntelligenceStore, compute_page_hash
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


class _StubLLMClient:
    """Mocked OpenAIClient interface that requires zero API keys or network."""

    def __init__(
        self,
        handler: Callable[[str, str, type[BaseModel] | None, str | None], Any]
        | Callable[[str, str, type[BaseModel] | None, str | None], Awaitable[Any]],
        *,
        model: str = "gpt-4.1-mini",
    ) -> None:
        self._handler = handler
        self._model = model
        self.prompts: list[str] = []
        self.collection_ids: list[str | None] = []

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
        del system_prompt, temperature, max_output_tokens, json_object, operation, metadata
        self.prompts.append(user_prompt)
        self.collection_ids.append(collection_id)
        out = self._handler(user_prompt, model or self._model, response_schema, collection_id)
        if asyncio.iscoroutine(out):
            out = await out
        if isinstance(out, ChatGenerationResult):
            return out
        return ChatGenerationResult(
            text="{}",
            parsed=out,
            model=model or self._model,
            prompt_tokens=120,
            completion_tokens=45,
            total_tokens=165,
            estimated_cost_usd=0.0,
            usage_known=True,
            cost_known=True,
        )


def _seed(
    repo: SqliteRepository,
    collection_id: str,
    bundles: list[PageBundle],
    docs: list[DocumentRecord] | None = None,
    errors: list[ProcessingError] | None = None,
) -> None:
    if docs is None:
        doc_ids = sorted({b.page.document_id for b in bundles})
        docs = [
            DocumentRecord(
                collection_id=collection_id,
                document_id=doc_id,
                source_path=f"/tmp/{doc_id}.pdf",
                page_count=max(b.page.page_number for b in bundles if b.page.document_id == doc_id),
            )
            for doc_id in doc_ids
        ]
    repo.register_collection(collection_id, documents=docs, errors=errors or ())
    for b in bundles:
        repo.replace_page_bundle(b)


def test_b3_extract_numerical_date_obligation_and_dedup(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    repo = SqliteRepository(config.core)
    store = IntelligenceStore(config)

    det_fact = FactRecord(
        collection_id="col-b3",
        document_id="doc-credit",
        page_number=1,
        fact_id="det-rev-1",
        evidence_text="FY2024 revenue reached $120 million under audited GAAP.",
        raw_value="$120 million",
        normalized_value="120000000",
        unit="USD",
        metric="revenue",
        period="FY2024",
        extraction_method="deterministic",
    )

    _seed(
        repo,
        "col-b3",
        [
            PageBundle(
                page=PageRecord(
                    collection_id="col-b3",
                    document_id="doc-credit",
                    page_number=1,
                    status="processed",
                    text=(
                        "FY2024 revenue reached $120 million under audited GAAP.\n"
                        "Borrower Acme Corp must deliver compliance certificates no later than 2025-03-31.\n"
                        "Provided that EBITDA exceeds $25 million, revolving credit remains available."
                    ),
                    extraction_method="pymupdf",
                ),
                facts=(det_fact,),
            )
        ],
    )

    def _mock_handler(prompt: str, model: str, schema: Any, col_id: str | None) -> PageFactBatchResponse:
        del prompt, model, schema, col_id
        return PageFactBatchResponse(
            facts=(
                # Duplicate of deterministic fact ($120 million USD) -> must be skipped!
                ExtractedFactCandidate(
                    page_number=1,
                    category="financial_amount",
                    evidence_text="FY2024 revenue reached $120 million under audited GAAP.",
                    raw_value="$120 million",
                    normalized_value="120000000",
                    unit="USD",
                    metric="revenue",
                    period="FY2024",
                ),
                # Duplicate within the same LLM response -> skipped once!
                ExtractedFactCandidate(
                    page_number=1,
                    category="date_deadline",
                    evidence_text="Borrower Acme Corp must deliver compliance certificates no later than 2025-03-31.",
                    raw_value="2025-03-31",
                    normalized_value="2025-03-31",
                    unit="date",
                    metric="compliance certificate deadline",
                    entity="Acme Corp",
                ),
                ExtractedFactCandidate(
                    page_number=1,
                    category="date_deadline",
                    evidence_text="Borrower Acme Corp must deliver compliance certificates no later than 2025-03-31.",
                    raw_value="2025-03-31",
                    normalized_value="2025-03-31",
                    unit="date",
                    metric="compliance certificate deadline",
                    entity="Acme Corp",
                ),
                # Obligation fact
                ExtractedFactCandidate(
                    page_number=1,
                    category="obligation",
                    evidence_text="Borrower Acme Corp must deliver compliance certificates no later than 2025-03-31.",
                    raw_value="deliver compliance certificates no later than 2025-03-31",
                    entity="Acme Corp",
                    metric="reporting obligation",
                ),
                # Condition fact
                ExtractedFactCandidate(
                    page_number=1,
                    category="condition",
                    evidence_text="Provided that EBITDA exceeds $25 million, revolving credit remains available.",
                    raw_value="$25 million",
                    normalized_value="25000000",
                    unit="USD",
                    metric="EBITDA",
                    condition="Provided that EBITDA exceeds $25 million",
                ),
                # Out-of-batch hallucinated page number -> ignored safely!
                ExtractedFactCandidate(
                    page_number=99,
                    category="numerical",
                    evidence_text="Phantom ratio 99%",
                    raw_value="99%",
                ),
            )
        )

    llm = _StubLLMClient(_mock_handler)
    reader = SqliteCollectionReader("col-b3", config=config.core)

    ext_res, ver_res = asyncio.run(
        extract_and_verify_facts(reader, llm, store, config)  # type: ignore[arg-type]
    )
    assert isinstance(ext_res, ContextualFactResult)
    assert isinstance(ver_res, VerificationBatchResult)
    assert ext_res.collection_id == "col-b3"
    assert ext_res.facts_extracted == 3
    assert ext_res.duplicates_skipped == 2
    assert any("unrequested page 99" in w for w in ext_res.warnings)

    # All newly generated LLM facts keep LLM extraction_method distinct from deterministic.
    assert all(is_llm_extracted_fact(f) for f in ext_res.facts)
    assert all(f.verification_status == "unverified" for f in ext_res.facts)
    assert {f.extraction_method for f in ext_res.facts} == {
        "llm_date_deadline",
        "llm_obligation",
        "llm_condition",
    }

    # Verify both deterministic + LLM facts became verified cleanly via deterministic evidence check.
    assert ver_res.facts_evaluated == 4
    assert ver_res.verified_count == 4
    assert ver_res.rejected_count == 0
    assert ver_res.unverified_count == 0

    merged = list(store.iter_merged_facts(reader))
    assert len(merged) == 4
    assert all(f.verification_status == "verified" for f in merged)
    assert any(f.fact_id == "det-rev-1" and not is_llm_extracted_fact(f) for f in merged)


def test_b3_verification_rules_grounding_mismatches_rejections_and_conservatism(
    tmp_path: Path,
) -> None:
    page = PageRecord(
        collection_id="col-ver",
        document_id="doc-1",
        page_number=2,
        status="processed",
        text=(
            "Q4 gross margin reached\n"
            "14.5% (+250 bps YoY) while operating lease cap was $120 million.\n"
            "Closing deadline is March 31, 2025. Contingent fee limit is 500."
        ),
        extraction_method="pymupdf",
    )

    # 1. Whitespace-normalized evidence across newline verifies cleanly.
    ok_fact = FactRecord(
        collection_id="col-ver",
        document_id="doc-1",
        page_number=2,
        fact_id="f-ok-ws",
        evidence_text="Q4 gross margin reached 14.5% (+250 bps YoY)",
        raw_value="14.5%",
        normalized_value="14.5",
        unit="%",
        extraction_method="llm_numerical",
    )
    assert verify_fact_record(ok_fact, page)[0] == "verified"

    # 2. Fabricated quote absent from processed page -> rejected!
    fab_fact = FactRecord(
        collection_id="col-ver",
        document_id="doc-1",
        page_number=2,
        fact_id="f-fab",
        evidence_text="Senior debt was refinanced at $999 billion in Tokyo.",
        raw_value="$999 billion",
        normalized_value="999000000000",
        unit="USD",
        extraction_method="llm_financial_amount",
    )
    assert verify_fact_record(fab_fact, page)[0] == "rejected"

    # 3. Paraphrased high-overlap quote without direct substring -> conservative unverified!
    paraphrase_fact = FactRecord(
        collection_id="col-ver",
        document_id="doc-1",
        page_number=2,
        fact_id="f-para",
        evidence_text="gross margin Q4 14.5% reached operating lease",
        raw_value="14.5%",
        normalized_value="14.5",
        unit="%",
        extraction_method="llm_numerical",
    )
    assert verify_fact_record(paraphrase_fact, page)[0] == "unverified"

    # 4. Numerical value mismatch ($150 million vs $120 million in quote) -> rejected!
    num_mismatch = FactRecord(
        collection_id="col-ver",
        document_id="doc-1",
        page_number=2,
        fact_id="f-num-bad",
        evidence_text="operating lease cap was $120 million.",
        raw_value="$150 million",
        normalized_value="150000000",
        unit="USD",
        extraction_method="llm_financial_amount",
    )
    assert verify_fact_record(num_mismatch, page)[0] == "rejected"

    # 5. Wrong scale in normalized_value (120 vs $120 million) -> rejected!
    scale_mismatch = FactRecord(
        collection_id="col-ver",
        document_id="doc-1",
        page_number=2,
        fact_id="f-scale-bad",
        evidence_text="operating lease cap was $120 million.",
        raw_value="$120 million",
        normalized_value="120",
        unit="USD",
        extraction_method="llm_financial_amount",
    )
    assert verify_fact_record(scale_mismatch, page)[0] == "rejected"

    # 6. Conflicting currency unit (EUR vs $) -> rejected!
    unit_mismatch = FactRecord(
        collection_id="col-ver",
        document_id="doc-1",
        page_number=2,
        fact_id="f-unit-bad",
        evidence_text="operating lease cap was $120 million.",
        raw_value="$120 million",
        normalized_value="120000000",
        unit="EUR",
        extraction_method="llm_financial_amount",
    )
    assert verify_fact_record(unit_mismatch, page)[0] == "rejected"

    # 7. Missing explicit unit on ambiguous figure ("Contingent fee limit is 500.") -> conservative unverified!
    ambig_unit = FactRecord(
        collection_id="col-ver",
        document_id="doc-1",
        page_number=2,
        fact_id="f-ambig-unit",
        evidence_text="Contingent fee limit is 500.",
        raw_value="500",
        normalized_value="500",
        unit="USD",
        extraction_method="llm_financial_amount",
    )
    assert verify_fact_record(ambig_unit, page)[0] == "unverified"

    # 8. Date normalization match vs mismatch.
    good_date = FactRecord(
        collection_id="col-ver",
        document_id="doc-1",
        page_number=2,
        fact_id="f-date-ok",
        evidence_text="Closing deadline is March 31, 2025.",
        raw_value="March 31, 2025",
        normalized_value="2025-03-31",
        unit="date",
        extraction_method="llm_date_deadline",
    )
    bad_date = good_date.model_copy(
        update={"fact_id": "f-date-bad", "normalized_value": "2025-04-30"}
    )
    assert verify_fact_record(good_date, page)[0] == "verified"
    assert verify_fact_record(bad_date, page)[0] == "rejected"

    # 9. Missing or failed pages remain unverified.
    assert verify_fact_record(ok_fact, None)[0] == "unverified"
    failed_page = page.model_copy(update={"status": "failed"})
    assert verify_fact_record(ok_fact, failed_page)[0] == "unverified"

    # 10. TableRecord evidence + header unit/scale verifies cleanly.
    table_page = PageRecord(
        collection_id="col-ver",
        document_id="doc-1",
        page_number=3,
        status="processed",
        text="",
        extraction_method="pdfplumber",
    )
    tbl = TableRecord(
        collection_id="col-ver",
        document_id="doc-1",
        page_number=3,
        table_id="t1",
        rows=(("Line Item", "FY24 (USD in millions)"), ("EBITDA", "10 to 12 million")),
        extraction_method="pdfplumber",
    )
    tbl_fact = FactRecord(
        collection_id="col-ver",
        document_id="doc-1",
        page_number=3,
        fact_id="f-tbl-ok",
        evidence_text="EBITDA | 10 to 12 million",
        raw_value="10 to 12 million",
        normalized_value="10000000..12000000",
        unit="USD",
        extraction_method="deterministic",
    )
    assert verify_fact_record(tbl_fact, table_page, tables=(tbl,))[0] == "verified"


def test_b3_stale_page_hash_invalidation_and_reverification(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    repo = SqliteRepository(config.core)
    store = IntelligenceStore(config)

    det_v1 = FactRecord(
        collection_id="col-stale",
        document_id="doc-1",
        page_number=1,
        fact_id="det-cap-1",
        evidence_text="Senior leverage covenant max 3.5x.",
        raw_value="3.5x",
        normalized_value="3.5",
        unit="x",
        extraction_method="deterministic",
    )
    _seed(
        repo,
        "col-stale",
        [
            PageBundle(
                page=PageRecord(
                    collection_id="col-stale",
                    document_id="doc-1",
                    page_number=1,
                    status="processed",
                    text="Senior leverage covenant max 3.5x. Interest coverage min 2.0x.",
                    extraction_method="pymupdf",
                ),
                facts=(det_v1,),
            )
        ],
    )

    llm = _StubLLMClient(
        lambda prompt, model, schema, col_id: PageFactBatchResponse(
            facts=(
                ExtractedFactCandidate(
                    page_number=1,
                    category="condition",
                    evidence_text="Interest coverage min 2.0x.",
                    raw_value="2.0x",
                    normalized_value="2.0",
                    unit="x",
                    metric="interest coverage",
                ),
            )
        )
    )
    reader = SqliteCollectionReader("col-stale", config=config.core)
    _, ver1 = asyncio.run(extract_and_verify_facts(reader, llm, store, config))  # type: ignore[arg-type]
    assert ver1.verified_count == 2

    # Mutate page text without updating store yet: old evidence on det_v1 no longer exists!
    det_v2_false = det_v1.model_copy(update={"fact_id": "det-cap-1"})
    new_text = "Senior leverage covenant max 4.0x. Cash balance floor $10 million."
    repo.replace_page_bundle(
        PageBundle(
            page=PageRecord(
                collection_id="col-stale",
                document_id="doc-1",
                page_number=1,
                status="processed",
                text=new_text,
                extraction_method="pymupdf",
            ),
            facts=(det_v2_false,),
        )
    )

    # Before re-running B3, IntelligenceStore hash mismatch invalidates stale verification & hides stale LLM fact.
    stale_report = store.find_stale_facts(reader)
    assert "det-cap-1" in stale_report.stale_verification_fact_ids
    assert len(stale_report.stale_llm_fact_ids) == 1
    pre_merged = list(store.iter_merged_facts(reader))
    assert len(pre_merged) == 1
    assert pre_merged[0].fact_id == "det-cap-1"
    assert pre_merged[0].verification_status == "unverified"

    # Re-running verify_collection_facts invalidates stale hash and rejects old false evidence against new page!
    ver2 = verify_collection_facts(reader, store, config)
    assert ver2.stale_invalidated_count == 1
    assert ver2.rejected_count == 1
    assert ver2.outcomes[0].page_hash == compute_page_hash(new_text)

    # Now re-running contextual extraction re-extracts fresh LLM facts for the changed page cleanly.
    llm_v2 = _StubLLMClient(
        lambda prompt, model, schema, col_id: PageFactBatchResponse(
            facts=(
                ExtractedFactCandidate(
                    page_number=1,
                    category="financial_amount",
                    evidence_text="Cash balance floor $10 million.",
                    raw_value="$10 million",
                    normalized_value="10000000",
                    unit="USD",
                    metric="cash balance floor",
                ),
            )
        )
    )
    ext2, ver3 = asyncio.run(extract_and_verify_facts(reader, llm_v2, store, config))  # type: ignore[arg-type]
    assert ext2.facts_extracted == 1
    assert ver3.verified_count == 1
    assert ver3.rejected_count == 1


def test_b3_empty_failed_pages_bounded_batching_and_isolation(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    repo = SqliteRepository(config.core)
    store = IntelligenceStore(config)

    # Seed col-batch with:
    # - p.1: empty blank processed page (skipped)
    # - p.2: failed page (skipped safely)
    # - p.3..p.6: 4 valid pages processed in bounded batches (pages_per_batch=2 -> 2 doc-1 requests)
    # - doc-2 p.1: oversized page split cleanly across 2 batches (max_chars_per_batch=220)
    bundles = [
        PageBundle(
            page=PageRecord(
                collection_id="col-batch",
                document_id="doc-1",
                page_number=1,
                status="processed",
                text="   \n  ",
                extraction_method="pymupdf",
            )
        ),
        PageBundle(
            page=PageRecord(
                collection_id="col-batch",
                document_id="doc-1",
                page_number=2,
                status="failed",
                text="",
                extraction_method=None,
            )
        ),
        *(
            PageBundle(
                page=PageRecord(
                    collection_id="col-batch",
                    document_id="doc-1",
                    page_number=pnum,
                    status="processed",
                    text=f"Doc1 Page {pnum} covenant limit is ${pnum * 10} million.",
                    extraction_method="pymupdf",
                )
            )
            for pnum in range(3, 7)
        ),
        PageBundle(
            page=PageRecord(
                collection_id="col-batch",
                document_id="doc-2",
                page_number=1,
                status="processed",
                text=(
                    "Line A treasury reserve requirement is $5 million minimum balance.\n" * 6
                ),
                extraction_method="pymupdf",
            )
        ),
    ]
    _seed(
        repo,
        "col-batch",
        bundles,
        docs=[
            DocumentRecord(collection_id="col-batch", document_id="doc-1", source_path="/tmp/d1.pdf", page_count=6),
            DocumentRecord(collection_id="col-batch", document_id="doc-2", source_path="/tmp/d2.pdf", page_count=1),
        ],
    )
    # Other collection under same store must remain completely isolated.
    _seed(
        repo,
        "col-other",
        [
            PageBundle(
                page=PageRecord(
                    collection_id="col-other",
                    document_id="doc-x",
                    page_number=1,
                    status="processed",
                    text="Other collection revenue was $77 million.",
                    extraction_method="pymupdf",
                )
            )
        ],
    )

    def _dynamic_extractor(
        prompt: str,
        model: str,
        schema: Any,
        col_id: str | None,
    ) -> PageFactBatchResponse:
        del model, schema, col_id
        # Emit at most one fact matching the text present in that batch.
        items: list[ExtractedFactCandidate] = []
        for pnum in range(3, 7):
            marker = f"Doc1 Page {pnum} covenant limit is ${pnum * 10} million."
            if marker in prompt:
                items.append(
                    ExtractedFactCandidate(
                        page_number=pnum,
                        category="financial_amount",
                        evidence_text=marker,
                        raw_value=f"${pnum * 10} million",
                        normalized_value=str(pnum * 10_000_000),
                        unit="USD",
                    )
                )
        if "treasury reserve requirement is $5 million" in prompt:
            items.append(
                ExtractedFactCandidate(
                    page_number=1,
                    category="financial_amount",
                    evidence_text="Line A treasury reserve requirement is $5 million minimum balance.",
                    raw_value="$5 million",
                    normalized_value="5000000",
                    unit="USD",
                )
            )
        return PageFactBatchResponse(facts=tuple(items))

    llm = _StubLLMClient(_dynamic_extractor)
    reader = SqliteCollectionReader("col-batch", config=config.core)

    ext = asyncio.run(
        extract_contextual_facts(
            reader,
            llm,  # type: ignore[arg-type]
            store,
            config,
            pages_per_batch=2,
            max_chars_per_batch=220,
        )
    )
    assert ext.pages_inspected == 7
    assert ext.pages_extracted == 5
    assert ext.pages_skipped_empty_or_failed == 2
    assert ext.failed_pages == ("doc-1:2",)
    assert ext.facts_extracted == 5
    # doc-1 had 4 pages across 2 batches (pages 3-4, pages 5-6) and doc-2 oversized page split cleanly (>=2 calls).
    assert len(llm.prompts) >= 4
    assert all(len(p) < 1200 for p in llm.prompts)

    # Second run skips fresh pages without calling LLM again.
    llm.prompts.clear()
    ext_rerun = asyncio.run(
        extract_contextual_facts(reader, llm, store, config)  # type: ignore[arg-type]
    )
    assert llm.prompts == []
    assert ext_rerun.pages_skipped_fresh == 5

    # Verify col-other remains completely isolated.
    other_reader = SqliteCollectionReader("col-other", config=config.core)
    assert list(store.iter_merged_facts(other_reader)) == []

    # Empty collection makes zero LLM calls.
    _seed(
        repo,
        "col-empty",
        [],
        docs=[DocumentRecord(collection_id="col-empty", document_id="d0", source_path="/tmp/d0.pdf", page_count=0)],
    )
    empty_res = asyncio.run(
        extract_contextual_facts(
            SqliteCollectionReader("col-empty", config=config.core),
            llm,  # type: ignore[arg-type]
            store,
            config,
        )
    )
    assert empty_res.pages_inspected == 0
    assert llm.prompts == []


def test_b3_failed_llm_extraction_error_handling(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    repo = SqliteRepository(config.core)
    store = IntelligenceStore(config)
    _seed(
        repo,
        "col-err",
        [
            PageBundle(
                page=PageRecord(
                    collection_id="col-err",
                    document_id="doc-1",
                    page_number=1,
                    status="processed",
                    text="Debt limit $50 million.",
                    extraction_method="pymupdf",
                )
            )
        ],
    )
    reader = SqliteCollectionReader("col-err", config=config.core)

    def _provider_fail(*args: object) -> None:
        raise OpenAIProviderError("Simulated OpenAI 500")

    failing_llm = _StubLLMClient(_provider_fail)
    with pytest.raises(FactExtractionError):
        asyncio.run(
            extract_contextual_facts(reader, failing_llm, store, config)  # type: ignore[arg-type]
        )

    # skip_failed_batches=True surfaces warning cleanly without crashing.
    graceful = asyncio.run(
        extract_contextual_facts(
            reader,
            failing_llm,  # type: ignore[arg-type]
            store,
            config,
            skip_failed_batches=True,
        )
    )
    assert graceful.facts_extracted == 0
    assert any("Skipped failed LLM extraction batch" in w for w in graceful.warnings)

    # Auth errors never get swallowed even with skip_failed_batches=True.
    def _auth_fail(*args: object) -> None:
        raise OpenAIAuthenticationError("Bad key")

    with pytest.raises(OpenAIAuthenticationError):
        asyncio.run(
            extract_contextual_facts(
                reader,
                _StubLLMClient(_auth_fail),  # type: ignore[arg-type]
                store,
                config,
                skip_failed_batches=True,
            )
        )


def test_b31_evidence_association_entity_period_and_condition() -> None:
    page = PageRecord(
        collection_id="col-assoc",
        document_id="doc-fin",
        page_number=1,
        status="processed",
        text=(
            "- Acme Corp revenue was $100 million in FY2024 subject to audit review.\n"
            "- Beta Ltd revenue was $200 million in FY2025.\n"
            "Guidance note: discretionary capital expenditure remains subject to board approval."
        ),
        extraction_method="pymupdf",
    )

    # 1. Correct entity + numerical value + period + condition within evidence_text -> verified.
    acme_ok = FactRecord(
        collection_id="col-assoc",
        document_id="doc-fin",
        page_number=1,
        fact_id="f-acme-ok",
        evidence_text="Acme Corp revenue was $100 million in FY2024 subject to audit review.",
        raw_value="$100 million",
        normalized_value="100000000",
        unit="USD",
        entity="Acme Corp",
        period="FY2024",
        condition="subject to audit review",
        extraction_method="llm_financial_amount",
    )
    assert verify_fact_record(acme_ok, page)[0] == "verified"

    beta_ok = FactRecord(
        collection_id="col-assoc",
        document_id="doc-fin",
        page_number=1,
        fact_id="f-beta-ok",
        evidence_text="Beta Ltd revenue was $200 million in FY2025.",
        raw_value="$200 million",
        normalized_value="200000000",
        unit="USD",
        entity="Beta Ltd",
        period="FY2025",
        extraction_method="llm_financial_amount",
    )
    assert verify_fact_record(beta_ok, page)[0] == "verified"

    # 2. Wrong entity associated with otherwise valid numerical value -> MUST stay unverified.
    beta_wrong_val = FactRecord(
        collection_id="col-assoc",
        document_id="doc-fin",
        page_number=1,
        fact_id="f-beta-100m",
        evidence_text="Acme Corp revenue was $100 million in FY2024 subject to audit review.",
        raw_value="$100 million",
        normalized_value="100000000",
        unit="USD",
        entity="Beta Ltd",
        extraction_method="llm_financial_amount",
    )
    assert verify_fact_record(beta_wrong_val, page)[0] == "unverified"

    # Even if two bullet sentences are copied together into one evidence_text, swapped entity + value stays unverified.
    two_sentence_swap = FactRecord(
        collection_id="col-assoc",
        document_id="doc-fin",
        page_number=1,
        fact_id="f-beta-two-sent",
        evidence_text=(
            "- Acme Corp revenue was $100 million in FY2024 subject to audit review.\n"
            "- Beta Ltd revenue was $200 million in FY2025."
        ),
        raw_value="$100 million",
        normalized_value="100000000",
        unit="USD",
        entity="Beta Ltd",
        extraction_method="llm_financial_amount",
    )
    assert verify_fact_record(two_sentence_swap, page)[0] == "unverified"

    # Non-existent entity absent from entire page -> rejected.
    ghost_entity = acme_ok.model_copy(update={"fact_id": "f-ghost", "entity": "Gamma Holdings"})
    assert verify_fact_record(ghost_entity, page)[0] == "rejected"

    # 3. Ambiguous short evidence quote (entity only on header elsewhere on page) -> unverified, NOT rejected.
    header_page = PageRecord(
        collection_id="col-assoc",
        document_id="doc-fin",
        page_number=2,
        status="processed",
        text="Acme Corp Annual Highlights\nRevenue was $100 million.",
        extraction_method="pymupdf",
    )
    short_quote_fact = FactRecord(
        collection_id="col-assoc",
        document_id="doc-fin",
        page_number=2,
        fact_id="f-short-quote",
        evidence_text="Revenue was $100 million.",
        raw_value="$100 million",
        normalized_value="100000000",
        unit="USD",
        entity="Acme Corp",
        extraction_method="llm_financial_amount",
    )
    assert verify_fact_record(short_quote_fact, header_page)[0] == "unverified"

    # 4. Reporting period swaps across page vs nonexistent periods.
    wrong_period = acme_ok.model_copy(update={"fact_id": "f-wrong-period", "period": "FY2025"})
    assert verify_fact_record(wrong_period, page)[0] == "unverified"

    fake_period = acme_ok.model_copy(update={"fact_id": "f-fake-period", "period": "FY2030"})
    assert verify_fact_record(fake_period, page)[0] == "rejected"

    # 5. Condition explicitly supported in quote vs ambiguous condition elsewhere on page vs absent.
    ambiguous_cond = FactRecord(
        collection_id="col-assoc",
        document_id="doc-fin",
        page_number=1,
        fact_id="f-ambig-cond",
        evidence_text="Beta Ltd revenue was $200 million in FY2025.",
        raw_value="$200 million",
        normalized_value="200000000",
        unit="USD",
        entity="Beta Ltd",
        period="FY2025",
        condition="subject to board approval",
        extraction_method="llm_financial_amount",
    )
    assert verify_fact_record(ambiguous_cond, page)[0] == "unverified"

    absent_cond = beta_ok.model_copy(
        update={"fact_id": "f-absent-cond", "condition": "unless terminated by merger"}
    )
    assert verify_fact_record(absent_cond, page)[0] == "rejected"