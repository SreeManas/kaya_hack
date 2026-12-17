"""Offline unit and integration tests for Sprint B4.1 hierarchical summarization."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from core.config import Config
from core.models import (
    ChunkRecord,
    DocumentRecord,
    FactRecord,
    PageRecord,
    ProcessingCoverage,
    ProcessingError,
    TableRecord,
)
from intelligence import (
    CitationRef,
    CollectionSummaryReport,
    IntelligenceConfig,
    IntelligenceStore,
    SummarizationError,
    SummaryClaim,
    VerificationOutcome,
    summarize_collection,
)
from intelligence.llm_client import (
    ChatGenerationResult,
    OpenAIAuthenticationError,
    OpenAIProviderError,
)
from intelligence.store import compute_page_hash
from intelligence.summarization import (
    _PageBatchSummaryResponse,
    _RawSummaryCitation,
    _RawSummaryClaim,
    _ReduceClaimsResponse,
    _ReducedClaimDraft,
    _reduce_claims_hierarchically,
)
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


class _StubSummarizerLLM:
    """Mocked OpenAIClient recording bounded prompts, operations, and structured calls."""

    def __init__(
        self,
        handler: Callable[[str, str, type[BaseModel] | None], Any],
        *,
        model: str = "gpt-4.1-mini",
    ) -> None:
        self._handler = handler
        self._model = model
        self.calls: list[dict[str, Any]] = []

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
        del system_prompt, temperature, max_output_tokens, json_object, collection_id, metadata
        chosen_model = model or self._model
        self.calls.append(
            {
                "operation": operation,
                "prompt": user_prompt,
                "schema": response_schema,
            }
        )
        parsed = self._handler(operation, user_prompt, response_schema)
        return ChatGenerationResult(
            text="{}",
            parsed=parsed,
            model=chosen_model,
            prompt_tokens=80,
            completion_tokens=30,
            total_tokens=110,
            estimated_cost_usd=0.0,
            usage_known=True,
            cost_known=True,
        )


def _seed(
    repo: SqliteRepository,
    collection_id: str,
    docs: list[DocumentRecord],
    bundles: list[PageBundle],
    errors: list[ProcessingError] | None = None,
) -> None:
    repo.register_collection(collection_id, documents=docs, errors=errors or ())
    for bundle in bundles:
        repo.replace_page_bundle(bundle)


def test_b41_empty_collection_makes_no_llm_calls(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    repo = SqliteRepository(config.core)
    store = IntelligenceStore(config)
    repo.ensure_collection("col-empty")

    llm = _StubSummarizerLLM(lambda *args: pytest.fail("LLM should not be called on empty collection"))
    reader = SqliteCollectionReader("col-empty", config=config.core)

    report = asyncio.run(summarize_collection(reader, llm, store, config))  # type: ignore[arg-type]
    assert report.collection_id == "col-empty"
    assert report.executive_claims == ()
    assert report.documents == ()
    assert report.fact_ledger == ()
    assert llm.calls == []
    assert any("no documents" in w.lower() for w in report.warnings)

    persisted = store.get_summary("col-empty")
    assert persisted == report


def test_b41_single_doc_verified_unverified_rejected_separation_and_reruns(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    repo = SqliteRepository(config.core)
    store = IntelligenceStore(config)

    page_text = (
        "FY2024 revenue reached $120 million.\n"
        "Closing deadline is 2025-03-31 unless waived in writing.\n"
        "Unverified estimate: projected headcount expansion of 15%."
    )
    f_verified = FactRecord(
        collection_id="col-s",
        document_id="doc-credit",
        page_number=1,
        fact_id="fact-rev-1",
        evidence_text="FY2024 revenue reached $120 million.",
        raw_value="$120 million",
        normalized_value="120000000",
        unit="USD",
        metric="revenue",
        period="FY2024",
        extraction_method="deterministic",
    )
    f_unverified = FactRecord(
        collection_id="col-s",
        document_id="doc-credit",
        page_number=1,
        fact_id="fact-headcount-2",
        evidence_text="Unverified estimate: projected headcount expansion of 15%.",
        raw_value="15%",
        normalized_value="15",
        unit="%",
        extraction_method="deterministic",
    )
    f_rejected = FactRecord(
        collection_id="col-s",
        document_id="doc-credit",
        page_number=1,
        fact_id="fact-bogus-3",
        evidence_text="Phantom debt ratio 99x.",
        raw_value="99x",
        normalized_value="99",
        unit="x",
        extraction_method="deterministic",
    )
    _seed(
        repo,
        "col-s",
        [DocumentRecord(collection_id="col-s", document_id="doc-credit", source_path="/docs/credit_agreement.pdf", page_count=2)],
        [
            PageBundle(
                page=PageRecord(
                    collection_id="col-s",
                    document_id="doc-credit",
                    page_number=1,
                    status="processed",
                    text=page_text,
                    extraction_method="pymupdf",
                ),
                facts=(f_verified, f_unverified, f_rejected),
            ),
            PageBundle(
                page=PageRecord(
                    collection_id="col-s",
                    document_id="doc-credit",
                    page_number=2,
                    status="failed",
                    text="",
                    extraction_method=None,
                )
            ),
        ],
    )

    page_hash = compute_page_hash(page_text)
    store.save_verifications(
        "col-s",
        [
            VerificationOutcome(
                collection_id="col-s",
                document_id="doc-credit",
                page_number=1,
                fact_id="fact-rev-1",
                status="verified",
                method="deterministic_check",
                rationale="Verified revenue fact",
                page_hash=page_hash,
            ),
            VerificationOutcome(
                collection_id="col-s",
                document_id="doc-credit",
                page_number=1,
                fact_id="fact-bogus-3",
                status="rejected",
                method="deterministic_check",
                rationale="Fabricated claim",
                page_hash=page_hash,
            ),
        ],
    )

    # Also store an obligation LLM fact (verified).
    llm_obligation = FactRecord(
        collection_id="col-s",
        document_id="doc-credit",
        page_number=1,
        fact_id="llm-deadline-1",
        evidence_text="Closing deadline is 2025-03-31 unless waived in writing.",
        raw_value="2025-03-31",
        normalized_value="2025-03-31",
        unit="date",
        condition="unless waived in writing",
        extraction_method="llm_date_deadline",
    )
    store.save_llm_facts("col-s", [llm_obligation], page_hashes={("doc-credit", 1): page_hash})
    store.save_verifications(
        "col-s",
        [
            VerificationOutcome(
                collection_id="col-s",
                document_id="doc-credit",
                page_number=1,
                fact_id="llm-deadline-1",
                status="verified",
                method="deterministic_check",
                rationale="Deadline verified",
                page_hash=page_hash,
            )
        ],
    )

    def _handler(op: str, prompt: str, schema: Any) -> Any:
        assert op == "summarization_map"
        assert "[REJECTED]" not in prompt
        assert "fact-bogus-3" not in prompt
        return _PageBatchSummaryResponse(
            claims=(
                _RawSummaryClaim(
                    text="FY2024 revenue totaled $120 million ahead of the 2025-03-31 deadline (unless waived in writing).",
                    citations=(
                        _RawSummaryCitation(
                            page_number=1,
                            quote="FY2024 revenue reached $120 million.",
                            fact_id="fact-rev-1",
                        ),
                        _RawSummaryCitation(
                            page_number=1,
                            quote="Closing deadline is 2025-03-31 unless waived in writing.",
                            fact_id="llm-deadline-1",
                        ),
                    ),
                    fact_ids=("fact-rev-1", "llm-deadline-1"),
                    is_verified=True,
                ),
                # LLM tries to mark unverified fact claim as verified -> summarizer MUST keep it unverified!
                _RawSummaryClaim(
                    text="Headcount expansion is projected at 15%.",
                    citations=(
                        _RawSummaryCitation(
                            page_number=1,
                            quote="Unverified estimate: projected headcount expansion of 15%.",
                            fact_id="fact-headcount-2",
                        ),
                    ),
                    fact_ids=("fact-headcount-2",),
                    is_verified=True,
                ),
                # Claim attempting to cite rejected fact -> dropped!
                _RawSummaryClaim(
                    text="Phantom debt ratio reached 99x.",
                    citations=(
                        _RawSummaryCitation(
                            page_number=1,
                            quote="Phantom debt ratio 99x.",
                            fact_id="fact-bogus-3",
                        ),
                    ),
                    fact_ids=("fact-bogus-3",),
                    is_verified=True,
                ),
                # Duplicate claim -> merged cleanly!
                _RawSummaryClaim(
                    text="FY2024 revenue totaled $120 million ahead of the 2025-03-31 deadline (unless waived in writing).",
                    citations=(
                        _RawSummaryCitation(
                            page_number=1,
                            quote="FY2024 revenue reached $120 million.",
                            fact_id="fact-rev-1",
                        ),
                    ),
                    fact_ids=("fact-rev-1",),
                    is_verified=True,
                ),
                # Invalid page number -> ignored!
                _RawSummaryClaim(
                    text="Invented p.99 claim.",
                    citations=(_RawSummaryCitation(page_number=99, quote="Invented"),),
                ),
            )
        )

    llm = _StubSummarizerLLM(_handler)
    reader = SqliteCollectionReader("col-s", config=config.core)

    report = asyncio.run(summarize_collection(reader, llm, store, config))  # type: ignore[arg-type]
    assert report.collection_id == "col-s"
    assert len(report.documents) == 1
    doc_sum = report.documents[0]
    assert doc_sum.display_name == "credit_agreement.pdf"
    assert "1 processed page(s)" in doc_sum.coverage_note
    assert "1 failed page(s)" in doc_sum.coverage_note
    assert "1 rejected fact(s) excluded" in doc_sum.coverage_note

    # Only 2 claims survive: 1 verified (deduplicated) + 1 labeled unverified!
    assert len(doc_sum.claims) == 2
    verified_claim = doc_sum.claims[0]
    unverified_claim = doc_sum.claims[1]
    assert verified_claim.verification_status == "verified"
    assert set(verified_claim.fact_ids) == {"fact-rev-1", "llm-deadline-1"}
    assert unverified_claim.verification_status == "unverified"
    assert unverified_claim.text.startswith("[Unverified]")

    # Separate fact ledger preserves all verified + unverified numerical/date/condition facts, never rejected!
    ledger_ids = {f.fact_id for f in report.fact_ledger}
    assert ledger_ids == {"fact-rev-1", "fact-headcount-2", "llm-deadline-1"}
    assert "fact-bogus-3" not in ledger_ids
    assert any("Failed source page doc-credit p.2" in w for w in report.warnings)

    # Persisted report round-trips identically; rerun uses cache without LLM call.
    reloaded = store.get_summary("col-s")
    assert reloaded == report

    llm.calls.clear()
    cached_rerun = asyncio.run(summarize_collection(reader, llm, store, config))  # type: ignore[arg-type]
    assert cached_rerun == report
    assert llm.calls == []

    # Updating verification status invalidates cache and re-summarizes cleanly.
    store.save_verifications(
        "col-s",
        [
            VerificationOutcome(
                collection_id="col-s",
                document_id="doc-credit",
                page_number=1,
                fact_id="fact-headcount-2",
                status="verified",
                method="deterministic_check",
                rationale="Now verified",
                page_hash=page_hash,
            )
        ],
    )
    rebuilt = asyncio.run(summarize_collection(reader, llm, store, config))  # type: ignore[arg-type]
    assert len(llm.calls) == 1
    assert all(c.verification_status == "verified" for c in rebuilt.documents[0].claims)


def test_b41_multi_document_hierarchical_reduction_preserves_provenance(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    repo = SqliteRepository(config.core)
    store = IntelligenceStore(config)

    docs = [
        DocumentRecord(collection_id="col-multi", document_id=f"doc-{d}", source_path=f"/docs/doc_{d}.pdf", page_count=1)
        for d in range(1, 5)
    ]
    bundles = []
    outcomes = []
    for d in range(1, 5):
        text = f"Doc {d} EBITDA was ${d * 10} million payable on 2025-06-0{d}."
        fid = f"fact-d{d}"
        fact = FactRecord(
            collection_id="col-multi",
            document_id=f"doc-{d}",
            page_number=1,
            fact_id=fid,
            evidence_text=text,
            raw_value=f"${d * 10} million",
            normalized_value=str(d * 10_000_000),
            unit="USD",
            extraction_method="deterministic",
        )
        bundles.append(
            PageBundle(
                page=PageRecord(
                    collection_id="col-multi",
                    document_id=f"doc-{d}",
                    page_number=1,
                    status="processed",
                    text=text,
                    extraction_method="pymupdf",
                ),
                facts=(fact,),
            )
        )
        outcomes.append(
            VerificationOutcome(
                collection_id="col-multi",
                document_id=f"doc-{d}",
                page_number=1,
                fact_id=fid,
                status="verified" if d != 4 else "unverified",
                method="deterministic_check",
                rationale="Check",
                page_hash=compute_page_hash(text),
            )
        )

    _seed(repo, "col-multi", docs, bundles)
    store.save_verifications("col-multi", outcomes)

    def _handler(op: str, prompt: str, schema: Any) -> Any:
        if op == "summarization_map":
            for d in range(1, 5):
                marker = f"Doc {d} EBITDA was ${d * 10} million payable on 2025-06-0{d}."
                if marker in prompt:
                    return _PageBatchSummaryResponse(
                        claims=(
                            _RawSummaryClaim(
                                text=f"Doc {d} EBITDA reached ${d * 10}M due 2025-06-0{d}.",
                                citations=(
                                    _RawSummaryCitation(
                                        page_number=1,
                                        quote=marker,
                                        fact_id=f"fact-d{d}",
                                    ),
                                ),
                                fact_ids=(f"fact-d{d}",),
                                is_verified=(d != 4),
                            ),
                        )
                    )
        assert op == "summarization_collection_reduce"
        # Combine claims inside each reduce batch.
        if "[0]" in prompt and "[1]" in prompt:
            return _ReduceClaimsResponse(
                claims=(
                    _ReducedClaimDraft(
                        text="Combined verified/period summary of documents in batch.",
                        source_claim_indices=(0, 1),
                    ),
                )
            )
        return _ReduceClaimsResponse(
            claims=(_ReducedClaimDraft(text="Executive reduced claim.", source_claim_indices=(0,)),)
        )

    llm = _StubSummarizerLLM(_handler)
    reader = SqliteCollectionReader("col-multi", config=config.core)

    # reduce_batch_size=2 across 4 docs forces multi-round hierarchical reduction!
    report = asyncio.run(
        summarize_collection(
            reader,
            llm,  # type: ignore[arg-type]
            store,
            config,
            reduce_batch_size=2,
            max_executive_claims=2,
        )
    )

    ops = [c["operation"] for c in llm.calls]
    assert ops.count("summarization_map") == 4
    # Level 1 reduces [doc1, doc2] and [doc3, doc4] (2 calls); Level 2 combines if > max_executive_claims or finishes cleanly.
    assert ops.count("summarization_collection_reduce") >= 2

    assert len(report.executive_claims) >= 1
    # Verify provenance (document_ids, page_numbers, and all 4 fact_ids) survived reduction!
    exec_fact_ids = {fid for c in report.executive_claims for fid in c.fact_ids}
    exec_docs = {cit.document_id for c in report.executive_claims for cit in c.citations}
    assert exec_fact_ids == {"fact-d1", "fact-d2", "fact-d3", "fact-d4"}
    assert exec_docs == {"doc-1", "doc-2", "doc-3", "doc-4"}

    # Claim merging doc-3 (verified) + doc-4 (unverified) MUST remain unverified!
    by_fids = {tuple(sorted(c.fact_ids)): c for c in report.executive_claims}
    assert by_fids[("fact-d1", "fact-d2")].verification_status == "verified"
    assert by_fids[("fact-d3", "fact-d4")].verification_status == "unverified"
    assert by_fids[("fact-d3", "fact-d4")].text.startswith("[Unverified]")


def test_b41_large_synthetic_collection_bounded_prompts_and_errors(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    store = IntelligenceStore(config)

    # Synthetic streaming reader over 8 documents x 8 pages = 64 pages without loading corpus into one prompt.
    num_docs = 8
    pages_per_doc = 8
    docs = [
        DocumentRecord(
            collection_id="col-large",
            document_id=f"doc-{d:02d}",
            source_path=f"/bulk/doc_{d:02d}.pdf",
            page_count=pages_per_doc,
        )
        for d in range(1, num_docs + 1)
    ]

    class _StreamingSyntheticReader:
        def __init__(self) -> None:
            self._pages = {
                (f"doc-{d:02d}", p): PageRecord(
                    collection_id="col-large",
                    document_id=f"doc-{d:02d}",
                    page_number=p,
                    status="processed",
                    text=f"Document {d} Page {p} contractual obligation: remit ${d * 100 + p} thousand by 2025-12-01.",
                    extraction_method="pymupdf",
                )
                for d in range(1, num_docs + 1)
                for p in range(1, pages_per_doc + 1)
            }
            self._facts = {
                f"doc-{d:02d}": [
                    FactRecord(
                        collection_id="col-large",
                        document_id=f"doc-{d:02d}",
                        page_number=p,
                        fact_id=f"f-{d:02d}-{p:02d}",
                        evidence_text=f"Document {d} Page {p} contractual obligation: remit ${d * 100 + p} thousand by 2025-12-01.",
                        raw_value=f"${d * 100 + p} thousand",
                        normalized_value=str((d * 100 + p) * 1000),
                        unit="USD",
                        extraction_method="deterministic",
                    )
                    for p in range(1, pages_per_doc + 1)
                ]
                for d in range(1, num_docs + 1)
            }

        @property
        def collection_id(self) -> str:
            return "col-large"

        def iter_documents(self) -> Iterator[DocumentRecord]:
            yield from docs

        def iter_pages(self, *, document_id: str | None = None) -> Iterator[PageRecord]:
            for (d_id, _), pg in sorted(self._pages.items()):
                if document_id is None or d_id == document_id:
                    yield pg

        def get_page(self, document_id: str, page_number: int) -> PageRecord:
            return self._pages[(document_id, page_number)]

        def iter_tables(self, *, document_id: str | None = None) -> Iterator[TableRecord]:
            return iter(())

        def iter_facts(self, *, document_id: str | None = None) -> Iterator[FactRecord]:
            for d_id, flist in sorted(self._facts.items()):
                if document_id is None or d_id == document_id:
                    yield from flist

        def iter_chunks(self, *, document_id: str | None = None) -> Iterator[ChunkRecord]:
            for (d_id, p_num), pg in sorted(self._pages.items()):
                if document_id is None or d_id == document_id:
                    yield ChunkRecord(
                        collection_id="col-large",
                        document_id=d_id,
                        page_number=p_num,
                        chunk_id=f"ch-{d_id}-{p_num}",
                        chunk_index=0,
                        text=pg.text,
                    )

        def iter_errors(self) -> Iterator[ProcessingError]:
            return iter(())

        def get_coverage(self) -> ProcessingCoverage:
            return ProcessingCoverage(
                documents_total=num_docs,
                documents_without_page_count=0,
                pages_total=num_docs * pages_per_doc,
                pages_processed=num_docs * pages_per_doc,
                pages_failed=0,
            )

    def _bulk_handler(op: str, prompt: str, schema: Any) -> Any:
        # Assert every single prompt stays strictly bounded (never the full 64-page corpus!).
        assert len(prompt) < 3500
        if op == "summarization_map":
            import re

            matches = re.findall(r"fact_id=(f-\d+-\d+)", prompt)
            first_fid = matches[0] if matches else None
            first_page = int(first_fid.split("-")[2]) if first_fid else 1
            first_doc = int(first_fid.split("-")[1]) if first_fid else 1
            quote = f"Document {first_doc} Page {first_page} contractual obligation: remit ${first_doc * 100 + first_page} thousand by 2025-12-01."
            return _PageBatchSummaryResponse(
                claims=(
                    _RawSummaryClaim(
                        text=f"Doc {first_doc} p.{first_page} obligation ${first_doc * 100 + first_page}k due 2025-12-01.",
                        citations=(
                            _RawSummaryCitation(
                                page_number=first_page,
                                quote=quote,
                                fact_id=first_fid,
                            ),
                        ),
                        fact_ids=(first_fid,) if first_fid else (),
                        is_verified=False,
                    ),
                )
            )
        import re

        idxs = tuple(int(m) for m in re.findall(r"^\[(\d+)\]", prompt, flags=re.MULTILINE))
        doc_tags = ",".join(sorted(set(re.findall(r"doc-\d+", prompt)))) or "col"
        return _ReduceClaimsResponse(
            claims=(
                _ReducedClaimDraft(
                    text=f"[Unverified] Summary for {doc_tags} covering claims {idxs[0]}..{idxs[-1]}.",
                    source_claim_indices=idxs,
                ),
            )
        )

    bulk_reader = _StreamingSyntheticReader()
    llm = _StubSummarizerLLM(_bulk_handler)

    report = asyncio.run(
        summarize_collection(
            bulk_reader,
            llm,  # type: ignore[arg-type]
            store,
            config,
            pages_per_batch=2,
            max_chars_per_batch=1500,
            reduce_batch_size=3,
            max_claims_per_document=2,
            max_executive_claims=3,
        )
    )
    assert len(report.documents) == 8
    assert len(report.fact_ledger) == 64
    assert len(report.executive_claims) <= 3
    ops = [c["operation"] for c in llm.calls]
    assert ops.count("summarization_map") == 32  # 8 docs * (8 / 2 pages)
    assert ops.count("summarization_doc_reduce") >= 8
    assert ops.count("summarization_collection_reduce") >= 2
    # Every executive-represented fact_id from map survived compression across levels (8 docs * 4 map batches = 32).
    exec_fids = {fid for c in report.executive_claims for fid in c.fact_ids}
    assert len(exec_fids) == 32

    # Failure handling: transient provider errors raise SummarizationError; auth errors propagate cleanly.
    fail_llm = _StubSummarizerLLM(lambda *a: (_ for _ in ()).throw(OpenAIProviderError("502 Bad Gateway")))
    with pytest.raises(SummarizationError):
        asyncio.run(summarize_collection(bulk_reader, fail_llm, store, config, force_rebuild=True))  # type: ignore[arg-type]

    auth_llm = _StubSummarizerLLM(lambda *a: (_ for _ in ()).throw(OpenAIAuthenticationError("Bad key")))
    with pytest.raises(OpenAIAuthenticationError):
        asyncio.run(summarize_collection(bulk_reader, auth_llm, store, config, force_rebuild=True))  # type: ignore[arg-type]


def test_b411_non_shrinking_reduction_preserves_all_claims_citations_fact_ids_and_factless_claims(
    tmp_path: Path,
) -> None:
    """Verify reduction preserves all claims/provenance without truncating to target_max_claims."""
    config = _make_config(tmp_path)
    repo = SqliteRepository(config.core)
    store = IntelligenceStore(config)

    # 1. End-to-end non-shrinking reduction with 4 distinct documents & target max_executive_claims=2.
    docs = [
        DocumentRecord(
            collection_id="col-preserve",
            document_id=f"doc-{i}",
            source_path=f"/docs/doc_{i}.pdf",
            page_count=1,
        )
        for i in range(1, 5)
    ]
    bundles = []
    outcomes = []
    for i in range(1, 5):
        text = f"Clause {i}: Obligation amount ${i * 50} million due 2025-07-0{i}."
        fid = f"fact-pres-{i}"
        bundles.append(
            PageBundle(
                page=PageRecord(
                    collection_id="col-preserve",
                    document_id=f"doc-{i}",
                    page_number=1,
                    status="processed",
                    text=text,
                    extraction_method="pymupdf",
                ),
                facts=(
                    FactRecord(
                        collection_id="col-preserve",
                        document_id=f"doc-{i}",
                        page_number=1,
                        fact_id=fid,
                        evidence_text=text,
                        raw_value=f"${i * 50} million",
                        normalized_value=str(i * 50_000_000),
                        unit="USD",
                        extraction_method="deterministic",
                    ),
                ),
            )
        )
        outcomes.append(
            VerificationOutcome(
                collection_id="col-preserve",
                document_id=f"doc-{i}",
                page_number=1,
                fact_id=fid,
                status="verified" if i <= 2 else "unverified",
                method="deterministic_check",
                rationale="Test verification",
                page_hash=compute_page_hash(text),
            )
        )

    _seed(repo, "col-preserve", docs, bundles)
    store.save_verifications("col-preserve", outcomes)

    def _non_shrinking_handler(op: str, prompt: str, schema: Any) -> Any:
        import re

        if op == "summarization_map":
            for i in range(1, 5):
                quote = f"Clause {i}: Obligation amount ${i * 50} million due 2025-07-0{i}."
                if quote in prompt:
                    return _PageBatchSummaryResponse(
                        claims=(
                            _RawSummaryClaim(
                                text=f"Doc {i} obligation ${i * 50}M due 2025-07-0{i}.",
                                citations=(
                                    _RawSummaryCitation(
                                        page_number=1,
                                        quote=quote,
                                        fact_id=f"fact-pres-{i}",
                                    ),
                                ),
                                fact_ids=(f"fact-pres-{i}",),
                                is_verified=(i <= 2),
                            ),
                        )
                    )
        assert op == "summarization_collection_reduce"
        # Non-shrinking reduction: returns 1 distinct draft per input index (zero compression).
        rows = re.findall(r"^\[(\d+)\]\s+\([^)]+\):\s+(.+)$", prompt, flags=re.MULTILINE)
        return _ReduceClaimsResponse(
            claims=tuple(
                _ReducedClaimDraft(text=line_text.strip(), source_claim_indices=(int(idx),))
                for idx, line_text in rows
            )
        )

    llm = _StubSummarizerLLM(_non_shrinking_handler)
    reader = SqliteCollectionReader("col-preserve", config=config.core)

    report = asyncio.run(
        summarize_collection(
            reader,
            llm,  # type: ignore[arg-type]
            store,
            config,
            reduce_batch_size=2,
            max_executive_claims=2,
        )
    )

    # All 4 claims must survive without truncation despite max_executive_claims=2!
    assert len(report.executive_claims) == 4
    preserved_fids = {fid for c in report.executive_claims for fid in c.fact_ids}
    preserved_cits = {(cit.document_id, cit.page_number, cit.quote) for c in report.executive_claims for cit in c.citations}
    assert preserved_fids == {"fact-pres-1", "fact-pres-2", "fact-pres-3", "fact-pres-4"}
    assert len(preserved_cits) == 4

    # 2. Direct reduction test: multiple claims WITHOUT fact_ids + mixed verified/unverified merge.
    claim_v = SummaryClaim(
        text="Verified revenue figure $100M.",
        citations=(
            CitationRef(
                collection_id="col-preserve",
                document_id="doc-1",
                page_number=1,
                quote="Verified revenue $100M",
                fact_id="f-v",
                verified_on_page=True,
            ),
        ),
        fact_ids=("f-v",),
        verification_status="verified",
    )
    claim_u = SummaryClaim(
        text="[Unverified] Unverified covenant note.",
        citations=(
            CitationRef(
                collection_id="col-preserve",
                document_id="doc-2",
                page_number=1,
                quote="Unverified covenant note",
                fact_id="f-u",
                verified_on_page=False,
            ),
        ),
        fact_ids=("f-u",),
        verification_status="unverified",
    )
    factless_1 = SummaryClaim(
        text="[Unverified] Narrative governance note A.",
        citations=(
            CitationRef(
                collection_id="col-preserve",
                document_id="doc-3",
                page_number=2,
                quote="Narrative governance note A",
                verified_on_page=False,
            ),
        ),
        fact_ids=(),
        verification_status="unverified",
    )
    factless_2 = SummaryClaim(
        text="[Unverified] Narrative governance note B.",
        citations=(
            CitationRef(
                collection_id="col-preserve",
                document_id="doc-4",
                page_number=3,
                quote="Narrative governance note B",
                verified_on_page=False,
            ),
        ),
        fact_ids=(),
        verification_status="unverified",
    )

    # Mock LLM merges [0, 1] on Round 1 (verified + unverified) and drops BOTH factless claims (2, 3),
    # then on Round 2 leaves [0] unmerged while again omitting BOTH factless claims -> non-shrinking exit!
    def _omitting_handler(op: str, prompt: str, schema: Any) -> Any:
        import re

        rows = re.findall(r"^\[(\d+)\]", prompt, flags=re.MULTILINE)
        indices = (0, 1) if len(rows) == 4 else (0,)
        return _ReduceClaimsResponse(
            claims=(
                _ReducedClaimDraft(
                    text="Combined revenue and covenant note.",
                    source_claim_indices=indices,
                ),
            )
        )

    reduced, _ = asyncio.run(
        _reduce_claims_hierarchically(
            claims=(claim_v, claim_u, factless_1, factless_2),
            llm=_StubSummarizerLLM(_omitting_handler),  # type: ignore[arg-type]
            collection_id="col-preserve",
            operation="summarization_collection_reduce",
            scope_label="test preserve",
            target_max_claims=1,
            reduce_batch_size=4,
            max_chars_per_batch=8000,
            model=None,
            max_output_tokens=1000,
            temperature=None,
            always_reduce_once=True,
        )
    )

    # Round 1 merges [0, 1] and preserves omitted factless_1 & factless_2 => 3 claims (> target_max_claims=1).
    # Round 2 sees no shrinkage (3 >= 3) and exits WITHOUT truncating factless_1 or factless_2!
    assert len(reduced) == 3
    all_cits = {(c.document_id, c.page_number, c.quote) for cl in reduced for c in cl.citations}
    assert all_cits == {
        ("doc-1", 1, "Verified revenue $100M"),
        ("doc-2", 1, "Unverified covenant note"),
        ("doc-3", 2, "Narrative governance note A"),
        ("doc-4", 3, "Narrative governance note B"),
    }
    all_fids = {fid for cl in reduced for fid in cl.fact_ids}
    assert all_fids == {"f-v", "f-u"}
    # Combined verified + unverified claim MUST remain unverified!
    combined_claim = next(cl for cl in reduced if "f-v" in cl.fact_ids)
    assert combined_claim.verification_status == "unverified"
    assert combined_claim.text.startswith("[Unverified]")


def test_b412_shared_provenance_different_meanings_both_survive() -> None:
    """Two semantically distinct claims sharing identical fact_id and citation must both survive."""
    shared_cit = CitationRef(
        collection_id="col-shared-prov",
        document_id="doc-fin",
        page_number=1,
        quote="Revenue was $100M, up 12% year over year.",
        fact_id="f-rev-shared",
        verified_on_page=True,
    )
    claim_a = SummaryClaim(
        text="Revenue was $100M.",
        citations=(shared_cit,),
        fact_ids=("f-rev-shared",),
        verification_status="verified",
    )
    claim_b = SummaryClaim(
        text="Revenue increased by 12%.",
        citations=(shared_cit,),
        fact_ids=("f-rev-shared",),
        verification_status="verified",
    )

    # Mock LLM drops Claim B (index 1), returning only Claim A (index 0).
    def _drop_claim_b_handler(op: str, prompt: str, schema: Any) -> Any:
        return _ReduceClaimsResponse(
            claims=(
                _ReducedClaimDraft(
                    text="Revenue was $100M.",
                    source_claim_indices=(0,),
                ),
            )
        )

    reduced, _ = asyncio.run(
        _reduce_claims_hierarchically(
            claims=(claim_a, claim_b),
            llm=_StubSummarizerLLM(_drop_claim_b_handler),  # type: ignore[arg-type]
            collection_id="col-shared-prov",
            operation="summarization_collection_reduce",
            scope_label="shared provenance test",
            target_max_claims=1,
            reduce_batch_size=4,
            max_chars_per_batch=8000,
            model=None,
            max_output_tokens=1000,
            temperature=None,
            always_reduce_once=True,
        )
    )

    texts = {c.text for c in reduced}
    assert texts == {"Revenue was $100M.", "Revenue increased by 12%."}
    for cl in reduced:
        assert cl.fact_ids == ("f-rev-shared",)
        assert cl.citations == (shared_cit,)
        assert cl.verification_status == "verified"
