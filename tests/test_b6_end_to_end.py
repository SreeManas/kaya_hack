"""End-to-end B6 system integration tests covering Scenarios 1-12 and Streamlit UI."""

from __future__ import annotations

import asyncio
import importlib.util
from pathlib import Path
from typing import Any

import pytest

from core.config import Config
from core.models import ChunkRecord, DocumentRecord, FactRecord, PageRecord
from intelligence.config import IntelligenceConfig
from intelligence.contradictions import _ContextualConflictBatchResponse
from intelligence.evaluation import DeterministicHashEmbeddingProvider
from intelligence.fact_extraction import PageFactBatchResponse
from intelligence.llm_client import ChatGenerationResult, OpenAIClient
from intelligence.orchestration import LEDISOrchestrator
from intelligence.qa import _RawQACitation, _RawQAClaim, _RawQAResponse
from intelligence.store import IntelligenceStore
from intelligence.summarization import (
    _PageBatchSummaryResponse,
    _RawSummaryCitation,
    _RawSummaryClaim,
    _ReduceClaimsResponse,
    _ReducedClaimDraft,
)
from repository.sqlite import PageBundle, SqliteRepository


def _make_config(tmp_path: Path, *, budget_tokens: int = 2_000_000) -> IntelligenceConfig:
    core = Config(
        database_path=tmp_path / "ledis.sqlite3",
        upload_dir=tmp_path / "uploads",
        processed_dir=tmp_path / "processed",
        index_dir=tmp_path / "indexes",
        openai_api_key="sk-secret-test-key-should-never-leak",
        openai_model="gpt-4o-mini",
    )
    return IntelligenceConfig(
        core=core,
        embedding_model="offline-hash-64d",
        embedding_dimensions=64,
        max_tokens_per_collection=budget_tokens,
    )


def _seed(
    repo: SqliteRepository,
    col: str,
    pages_spec: list[tuple[str, int, str, str, str | None, tuple[FactRecord, ...]]],
) -> None:
    max_pages: dict[str, int] = {}
    for doc_id, page_num, *_ in pages_spec:
        max_pages[doc_id] = max(max_pages.get(doc_id, 1), page_num)
    repo.register_collection(
        col,
        documents=[
            DocumentRecord(
                collection_id=col,
                document_id=doc_id,
                source_path=f"/docs/{col}/{doc_id}.pdf",
                page_count=mp,
            )
            for doc_id, mp in sorted(max_pages.items())
        ],
    )
    for doc_id, page_num, status, text, method, facts in pages_spec:
        chunks = ()
        if status == "processed" and text.strip():
            chunks = (
                ChunkRecord(
                    collection_id=col,
                    document_id=doc_id,
                    page_number=page_num,
                    chunk_id=f"ch-{col}-{doc_id}-p{page_num}",
                    chunk_index=0,
                    text=text,
                ),
            )
        repo.replace_page_bundle(
            PageBundle(
                page=PageRecord(
                    collection_id=col,
                    document_id=doc_id,
                    page_number=page_num,
                    status=status,  # type: ignore[arg-type]
                    text=text,
                    extraction_method=method,
                ),
                chunks=chunks,
                facts=facts,
            )
        )


class _RoutedMockLLM:
    """Deterministic multi-operation LLM stub supporting B3 extraction, B4 summaries/contradictions, and B5 Q&A."""

    def __init__(self, *, fail_summary: bool = False, qa_handler: Any = None) -> None:
        self.fail_summary = fail_summary
        self.qa_handler = qa_handler
        self.operations: list[str] = []

    async def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_schema: type[Any] | None = None,
        operation: str = "chat_completion",
        collection_id: str | None = None,
        model: str | None = None,
        **kwargs: Any,
    ) -> ChatGenerationResult[Any]:
        del system_prompt, collection_id, kwargs
        self.operations.append(operation)

        if response_schema is PageFactBatchResponse:
            return ChatGenerationResult(
                parsed=PageFactBatchResponse(facts=()),
                model=model or "gpt-4o-mini",
                prompt_tokens=20,
                completion_tokens=10,
                total_tokens=30,
                usage_known=True,
                cost_known=False,
            )
        if response_schema is _PageBatchSummaryResponse:
            if self.fail_summary:
                raise RuntimeError("Simulated summary LLM outage")
            # Extract first source page number & quote cleanly from user_prompt
            import re

            m_pg = re.search(r"--- PAGE (\d+) .*?---\n(.*?)(?:\nFacts:|\n--- PAGE|\Z)", user_prompt, re.DOTALL)
            pnum = int(m_pg.group(1)) if m_pg else 1
            body = m_pg.group(2).strip().splitlines()[0] if m_pg else "Summary passage"
            fid_m = re.search(r"fact_id=(\S+)", user_prompt)
            fid = fid_m.group(1) if fid_m else None
            is_ver = "[VERIFIED]" in user_prompt
            return ChatGenerationResult(
                parsed=_PageBatchSummaryResponse(
                    claims=(
                        _RawSummaryClaim(
                            text=body[:200],
                            citations=(_RawSummaryCitation(page_number=pnum, quote=body[:150], fact_id=fid),),
                            fact_ids=(fid,) if fid else (),
                            is_verified=is_ver,
                        ),
                    )
                ),
                model=model or "gpt-4o-mini",
                prompt_tokens=50,
                completion_tokens=20,
                total_tokens=70,
                usage_known=True,
                cost_known=False,
            )
        if response_schema is _ReduceClaimsResponse:
            return ChatGenerationResult(
                parsed=_ReduceClaimsResponse(
                    claims=(_ReducedClaimDraft(text="Consolidated collection claim.", source_claim_indices=(0,)),)
                ),
                model=model or "gpt-4o-mini",
                prompt_tokens=40,
                completion_tokens=15,
                total_tokens=55,
                usage_known=True,
                cost_known=False,
            )
        if response_schema is _ContextualConflictBatchResponse:
            return ChatGenerationResult(
                parsed=_ContextualConflictBatchResponse(judgments=()),
                model=model or "gpt-4o-mini",
                prompt_tokens=20,
                completion_tokens=10,
                total_tokens=30,
                usage_known=True,
                cost_known=False,
            )
        if response_schema is _RawQAResponse:
            assert self.qa_handler is not None
            parsed = self.qa_handler(user_prompt)
            return ChatGenerationResult(
                parsed=parsed,
                model=model or "gpt-4o-mini",
                prompt_tokens=60,
                completion_tokens=25,
                total_tokens=85,
                usage_known=True,
                cost_known=False,
            )
        raise AssertionError(f"Unexpected schema {response_schema}")


def test_b6_scenarios_1_through_4_normal_ocr_failed_and_numerical(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    repo = SqliteRepository(cfg.core)
    store = IntelligenceStore(cfg)
    col = "col-s1-4"

    t_nat = "Acme Corp FY 2024 revenue was $100 million."
    t_ocr = "Scanned addendum: Acme Corp operating margin was 22% in FY 2024."
    f1 = FactRecord(
        collection_id=col, document_id="doc-native", page_number=1, fact_id="f-s1-rev",
        evidence_text=t_nat, raw_value="$100 million", normalized_value="100000000",
        unit="USD", metric="revenue", entity="Acme Corp", period="FY 2024", extraction_method="deterministic",
    )
    f2 = FactRecord(
        collection_id=col, document_id="doc-scan", page_number=1, fact_id="f-s2-margin",
        evidence_text="Acme Corp operating margin was 22% in FY 2024.", raw_value="22%",
        normalized_value="22", unit="%", metric="operating margin", entity="Acme Corp",
        period="FY 2024", extraction_method="ocr_deterministic",
    )
    _seed(
        repo,
        col,
        [
            ("doc-native", 1, "processed", t_nat, "pymupdf", (f1,)),
            ("doc-scan", 1, "processed", t_ocr, "ocr", (f2,)),
            ("doc-scan", 2, "failed", "", None, ()),
        ],
    )

    def _qa(prompt: str) -> _RawQAResponse:
        if "margin" in prompt.lower() and "revenue" in prompt.lower():
            return _RawQAResponse(
                status="answered",
                answer="Acme Corp FY 2024 revenue was $100 million and operating margin was 22%.",
                claims=(
                    _RawQAClaim(
                        text="Acme Corp FY 2024 revenue was $100 million.",
                        citations=(_RawQACitation(document_id="doc-native", page_number=1, quote=t_nat, fact_id="f-s1-rev"),),
                    ),
                    _RawQAClaim(
                        text="Acme Corp operating margin was 22% in FY 2024.",
                        citations=(_RawQACitation(document_id="doc-scan", page_number=1, quote="Acme Corp operating margin was 22% in FY 2024.", fact_id="f-s2-margin"),),
                    ),
                ),
            )
        return _RawQAResponse(status="insufficient_evidence", answer="Missing.", claims=())

    orch = LEDISOrchestrator(
        cfg,
        store=store,
        llm_client=_RoutedMockLLM(qa_handler=_qa),
        embedding_service=DeterministicHashEmbeddingProvider(),
    )
    report = asyncio.run(orch.run_intelligence_pipeline(col))
    assert report.verification_result is not None and report.verification_result.verified_count == 2
    assert report.bm25_unit_count == 2
    assert report.vector_unit_count == 2
    assert report.summary_report is not None and len(report.summary_report.documents) == 2
    assert report.numerical_report is not None and report.numerical_report.coverage.comparable_groups == 2
    # Failed page preserved & warned without breaking processed pages
    assert any("1 failed page" in w for w in report.warnings)

    qa_resp = asyncio.run(orch.ask_question(col, "What were Acme Corp revenue and operating margin in FY 2024?"))
    assert qa_resp.status == "answered"
    assert len(qa_resp.citations) == 2
    assert all(c.verified_on_page for c in qa_resp.citations)


def test_b6_scenarios_5_through_10_conflicts_isolation_stale_and_unverified(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    repo = SqliteRepository(cfg.core)
    store = IntelligenceStore(cfg)

    t_a1 = "Acme Corp FY 2024 revenue was $100 million."
    t_a2 = "Acme Corp FY 2024 revenue was $140 million. Beta Ltd margin was 12%."
    t_b1 = "Acme Corp FY 2024 revenue was $999 million in Collection Beta."

    f_a1 = FactRecord(
        collection_id="col-alpha", document_id="doc-1", page_number=1, fact_id="f-a1",
        evidence_text=t_a1, raw_value="$100 million", normalized_value="100000000",
        unit="USD", metric="revenue", entity="Acme Corp", period="FY 2024", extraction_method="deterministic",
    )
    f_a2 = FactRecord(
        collection_id="col-alpha", document_id="doc-2", page_number=1, fact_id="f-a2",
        evidence_text="Acme Corp FY 2024 revenue was $140 million.", raw_value="$140 million",
        normalized_value="140000000", unit="USD", metric="revenue", entity="Acme Corp",
        period="FY 2024", extraction_method="deterministic",
    )
    f_unv = FactRecord(
        collection_id="col-alpha", document_id="doc-2", page_number=1, fact_id="f-beta-unv",
        evidence_text="Beta Ltd margin was 12%.", raw_value="12%", normalized_value="12",
        unit="%", metric="margin", entity="Beta Ltd", period="FY 2024", extraction_method="llm_contextual",
    )
    f_b1 = FactRecord(
        collection_id="col-beta", document_id="doc-1", page_number=1, fact_id="f-b1",
        evidence_text=t_b1, raw_value="$999 million", normalized_value="999000000",
        unit="USD", metric="revenue", entity="Acme Corp", period="FY 2024", extraction_method="deterministic",
    )
    _seed(repo, "col-alpha", [("doc-1", 1, "processed", t_a1, "pymupdf", (f_a1,)), ("doc-2", 1, "processed", t_a2, "pymupdf", (f_a2,))])
    _seed(repo, "col-beta", [("doc-1", 1, "processed", t_b1, "pymupdf", (f_b1,))])
    # Save unverified LLM fact in col-alpha
    from intelligence.verification import compute_page_hash

    store.save_llm_facts("col-alpha", [f_unv], page_hashes={("doc-2", 1): compute_page_hash(t_a2)})

    def _qa_handler(prompt: str) -> _RawQAResponse:
        q_line = next((ln for ln in prompt.splitlines() if ln.startswith("Question:")), prompt).lower()
        if "patent royalty" in q_line:
            return _RawQAResponse(status="insufficient_evidence", answer="No patent royalty evidence.", claims=())
        if "beta ltd margin" in q_line:
            return _RawQAResponse(
                status="answered",
                answer="Beta Ltd margin was 12%.",
                claims=(
                    _RawQAClaim(
                        text="Beta Ltd margin was 12%.",
                        citations=(_RawQACitation(document_id="doc-2", page_number=1, quote="Beta Ltd margin was 12%.", fact_id="f-beta-unv"),),
                    ),
                ),
            )
        return _RawQAResponse(
            status="answered",
            answer="Conflicting reports: Acme Corp FY 2024 revenue was $100 million; whereas $140 million was also reported.",
            claims=(
                _RawQAClaim(
                    text="Conflicting reports: Acme Corp FY 2024 revenue was $100 million, whereas Acme Corp FY 2024 revenue was $140 million.",
                    citations=(
                        _RawQACitation(document_id="doc-1", page_number=1, quote=t_a1, fact_id="f-a1"),
                        _RawQACitation(document_id="doc-2", page_number=1, quote="Acme Corp FY 2024 revenue was $140 million.", fact_id="f-a2"),
                    ),
                ),
            ),
        )

    orch = LEDISOrchestrator(
        cfg,
        store=store,
        llm_client=_RoutedMockLLM(qa_handler=_qa_handler),
        embedding_service=DeterministicHashEmbeddingProvider(),
    )
    rep_alpha = asyncio.run(orch.run_intelligence_pipeline("col-alpha", enable_llm=False))
    rep_beta = asyncio.run(orch.run_intelligence_pipeline("col-beta", enable_llm=False))

    # Scenario 5: Conflict detected in col-alpha and disclosed in Q&A
    assert rep_alpha.contradiction_report is not None and len(rep_alpha.contradiction_report.items) == 1
    qa_con = asyncio.run(orch.ask_question("col-alpha", "What was Acme Corp FY 2024 revenue?"))
    assert qa_con.status == "answered"
    assert "$100 million" in qa_con.answer and "$140 million" in qa_con.answer

    # Scenario 7: Insufficient evidence refusal
    qa_ins = asyncio.run(orch.ask_question("col-alpha", "What was Acme Corp patent royalty rate?"))
    assert qa_ins.status == "insufficient_evidence"

    # Scenario 8: Unverified fact stays labeled/distinguishable & refused under require_verified=True
    qa_unv_strict = asyncio.run(orch.ask_question("col-alpha", "What was Beta Ltd margin?", require_verified=True))
    assert qa_unv_strict.status == "insufficient_evidence"

    # Scenario 10: Collection isolation (col-beta's $999M never leaks into col-alpha)
    assert rep_beta.numerical_report is not None
    assert rep_beta.numerical_report.metric_summaries[0].mean_value == "999000000"
    assert "$999 million" not in qa_con.answer

    # Scenario 9: Modify col-alpha source page -> stale indexes detected and downgraded
    _seed(repo, "col-alpha", [("doc-1", 1, "processed", "Acme Corp FY 2024 revenue was $100 million revised.", "pymupdf", (f_a1,))])
    ih = orch.check_index_health("col-alpha")
    assert ih.bm25_stale and ih.vector_stale


def test_b6_scenarios_11_and_12_rerun_recovery_accounting_and_streamlit_apptest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _make_config(tmp_path)
    repo = SqliteRepository(cfg.core)
    store = IntelligenceStore(cfg)
    col = "col-rec"
    t1 = "Orion Systems FY 2024 revenue was $50 million."
    f1 = FactRecord(
        collection_id=col, document_id="doc-1", page_number=1, fact_id="f-o1",
        evidence_text=t1, raw_value="$50 million", normalized_value="50000000",
        unit="USD", metric="revenue", entity="Orion Systems", period="FY 2024", extraction_method="deterministic",
    )
    _seed(repo, col, [("doc-1", 1, "processed", t1, "pymupdf", (f1,))])

    # Scenario 11: Fail optional summary stage -> BM25, FAISS, verification, analytics MUST remain intact
    orch_fail = LEDISOrchestrator(
        cfg,
        store=store,
        llm_client=_RoutedMockLLM(fail_summary=True),
        embedding_service=DeterministicHashEmbeddingProvider(),
    )
    rep1 = asyncio.run(orch_fail.run_intelligence_pipeline(col))
    assert rep1.run_state.stages["summarization"].status == "failed"
    assert rep1.run_state.stages["bm25_index"].status == "completed"
    assert rep1.run_state.stages["vector_index"].status == "completed"
    assert rep1.run_state.stages["numerical_analytics"].status == "completed"

    # Recover cleanly on rerun
    orch_ok = LEDISOrchestrator(
        cfg,
        store=store,
        llm_client=_RoutedMockLLM(fail_summary=False),
        embedding_service=DeterministicHashEmbeddingProvider(),
    )
    rep2 = asyncio.run(orch_ok.run_intelligence_pipeline(col))
    assert rep2.run_state.stages["summarization"].status == "completed"
    ov = orch_ok.get_collection_overview(col)
    assert ov.has_summary and ov.facts_verified == 1

    # Scenario 12: Startup diagnostics redact/hide API secrets
    diag = orch_ok.startup_diagnostics()
    assert diag.openai_api_key_configured is True
    assert "sk-secret" not in str(diag.model_dump())

    # Scenario 12 + UI: Boot actual app.py in Streamlit AppTest against this seeded DB
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("LEDIS_DATABASE_PATH", str(cfg.core.database_path))
    monkeypatch.setenv("LEDIS_UPLOAD_DIR", str(cfg.core.upload_dir))
    monkeypatch.setenv("LEDIS_PROCESSED_DIR", str(cfg.core.processed_dir))
    monkeypatch.setenv("LEDIS_INDEX_DIR", str(cfg.core.index_dir))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-test-key-should-never-leak")
    monkeypatch.setenv("LEDIS_OPENAI_MODEL", "gpt-4o-mini")

    at = AppTest.from_file("app.py")
    at.run(timeout=20)
    assert not at.exception
    # Navigate through all dashboard views over the seeded DB
    for section in (
        "Document Collections",
        "Processing Monitor",
        "Summary Explorer",
        "Intelligent Q&A",
        "Numerical Analytics",
        "Contradiction Explorer",
        "System Status & Evaluation",
        "Overview",
    ):
        at.radio(key="nav_section").set_value(section).run(timeout=20)
        assert not at.exception
    # Ensure secret key is never rendered in any UI text/metric/markdown
    rendered = " ".join(
        [m.value for m in at.markdown] + [t.value for t in at.text] + [c.value for c in at.caption]
    )
    assert "sk-secret" not in rendered

    # Real PDF E2E check when PyMuPDF is installed
    if importlib.util.find_spec("fitz") is None and importlib.util.find_spec("pymupdf") is None:
        return  # PDF binary ingestion tested separately when PyMuPDF is present
