"""Unified Streamlit dashboard integrating LEDIS ingestion, intelligence, analytics, Q&A, and evaluation."""

from __future__ import annotations

import asyncio
import os
import re
import tempfile
from collections.abc import Coroutine, Sequence
from pathlib import Path
from typing import Any, TypeVar

import pandas as pd
import streamlit as st

from intelligence.config import IntelligenceConfig
from intelligence.evaluation import run_default_evaluation
from intelligence.orchestration import LEDISOrchestrator, StartupDiagnostics

T = TypeVar("T")


def _run_async(coro: Coroutine[Any, Any, T]) -> T:
    """Execute an async coroutine safely inside Streamlit callbacks."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


def _default_orchestrator() -> LEDISOrchestrator:
    cfg = IntelligenceConfig.from_env()
    return LEDISOrchestrator(cfg)


def _render_overview(orch: LEDISOrchestrator, selected_col: str | None) -> None:
    st.header("Overview")
    collections = orch.list_collections()

    total_cols = len(collections)
    total_docs = sum(c.documents_total for c in collections)
    total_proc = sum(c.pages_processed for c in collections)
    total_fail = sum(c.pages_failed for c in collections)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Collections", total_cols)
    c2.metric("Total Documents", total_docs)
    c3.metric("Processed Pages", total_proc)
    c4.metric("Failed Pages", total_fail)

    if selected_col is None:
        st.info("No document collections exist yet. Open 'Document Collections' to upload and process PDFs.")
        return

    ov = orch.get_collection_overview(selected_col)
    st.subheader(f"Active Collection: {selected_col}")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Verified Facts", ov.facts_verified)
    m2.metric("Unverified Facts", ov.facts_unverified)
    m3.metric("Indexed Chunks", ov.chunks_total)
    m4.metric(
        "Detected Contradictions",
        ov.contradictions_count if ov.contradictions_count is not None else "Not run",
    )

    m5, m6, m7, m8 = st.columns(4)
    m5.metric("Collection Docs", ov.documents_total)
    m6.metric(
        "BM25 Units",
        f"{ov.index_health.bm25_units}{' (Stale)' if ov.index_health.bm25_stale else ''}"
        if ov.index_health.bm25_available
        else "Not built",
    )
    m7.metric(
        "FAISS Vectors",
        f"{ov.index_health.vector_units}{' (Stale)' if ov.index_health.vector_stale else ''}"
        if ov.index_health.vector_available
        else "Not built",
    )
    m8.metric("Summary Generated", "Yes" if ov.has_summary else "No")

    if ov.index_health.warnings:
        for w in ov.index_health.warnings:
            st.warning(w)

    if ov.run_state is not None and ov.run_state.stages:
        st.subheader("Latest Processing Activity")
        rows = [
            {
                "Stage": s.stage,
                "Status": s.status,
                "Errors": s.error_count,
                "Details": s.message,
                "Updated At": s.updated_at,
            }
            for s in ov.run_state.stages.values()
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def _stage_uploaded_pdfs(uploaded_files: Sequence[Any], tmp_root: Path) -> list[Path]:
    """Stage each uploaded PDF into a unique slot directory while preserving its sanitized filename."""
    paths: list[Path] = []
    for idx, uf in enumerate(uploaded_files):
        raw_name = Path(getattr(uf, "name", "") or f"doc_{idx}.pdf").name
        safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", raw_name).strip("._") or f"doc_{idx}.pdf"
        if not safe_name.lower().endswith(".pdf"):
            safe_name = f"{safe_name}.pdf"
        slot_dir = tmp_root / f"upload_{idx:04d}"
        slot_dir.mkdir(parents=True, exist_ok=True)
        dest = slot_dir / safe_name
        dest.write_bytes(uf.getvalue())
        paths.append(dest)
    return paths


def _render_collections(orch: LEDISOrchestrator, selected_col: str | None) -> str | None:
    st.header("Document Collections")

    with st.expander("Upload & Ingest PDFs into New Collection", expanded=(selected_col is None)):
        new_col_id = st.text_input("Collection ID (optional; leave empty to auto-generate)", key="new_col_id_input")
        uploaded_files = st.file_uploader(
            "Select PDF files",
            type=["pdf"],
            accept_multiple_files=True,
            key="pdf_uploader",
        )
        if st.button("Upload and Extract PDFs", type="primary", key="btn_ingest_pdfs"):
            if not uploaded_files:
                st.warning("Select at least one PDF file before processing.")
            else:
                with tempfile.TemporaryDirectory(prefix="ledis_upload_") as tmp_dir:
                    paths = _stage_uploaded_pdfs(uploaded_files, Path(tmp_dir))
                    col_arg = new_col_id.strip() or None
                    try:
                        with st.spinner("Ingesting and extracting pages, tables, deterministic facts, and chunks..."):
                            res = orch.ingest_and_process(paths, collection_id=col_arg)
                        selected_col = res.collection_id
                        st.session_state["selected_collection"] = selected_col
                        st.success(
                            f"Collection {res.collection_id!r} processed: "
                            f"{res.coverage.pages_processed}/{res.coverage.pages_total} pages "
                            f"({res.coverage.pages_failed} failed, {res.error_count} errors)."
                        )
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Ingestion failed: {exc}")

    if selected_col is None:
        return None

    reader = orch.reader(selected_col)
    docs = list(reader.iter_documents())
    cov = reader.get_coverage()
    st.subheader(f"Documents in {selected_col!r} ({cov.documents_total} total)")
    if docs:
        doc_rows = [
            {
                "Document ID": d.document_id,
                "Source File": Path(d.source_path).name,
                "Page Count": d.page_count if d.page_count is not None else "Unknown",
                "Path": d.source_path,
            }
            for d in docs
        ]
        st.dataframe(pd.DataFrame(doc_rows), use_container_width=True, hide_index=True)

        doc_ids = [d.document_id for d in docs]
        inspected_doc = st.selectbox("Inspect Document Pages", doc_ids, key="inspect_doc_select")
        pages = list(reader.iter_pages(document_id=inspected_doc))
        if pages:
            page_rows = [
                {
                    "Page": p.page_number,
                    "Status": p.status,
                    "Method": p.extraction_method or "None",
                    "Characters": len(p.text),
                    "Preview": " ".join(p.text.split())[:160],
                }
                for p in pages
            ]
            st.dataframe(pd.DataFrame(page_rows), use_container_width=True, hide_index=True)

    col_resume, _ = st.columns([1, 2])
    if col_resume.button("Resume / Retry Failed Pages", key="btn_resume_pages"):
        try:
            with st.spinner("Resuming extraction for pending or failed pages..."):
                res = orch.resume_processing(selected_col, retry_failed=True, retry_partial=False)
            st.success(
                f"Resume complete: {res.coverage.pages_processed}/{res.coverage.pages_total} pages processed."
            )
            st.rerun()
        except Exception as exc:
            st.error(f"Resume failed: {exc}")

    errors = list(reader.iter_errors())
    if errors:
        with st.expander(f"Processing Errors ({len(errors)})", expanded=False):
            err_rows = [
                {
                    "Error ID": e.error_id,
                    "Document": e.document_id or "-",
                    "Page": e.page_number if e.page_number is not None else "-",
                    "Stage": e.stage,
                    "Message": e.message,
                }
                for e in errors
            ]
            st.dataframe(pd.DataFrame(err_rows), use_container_width=True, hide_index=True)

    return selected_col


def _render_processing_monitor(orch: LEDISOrchestrator, selected_col: str | None) -> None:
    st.header("Processing Monitor")
    if selected_col is None:
        st.info("Select or ingest a collection first.")
        return

    c1, c2, c3 = st.columns(3)
    enable_llm = c1.checkbox(
        "Enable LLM stages (Extraction, Embeddings, Summaries)",
        value=orch.has_llm_credentials(),
        key="chk_enable_llm",
    )
    force_rebuild = c2.checkbox("Force Rebuild Caches & Indexes", value=False, key="chk_force_rebuild")
    include_unv = c3.checkbox("Include Unverified Facts in Analytics", value=True, key="chk_inc_unv")

    if st.button("Run Full Intelligence Pipeline", type="primary", key="btn_run_pipeline"):
        try:
            with st.spinner("Running verification, indexing, summarization, contradiction detection, and numerical analytics..."):
                report = _run_async(
                    orch.run_intelligence_pipeline(
                        selected_col,
                        enable_llm=enable_llm,
                        force_rebuild=force_rebuild,
                        include_unverified_analytics=include_unv,
                    )
                )
            st.success(
                f"Pipeline finished for {selected_col!r}: "
                f"BM25={report.bm25_unit_count} chunks, Vectors={report.vector_unit_count} vectors."
            )
            if report.warnings:
                for w in report.warnings:
                    st.warning(w)
        except Exception as exc:
            st.error(f"Pipeline execution error: {exc}")

    run_state = orch.get_run_state(selected_col)
    if run_state is None:
        st.info("No intelligence pipeline runs recorded yet for this collection.")
        return

    st.subheader("Stage Status")
    rows = [
        {
            "Stage": s.stage,
            "Status": s.status,
            "Errors": s.error_count,
            "Outcome": s.message,
            "Updated At": s.updated_at,
        }
        for s in run_state.stages.values()
    ]
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    if run_state.last_warnings:
        with st.expander("Recorded Warnings", expanded=False):
            for w in run_state.last_warnings:
                st.warning(w)


def _render_summaries(orch: LEDISOrchestrator, selected_col: str | None) -> None:
    st.header("Summary Explorer")
    if selected_col is None:
        st.info("Select a collection first.")
        return

    report = orch.store.get_summary(selected_col)
    reader = orch.reader(selected_col)

    if report is None:
        st.info("No hierarchical summary stored yet. Run the Intelligence Pipeline from Processing Monitor.")
    else:
        st.subheader("Executive Claims")
        if report.warnings:
            for w in report.warnings:
                st.warning(w)
        for idx, claim in enumerate(report.executive_claims, start=1):
            badge = "VERIFIED" if claim.verification_status == "verified" else "UNVERIFIED"
            with st.expander(f"[{badge}] Claim {idx}: {claim.text[:120]}"):
                st.write(claim.text)
                if claim.fact_ids:
                    st.caption(f"Supporting Fact IDs: {', '.join(claim.fact_ids)}")
                for c in claim.citations:
                    c_badge = "Verified on page" if c.verified_on_page else "Unverified / Stale"
                    st.markdown(f"- **{c.document_id} p.{c.page_number}** ({c_badge}): `{c.quote}`")

        st.subheader(f"Document Summaries ({len(report.documents)})")
        for doc_sum in report.documents:
            with st.expander(f"{doc_sum.display_name} ({doc_sum.document_id}) — {len(doc_sum.claims)} claims"):
                if doc_sum.coverage_note:
                    st.caption(doc_sum.coverage_note)
                for c in doc_sum.claims:
                    tag = "VERIFIED" if c.verification_status == "verified" else "UNVERIFIED"
                    st.markdown(f"- **[{tag}]** {c.text}")
                    for cit in c.citations:
                        st.caption(f"  Citation: p.{cit.page_number} — \"{cit.quote}\"")

    st.subheader("Fact Ledger (Independent of Narrative)")
    status_filter = st.selectbox(
        "Filter Facts by Verification Status",
        ["verified_and_unverified", "verified_only", "unverified_only", "all_including_rejected"],
        key="fact_ledger_filter",
    )
    facts_rows: list[dict[str, Any]] = []
    for f in orch.store.iter_merged_facts(reader, include_rejected=True):
        if status_filter == "verified_and_unverified" and f.verification_status == "rejected":
            continue
        if status_filter == "verified_only" and f.verification_status != "verified":
            continue
        if status_filter == "unverified_only" and f.verification_status != "unverified":
            continue
        facts_rows.append(
            {
                "Fact ID": f.fact_id,
                "Status": f.verification_status,
                "Doc": f.document_id,
                "Page": f.page_number,
                "Entity": f.entity or "-",
                "Metric": f.metric or "-",
                "Period": f.period or "-",
                "Raw Value": f.raw_value,
                "Condition": f.condition or "-",
                "Method": f.extraction_method,
            }
        )
        if len(facts_rows) >= 500:
            break
    if facts_rows:
        st.dataframe(pd.DataFrame(facts_rows), use_container_width=True, hide_index=True)
    else:
        st.info("No matching facts found for this collection.")


def _render_qa(orch: LEDISOrchestrator, selected_col: str | None) -> None:
    st.header("Intelligent Q&A")
    if selected_col is None:
        st.info("Select a collection first.")
        return

    question = st.text_input("Ask a question grounded in this collection:", key="qa_question_input")
    c1, c2, c3 = st.columns(3)
    mode = c1.selectbox("Retrieval Mode", ["hybrid", "bm25", "vector"], key="qa_mode_select")
    top_k = c2.number_input("Top-K Evidence Units", min_value=1, max_value=25, value=8, key="qa_topk")
    require_verified = c3.checkbox("Require Verified Facts Only", value=False, key="qa_req_ver")

    if st.button("Ask LEDIS", type="primary", key="btn_ask_qa"):
        if not question.strip():
            st.warning("Enter a non-empty question.")
        else:
            try:
                with st.spinner("Retrieving evidence, verifying citations, and synthesizing answer..."):
                    resp = _run_async(
                        orch.ask_question(
                            selected_col,
                            question,
                            top_k=int(top_k),
                            mode=mode,  # type: ignore[arg-type]
                            require_verified=require_verified,
                        )
                    )
                st.session_state["last_qa_response"] = resp
            except Exception as exc:
                st.error(f"Q&A failed: {exc}")

    resp = st.session_state.get("last_qa_response")
    if resp is not None and resp.collection_id == selected_col:
        if resp.status == "answered":
            st.success("Status: ANSWERED (Citation & Evidence Grounded)")
        else:
            st.warning("Status: INSUFFICIENT EVIDENCE")

        st.markdown(f"**Question:** {resp.question}")
        st.write(resp.answer)

        if resp.coverage_warnings:
            for w in resp.coverage_warnings:
                st.warning(w)

        if resp.citations:
            st.subheader(f"Verified Citations ({len(resp.citations)})")
            for idx, cit in enumerate(resp.citations, start=1):
                ver_label = "Verified on page" if cit.verified_on_page else "Unverified / Stale"
                with st.expander(
                    f"Citation {idx}: {cit.document_id} p.{cit.page_number} [{ver_label}]"
                ):
                    st.write(f"Quote: \"{cit.quote}\"")
                    if cit.fact_id:
                        st.caption(f"Linked Fact ID: {cit.fact_id}")

        if resp.retrieved_evidence:
            with st.expander(f"Retrieved Evidence Passages ({len(resp.retrieved_evidence)})", expanded=False):
                for ev in resp.retrieved_evidence:
                    st.markdown(
                        f"**{ev.document_id} p.{ev.page_number}** (`{ev.source_id}`, RRF={ev.rrf_score:.4f}, page_status={ev.page_status}, page_verified={ev.source_page_verified})"
                    )
                    st.caption(ev.snippet)

        if resp.usage is not None:
            st.caption(
                f"Usage: {resp.usage.total_tokens} tokens "
                f"(prompt={resp.usage.prompt_tokens}, completion={resp.usage.completion_tokens}, model={resp.usage.model})"
            )


def _render_analytics(orch: LEDISOrchestrator, selected_col: str | None) -> None:
    st.header("Numerical Analytics")
    if selected_col is None:
        st.info("Select a collection first.")
        return

    c1, c2 = st.columns(2)
    inc_unv = c1.checkbox("Include Unverified Numerical Facts", value=True, key="num_inc_unv")
    force = c2.checkbox("Force Recompute", value=False, key="num_force")

    if st.button("Compute / Load Numerical Analytics", type="primary", key="btn_run_num"):
        try:
            rep = orch.get_numerical_analytics(
                selected_col, include_unverified=inc_unv, force_rebuild=force
            )
            st.session_state["last_num_report"] = rep
        except Exception as exc:
            st.error(f"Numerical analytics failed: {exc}")

    rep = st.session_state.get("last_num_report")
    if rep is None or rep.collection_id != selected_col:
        rep = orch.get_numerical_analytics(selected_col, include_unverified=inc_unv, force_rebuild=False)

    cov = rep.coverage
    a1, a2, a3, a4 = st.columns(4)
    a1.metric("Facts Considered", cov.facts_considered)
    a2.metric("Unverified Observations", cov.unverified_count)
    a3.metric("Comparable Groups", cov.comparable_groups)
    a4.metric("Statistical Outliers", cov.outliers_detected)

    if rep.warnings:
        for w in rep.warnings:
            st.warning(w)

    if rep.metric_summaries:
        st.subheader("Comparable Metric Summaries")
        rows = [
            {
                "Metric": s.metric,
                "Entity": s.entity or "Unknown (Isolated)",
                "Period": s.period or "-",
                "Unit": s.unit,
                "Count": s.observation_count,
                "Min": s.min_value,
                "Median": s.median_value,
                "Mean": s.mean_value,
                "Max": s.max_value,
                "Latest Observed": s.latest_value or "-",
                "Sum": s.sum_value or (f"Omitted ({s.sum_omitted_reason})" if s.sum_omitted_reason else "-"),
                "Verification": s.verification_status,
            }
            for s in rep.metric_summaries
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        # Focused chart per single comparable series to avoid mixing metrics/units/entities.
        comparable_series = {
            f"{s.metric} | {s.entity} | {s.unit}": s
            for s in rep.metric_summaries
            if s.entity and s.period
        }
        if comparable_series:
            series_keys = sorted(
                {(s.metric, s.entity, s.unit) for s in rep.metric_summaries if s.entity and s.period}
            )
            chosen = st.selectbox(
                "Plot Single Comparable Series Over Ordered Periods",
                [f"{m} | {e} | {u}" for m, e, u in series_keys],
                key="num_chart_series",
            )
            cm, ce, cu = chosen.split(" | ")
            pts = [
                s for s in rep.metric_summaries
                if s.metric == cm and s.entity == ce and s.unit == cu and s.period and s.observation_count == 1
            ]
            if len(pts) >= 2:
                chart_df = pd.DataFrame(
                    [{"Period": p.period, "Value": float(p.min_value)} for p in pts]
                ).set_index("Period")
                st.line_chart(chart_df)

    if rep.trends:
        st.subheader("Period-over-Period Trends")
        trows = [
            {
                "Metric": t.metric,
                "Entity": t.entity or "-",
                "Unit": t.unit,
                "From": f"{t.from_period} ({t.from_value})",
                "To": f"{t.to_period} ({t.to_value})",
                "Abs Change": t.absolute_change,
                "% Change": t.percentage_change or (t.percentage_change_note or "-"),
                "Direction": t.direction,
                "Verification": t.verification_status,
            }
            for t in rep.trends
        ]
        st.dataframe(pd.DataFrame(trows), use_container_width=True, hide_index=True)

    if rep.outliers:
        st.subheader("Statistical Outliers (Observational Only)")
        orows = [
            {
                "Metric": o.metric,
                "Entity": o.entity or "-",
                "Period": o.period or "-",
                "Observed": o.observation.raw_value,
                "Group Median": o.group_median,
                "Doc/Page": f"{o.observation.document_id} p.{o.observation.page_number}",
                "Note": o.note,
            }
            for o in rep.outliers
        ]
        st.dataframe(pd.DataFrame(orows), use_container_width=True, hide_index=True)


def _render_contradictions(orch: LEDISOrchestrator, selected_col: str | None) -> None:
    st.header("Contradiction Explorer")
    if selected_col is None:
        st.info("Select a collection first.")
        return

    rep = orch.store.get_contradictions(selected_col)
    if rep is None:
        st.info("No contradiction report stored yet. Run the Intelligence Pipeline from Processing Monitor.")
        return

    if rep.warnings:
        for w in rep.warnings:
            st.warning(w)

    if not rep.items:
        st.success("No contradictions detected among comparable facts in this collection.")
        return

    st.metric("Detected Potential Contradictions", len(rep.items))
    for item in rep.items:
        with st.expander(
            f"[{item.status.upper()} | {item.severity.upper()}] {item.kind}: {item.topic}"
        ):
            st.write(item.explanation)
            left, right = st.columns(2)
            with left:
                st.markdown(f"**Side A — {item.side_a.document_id} p.{item.side_a.page_number}**")
                st.caption(f"Verification: {item.side_a.verification_status}")
                st.write(item.side_a.claim)
                st.code(item.side_a.evidence_text, language=None)
            with right:
                st.markdown(f"**Side B — {item.side_b.document_id} p.{item.side_b.page_number}**")
                st.caption(f"Verification: {item.side_b.verification_status}")
                st.write(item.side_b.claim)
                st.code(item.side_b.evidence_text, language=None)


def _render_status_and_eval(orch: LEDISOrchestrator, selected_col: str | None) -> None:
    st.header("System Status & Evaluation")

    diag: StartupDiagnostics = orch.startup_diagnostics()
    st.subheader("Startup & Environment Readiness")
    if diag.issues:
        for issue in diag.issues:
            st.warning(issue)
    else:
        st.success("All PDF, OCR, Vector Index, and OpenAI settings are ready.")

    diag_rows = [
        {"Component": "Python", "Status": diag.python_version},
        {"Component": "PyMuPDF", "Status": "Installed" if diag.pymupdf_installed else "Missing"},
        {"Component": "pdfplumber", "Status": "Installed" if diag.pdfplumber_installed else "Missing"},
        {"Component": "Tesseract Binary", "Status": "Available" if diag.tesseract_binary_available else "Missing"},
        {"Component": "FAISS", "Status": "Installed" if diag.faiss_installed else "Missing"},
        {"Component": "OpenAI API Key", "Status": "Configured (Hidden)" if diag.openai_api_key_configured else "Not Set"},
        {"Component": "Configured LLM Model", "Status": diag.openai_model_configured or "Unset"},
    ]
    st.dataframe(pd.DataFrame(diag_rows), use_container_width=True, hide_index=True)

    if selected_col is not None:
        st.subheader(f"Collection Health & API Accounting: {selected_col}")
        ih = orch.check_index_health(selected_col)
        totals = orch.store.get_api_usage_totals(selected_col)
        unresolved = orch.store.get_unresolved_reservations_report(selected_col)

        h1, h2, h3, h4 = st.columns(4)
        h1.metric("BM25 Units", ih.bm25_units if ih.bm25_available else "None")
        h2.metric("FAISS Units", ih.vector_units if ih.vector_available else "None")
        h3.metric("Logged Tokens", totals.total_tokens)
        unresolved_total = (
            unresolved.provider_started_count + unresolved.reconciliation_pending_count
        )
        h4.metric("Unresolved Reservations", unresolved_total)
        if ih.warnings:
            for w in ih.warnings:
                st.warning(w)

    st.subheader("Offline B5 Evaluation Benchmark")
    if st.button("Run Offline 10-Case Q&A Evaluation Benchmark", key="btn_run_eval"):
        with tempfile.TemporaryDirectory(prefix="ledis_ui_eval_") as tmp_dir:
            with st.spinner("Running deterministic offline evaluation benchmark..."):
                eval_rep = _run_async(run_default_evaluation(Path(tmp_dir)))
            st.session_state["last_eval_report"] = eval_rep

    eval_rep = st.session_state.get("last_eval_report")
    if eval_rep is not None:
        em = eval_rep.metrics
        e1, e2, e3, e4 = st.columns(4)
        e1.metric("Answer Success Rate", f"{em.answer_success_rate:.0%}")
        e2.metric("Citation Validity", f"{em.citation_validity_rate:.0%}")
        e3.metric("Evidence Grounding", f"{em.evidence_grounding_rate:.0%}")
        e4.metric("Correct Refusal Rate", f"{em.correct_refusal_rate:.0%}")
        st.caption(
            f"Evaluated {em.evaluated_cases}/{em.total_cases} synthetic cases "
            f"(Unsupported rate={em.unsupported_answer_rate:.0%}, Recall@k={em.retrieval_recall_at_k})."
        )
        for note in em.human_judgment_notes:
            st.info(note)


def render_dashboard(orchestrator: LEDISOrchestrator | None = None) -> None:
    """Render the unified LEDIS Streamlit dashboard."""
    st.set_page_config(page_title="LEDIS — Document Intelligence", layout="wide")
    st.title("LEDIS — Large-Scale Evidence-Grounded Document Intelligence")

    orch = orchestrator or _default_orchestrator()
    collections = orch.list_collections()
    col_ids = [c.collection_id for c in collections]

    with st.sidebar:
        st.header("Navigation")
        if col_ids:
            default_idx = 0
            prev_sel = st.session_state.get("selected_collection")
            if prev_sel in col_ids:
                default_idx = col_ids.index(prev_sel)
            selected_col = st.selectbox("Active Collection", col_ids, index=default_idx, key="sidebar_col_select")
            st.session_state["selected_collection"] = selected_col
        else:
            selected_col = None
            st.info("No collections persisted yet.")

        page = st.radio(
            "Workspace Section",
            [
                "Overview",
                "Document Collections",
                "Processing Monitor",
                "Summary Explorer",
                "Intelligent Q&A",
                "Numerical Analytics",
                "Contradiction Explorer",
                "System Status & Evaluation",
            ],
            key="nav_section",
        )

        st.divider()
        diag = orch.startup_diagnostics()
        st.caption(
            f"LLM Ready: {'Yes' if orch.has_llm_credentials() else 'No'} | "
            f"PDF Engine: {'Yes' if diag.pymupdf_installed and diag.pdfplumber_installed else 'Missing'}"
        )

    if page == "Overview":
        _render_overview(orch, selected_col)
    elif page == "Document Collections":
        _render_collections(orch, selected_col)
    elif page == "Processing Monitor":
        _render_processing_monitor(orch, selected_col)
    elif page == "Summary Explorer":
        _render_summaries(orch, selected_col)
    elif page == "Intelligent Q&A":
        _render_qa(orch, selected_col)
    elif page == "Numerical Analytics":
        _render_analytics(orch, selected_col)
    elif page == "Contradiction Explorer":
        _render_contradictions(orch, selected_col)
    elif page == "System Status & Evaluation":
        _render_status_and_eval(orch, selected_col)
