"""Focused regression tests for B6 backend reliability, concurrency, and lifecycle fixes."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from core.config import Config
from core.models import ChunkRecord, DocumentRecord, FactRecord, PageRecord
from intelligence import orchestration as orch_mod
from intelligence.bm25_index import build_or_load_bm25_index
from intelligence.config import IntelligenceConfig
from intelligence.evaluation import DeterministicHashEmbeddingProvider
from intelligence.orchestration import LEDISOrchestrator
from intelligence.store import IntelligenceStore
from intelligence.vector_index import VectorIndexError, build_or_load_vector_index
from repository.sqlite import PageBundle, SqliteCollectionReader, SqliteRepository
from ui.dashboard import _stage_uploaded_pdfs


def _make_config(tmp_path: Path, *, with_key: bool = True) -> IntelligenceConfig:
    core = Config(
        database_path=tmp_path / "ledis.sqlite3",
        upload_dir=tmp_path / "uploads",
        processed_dir=tmp_path / "processed",
        index_dir=tmp_path / "indexes",
        openai_api_key="sk-test-key" if with_key else None,
        openai_model="gpt-4o-mini" if with_key else None,
    )
    return IntelligenceConfig(
        core=core,
        embedding_model="offline-hash-64d",
        embedding_dimensions=64,
    )


def _seed_one(
    repo: SqliteRepository,
    col: str,
    *,
    doc_id: str = "doc-1",
    text: str = "Acme Corp FY 2024 revenue was $100 million.",
    status: str = "processed",
) -> None:
    repo.register_collection(
        col,
        documents=[
            DocumentRecord(
                collection_id=col,
                document_id=doc_id,
                source_path=f"/docs/{col}/{doc_id}.pdf",
                page_count=1,
            )
        ],
    )
    chunks = ()
    facts = ()
    if status == "processed":
        chunks = (
            ChunkRecord(
                collection_id=col,
                document_id=doc_id,
                page_number=1,
                chunk_id=f"ch-{col}-{doc_id}-1",
                chunk_index=0,
                text=text,
            ),
        )
        facts = (
            FactRecord(
                collection_id=col,
                document_id=doc_id,
                page_number=1,
                fact_id=f"f-{col}-{doc_id}-1",
                evidence_text=text,
                raw_value="$100 million",
                normalized_value="100000000",
                unit="USD",
                metric="revenue",
                entity="Acme Corp",
                period="FY 2024",
                extraction_method="deterministic",
            ),
        )
    repo.replace_page_bundle(
        PageBundle(
            page=PageRecord(
                collection_id=col,
                document_id=doc_id,
                page_number=1,
                status=status,  # type: ignore[arg-type]
                text=text,
                extraction_method="pymupdf" if status == "processed" else None,
            ),
            chunks=chunks,
            facts=facts,
        )
    )


class _DummyUpload:
    def __init__(self, name: str, data: bytes) -> None:
        self.name = name
        self._data = data

    def getvalue(self) -> bytes:
        return self._data


def test_fix1_duplicate_pdf_filenames_preserve_distinct_files_and_names(tmp_path: Path) -> None:
    uploads = [
        _DummyUpload("Company_A/report.pdf", b"%PDF-1.4 Company A unique content"),
        _DummyUpload("Company_B/report.pdf", b"%PDF-1.4 Company B unique content"),
    ]
    staged = _stage_uploaded_pdfs(uploads, tmp_path)
    assert len(staged) == 2
    assert staged[0] != staged[1]
    assert staged[0].name == "report.pdf"
    assert staged[1].name == "report.pdf"
    assert staged[0].read_bytes() == b"%PDF-1.4 Company A unique content"
    assert staged[1].read_bytes() == b"%PDF-1.4 Company B unique content"


def test_fix2_qa_resource_lifecycle_cleanup_and_injected_preservation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_config(tmp_path, with_key=True)
    repo = SqliteRepository(cfg.core)
    store = IntelligenceStore(cfg)
    col = "col-lifecycle"
    _seed_one(repo, col)
    reader = SqliteCollectionReader(col, config=cfg.core)
    bm25_idx = build_or_load_bm25_index(reader, cfg)
    bm25_idx.close()

    closed_events: list[str] = []

    class _OwnedLLM:
        async def aclose(self) -> None:
            closed_events.append("llm.aclose")

    class _OwnedEmbedder:
        model_name = "offline-hash-64d"
        expected_dimension = 64

        async def aclose(self) -> None:
            closed_events.append("embedder.aclose")

    # Case A: Fail inside OpenAIEmbeddingService.__init__ after OpenAIClient was created -> owned LLM closed!
    monkeypatch.setattr(orch_mod, "OpenAIClient", lambda *_a, **_kw: _OwnedLLM())

    def _boom_embedder(*_a: Any, **_kw: Any) -> Any:
        raise RuntimeError("embedder init boom")

    monkeypatch.setattr(orch_mod, "OpenAIEmbeddingService", _boom_embedder)
    orch = LEDISOrchestrator(cfg, store=store)
    with pytest.raises(RuntimeError, match="embedder init boom"):
        asyncio.run(orch.ask_question(col, "What was revenue?", mode="hybrid"))
    assert closed_events == ["llm.aclose"]

    # Case B: VectorCollectionIndex.load fails AFTER BM25, LLM, and Embedder were created;
    # ALSO make bm25.close raise to prove remaining cleanups STILL run and original error is NOT masked!
    closed_events.clear()
    monkeypatch.setattr(orch_mod, "OpenAIEmbeddingService", lambda *_a, **_kw: _OwnedEmbedder())

    class _FailingCloseBM25:
        def close(self) -> None:
            closed_events.append("bm25.close_fail")
            raise OSError("bm25 close failure")

    monkeypatch.setattr(
        orch_mod.BM25CollectionIndex, "load", classmethod(lambda cls, *_a, **_kw: _FailingCloseBM25())
    )
    monkeypatch.setattr(
        orch_mod.VectorCollectionIndex,
        "load",
        classmethod(lambda cls, *_a, **_kw: (_ for _ in ()).throw(VectorIndexError("vec load boom"))),
    )
    with pytest.raises(orch_mod.QuestionAnsweringError, match="vec load boom"):
        asyncio.run(orch.ask_question(col, "What was revenue?", mode="hybrid", allow_degraded=False))
    assert "bm25.close_fail" in closed_events
    assert "llm.aclose" in closed_events
    assert "embedder.aclose" in closed_events

    # Case C: Caller-injected resources MUST NOT be closed by orchestrator
    injected_closed: list[str] = []

    class _Injected:
        model_name = "offline-hash-64d"
        expected_dimension = 64

        async def aclose(self) -> None:
            injected_closed.append("SHOULD_NOT_CLOSE")

    inj = _Injected()
    orch_inj = LEDISOrchestrator(cfg, store=store, llm_client=inj, embedding_service=inj)
    with pytest.raises(orch_mod.QuestionAnsweringError, match="vec load boom"):
        asyncio.run(orch_inj.ask_question(col, "What was revenue?", mode="hybrid", allow_degraded=False))
    assert injected_closed == []


def test_fix3_stage_state_no_filename_collision(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path, with_key=False)
    orch = LEDISOrchestrator(cfg)

    p1 = orch._stage_state_path("finance/2026")
    p2 = orch._stage_state_path("finance_2026")
    assert p1 != p2

    orch._update_stage("finance/2026", "bm25_index", "completed", "State for slash")
    orch._update_stage("finance_2026", "bm25_index", "failed", "State for underscore")

    s1 = orch.get_run_state("finance/2026")
    s2 = orch.get_run_state("finance_2026")
    assert s1 is not None and s1.collection_id == "finance/2026"
    assert s1.stages["bm25_index"].status == "completed"
    assert s2 is not None and s2.collection_id == "finance_2026"
    assert s2.stages["bm25_index"].status == "failed"


def test_fix4_concurrent_stage_state_writes_preserve_all_updates_without_temp_leftovers(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path, with_key=False)
    col = "col-concurrent-stages"
    stage_names = [f"stage_{i}" for i in range(12)]

    def _worker(idx: int) -> None:
        # Separate orchestrator instances sharing processed_dir + collection_id
        orch = LEDISOrchestrator(cfg)
        orch._update_stage(col, stage_names[idx], "completed", f"msg-{idx}")

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(_worker, range(len(stage_names))))

    orch_check = LEDISOrchestrator(cfg)
    final_state = orch_check.get_run_state(col)
    assert final_state is not None
    assert set(final_state.stages.keys()) == set(stage_names)
    stage_dir = cfg.core.processed_dir / "stage_status"
    leftover_tmps = [p for p in stage_dir.iterdir() if p.suffix == ".tmp"]
    assert leftover_tmps == []


def test_fix5_pipeline_failure_isolation_for_fallback_and_independent_stages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_config(tmp_path, with_key=True)
    repo = SqliteRepository(cfg.core)
    store = IntelligenceStore(cfg)
    col = "col-isolation"
    _seed_one(repo, col)

    class _DummyLLM:
        async def aclose(self) -> None:
            pass

    # 1. Contextual fails + deterministic fallback succeeds -> partial, independent stages complete
    async def _fail_ctx(*_a: Any, **_kw: Any) -> Any:
        raise RuntimeError("ctx llm error")

    monkeypatch.setattr(orch_mod, "extract_and_verify_facts", _fail_ctx)
    monkeypatch.setattr(orch_mod, "summarize_collection", _fail_ctx)
    orch = LEDISOrchestrator(
        cfg,
        store=store,
        llm_client=_DummyLLM(),
        embedding_service=DeterministicHashEmbeddingProvider(),
    )
    rep_partial = asyncio.run(orch.run_intelligence_pipeline(col))
    assert rep_partial.run_state.stages["fact_extraction_and_verification"].status == "partial"
    assert rep_partial.run_state.stages["summarization"].status == "failed"
    assert rep_partial.run_state.stages["bm25_index"].status == "completed"
    assert rep_partial.run_state.stages["vector_index"].status == "completed"
    assert rep_partial.run_state.stages["contradictions"].status == "completed"
    assert rep_partial.run_state.stages["numerical_analytics"].status == "completed"

    # 2. Contextual fails AND fallback verify_collection_facts ALSO fails -> failed status recorded,
    #    independent stages STILL execute cleanly without escaping exception!
    monkeypatch.setattr(
        orch_mod,
        "verify_collection_facts",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("fallback verify crashed")),
    )
    rep_both_fail = asyncio.run(orch.run_intelligence_pipeline(col))
    st_fe = rep_both_fail.run_state.stages["fact_extraction_and_verification"]
    assert st_fe.status == "failed"
    assert st_fe.error_count == 2
    assert rep_both_fail.run_state.stages["bm25_index"].status == "completed"
    assert rep_both_fail.run_state.stages["numerical_analytics"].status == "completed"

    # 3. 0 processed pages -> dependent stages cleanly recorded as skipped
    col_empty = "col-zero-proc"
    _seed_one(repo, col_empty, text="", status="failed")
    rep_skip = asyncio.run(orch.run_intelligence_pipeline(col_empty))
    for st_name in ("fact_extraction_and_verification", "bm25_index", "vector_index", "summarization", "contradictions", "numerical_analytics"):
        assert rep_skip.run_state.stages[st_name].status == "skipped"


def test_fix6_index_health_cache_reuse_and_strict_stale_invalidation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_config(tmp_path, with_key=False)
    repo = SqliteRepository(cfg.core)
    store = IntelligenceStore(cfg)
    col = "col-health-cache"
    _seed_one(repo, col, text="Acme Corp FY 2024 revenue was $100 million.")

    reader = SqliteCollectionReader(col, config=cfg.core)
    embedder = DeterministicHashEmbeddingProvider()
    bm25 = build_or_load_bm25_index(reader, cfg)
    vidx = asyncio.run(build_or_load_vector_index(reader, embedder, cfg))
    bm25.close()
    vidx.close()

    orch = LEDISOrchestrator(cfg, store=store, embedding_service=embedder)

    fp_calls = 0
    orig_fp = orch_mod.compute_corpus_fingerprint

    def _counting_fp(r: Any) -> str:
        nonlocal fp_calls
        fp_calls += 1
        return orig_fp(r)

    monkeypatch.setattr(orch_mod, "compute_corpus_fingerprint", _counting_fp)

    # First check computes fingerprint and loads indexes
    h1 = orch.check_index_health(col)
    assert not h1.bm25_stale and not h1.vector_stale
    assert fp_calls == 1

    # Second check hits cache without recomputing fingerprint
    h2 = orch.check_index_health(col)
    assert h2 == h1
    assert fp_calls == 1

    # Modify source chunk text -> MUST invalidate cache and report stale!
    _seed_one(repo, col, text="Acme Corp FY 2024 revenue was $200 million.")
    h3 = orch.check_index_health(col)
    assert fp_calls == 2
    assert h3.bm25_stale and h3.vector_stale

    # Rebuild indexes -> generation change MUST invalidate cache and report healthy again!
    bm25_2 = build_or_load_bm25_index(reader, cfg)
    vidx_2 = asyncio.run(build_or_load_vector_index(reader, embedder, cfg))
    bm25_2.close()
    vidx_2.close()

    h4 = orch.check_index_health(col)
    assert fp_calls == 3
    assert not h4.bm25_stale and not h4.vector_stale


def test_fix6_race_corpus_and_index_changes_during_validation_never_cache_stale(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_config(tmp_path, with_key=False)
    repo = SqliteRepository(cfg.core)
    store = IntelligenceStore(cfg)
    col = "col-health-race"
    _seed_one(repo, col, text="Acme Corp FY 2024 revenue was $100 million.")

    reader = SqliteCollectionReader(col, config=cfg.core)
    embedder = DeterministicHashEmbeddingProvider()
    bm25 = build_or_load_bm25_index(reader, cfg)
    vidx = asyncio.run(build_or_load_vector_index(reader, embedder, cfg))
    bm25.close()
    vidx.close()

    orch = LEDISOrchestrator(cfg, store=store, embedding_service=embedder)

    # 1. Corpus mutates DURING attempt 1's compute_corpus_fingerprint; attempt 2 sees no mutation and succeeds!
    fp_calls = 0
    orig_fp = orch_mod.compute_corpus_fingerprint

    def _mutate_corpus_once(r: Any) -> str:
        nonlocal fp_calls
        fp_calls += 1
        fp = orig_fp(r)
        if fp_calls == 1:
            # Deterministic concurrent write AFTER attempt 1 started but BEFORE after_token!
            _seed_one(repo, col, text="Acme Corp FY 2024 revenue was $250 million.")
        return fp

    monkeypatch.setattr(orch_mod, "compute_corpus_fingerprint", _mutate_corpus_once)
    res_retry = orch.check_index_health(col)
    assert fp_calls == 2
    assert res_retry.bm25_stale and res_retry.vector_stale
    assert col in orch._health_cache

    # Next cached call MUST NOT serve stale=False; it serves the verified stale=True snapshot without recomputing.
    res_cached = orch.check_index_health(col)
    assert fp_calls == 2
    assert res_cached.bm25_stale and res_cached.vector_stale

    # use_cache=False forces fresh evaluation even when cached.
    res_uncached = orch.check_index_health(col, use_cache=False)
    assert fp_calls == 3
    assert res_uncached.bm25_stale and res_uncached.vector_stale

    # 2. Index generation changes DURING attempt 1's validation -> attempt 2 succeeds cleanly
    orch._health_cache.clear()
    idx_calls = 0

    def _rebuild_during_first_attempt(r: Any) -> str:
        nonlocal idx_calls
        idx_calls += 1
        fp = orig_fp(r)
        if idx_calls == 1:
            b2 = build_or_load_bm25_index(r, cfg)
            v2 = asyncio.run(build_or_load_vector_index(r, embedder, cfg))
            b2.close()
            v2.close()
        return fp

    monkeypatch.setattr(orch_mod, "compute_corpus_fingerprint", _rebuild_during_first_attempt)
    res_idx_race = orch.check_index_health(col)
    assert idx_calls == 2
    assert not res_idx_race.bm25_stale and not res_idx_race.vector_stale

    # 3. Both attempts see concurrent corpus changes -> conservative stale result returned and NOT cached!
    orch._health_cache.clear()
    both_calls = 0

    def _mutate_both_attempts(r: Any) -> str:
        nonlocal both_calls
        both_calls += 1
        fp = orig_fp(r)
        _seed_one(repo, col, text=f"Mutation round {both_calls}")
        return fp

    monkeypatch.setattr(orch_mod, "compute_corpus_fingerprint", _mutate_both_attempts)
    res_both = orch.check_index_health(col)
    assert both_calls == 2
    assert res_both.bm25_stale and res_both.vector_stale
    assert any("Concurrent corpus or index changes" in w for w in res_both.warnings)
    assert col not in orch._health_cache
