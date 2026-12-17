"""Tests for B5.1 Intelligent Q&A and B5.2 Citation Verification & Refusal."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from core.config import Config
from core.models import ChunkRecord, DocumentRecord, FactRecord, PageRecord
from intelligence.bm25_index import build_or_load_bm25_index
from intelligence.config import IntelligenceConfig
from intelligence.evaluation import DeterministicHashEmbeddingProvider
from intelligence.hybrid_retrieval import HybridRetrievalError, HybridRetriever
from intelligence.llm_client import (
    ChatGenerationResult,
    OpenAIAuthenticationError,
    OpenAIConfigurationError,
    OpenAIRetryExhaustedError,
)
from intelligence.qa import (
    QuestionAnsweringError,
    _RawQACitation,
    _RawQAClaim,
    _RawQAResponse,
    answer_question,
    validate_qa_claims,
)
from intelligence.schemas import (
    RetrievalResult,
    RetrievedEvidence,
    VerificationOutcome,
)
from intelligence.store import IntelligenceStore
from intelligence.vector_index import build_or_load_vector_index
from intelligence.verification import compute_page_hash
from repository.sqlite import PageBundle, SqliteCollectionReader, SqliteRepository


def _make_config(tmp_path: Path) -> IntelligenceConfig:
    core = Config(
        database_path=tmp_path / "ledis.sqlite3",
        upload_dir=tmp_path / "uploads",
        processed_dir=tmp_path / "processed",
        index_dir=tmp_path / "indexes",
        openai_api_key="test-key",
        openai_model="gpt-4o-mini",
    )
    return IntelligenceConfig(
        core=core,
        embedding_model="offline-hash-64d",
        embedding_dimensions=64,
    )


def _seed_page(
    repo: SqliteRepository,
    collection_id: str,
    document_id: str,
    page_number: int,
    text: str,
    *,
    status: str = "processed",
    facts: tuple[FactRecord, ...] = (),
    include_chunk: bool = True,
) -> None:
    repo.register_collection(
        collection_id,
        documents=[
            DocumentRecord(
                collection_id=collection_id,
                document_id=document_id,
                source_path=f"/docs/{document_id}.pdf",
                page_count=max(page_number, 1),
            )
        ],
    )
    chunks: tuple[ChunkRecord, ...] = ()
    if include_chunk and status == "processed" and text.strip():
        chunks = (
            ChunkRecord(
                collection_id=collection_id,
                document_id=document_id,
                page_number=page_number,
                chunk_id=f"ch-{document_id}-p{page_number}",
                chunk_index=0,
                text=text,
            ),
        )
    repo.replace_page_bundle(
        PageBundle(
            page=PageRecord(
                collection_id=collection_id,
                document_id=document_id,
                page_number=page_number,
                status=status,  # type: ignore[arg-type]
                text=text,
                extraction_method="pymupdf" if status == "processed" else None,
            ),
            chunks=chunks,
            facts=facts,
        )
    )


class _StubLLM:
    def __init__(
        self,
        factory: Any,
    ) -> None:
        self._factory = factory
        self.calls: list[str] = []

    async def generate(self, *, user_prompt: str, **kwargs: Any) -> ChatGenerationResult[Any]:
        self.calls.append(user_prompt)
        out = self._factory(user_prompt, **kwargs)
        if isinstance(out, BaseException):
            raise out
        return ChatGenerationResult(
            parsed=out,
            model="gpt-4o-mini",
            prompt_tokens=120,
            completion_tokens=45,
            total_tokens=165,
            usage_known=True,
            cost_known=False,
        )


def test_b5_qa_factual_numerical_and_multidoc_single_llm_call(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    repo = SqliteRepository(config.core)
    store = IntelligenceStore(config)
    col = "col-qa-basic"

    t1 = "Acme Corp headquarters are in Seattle, Washington. Acme Corp FY 2024 revenue was $100 million."
    t2 = "Per the audit addendum, Acme Corp FY 2024 operating margin was 18%."
    f1 = FactRecord(
        collection_id=col,
        document_id="doc-1",
        page_number=1,
        fact_id="f-rev",
        evidence_text="Acme Corp FY 2024 revenue was $100 million.",
        raw_value="$100 million",
        normalized_value="100000000",
        unit="USD",
        metric="revenue",
        entity="Acme Corp",
        period="FY 2024",
        extraction_method="deterministic",
    )
    f2 = FactRecord(
        collection_id=col,
        document_id="doc-2",
        page_number=3,
        fact_id="f-margin",
        evidence_text="Acme Corp FY 2024 operating margin was 18%.",
        raw_value="18%",
        normalized_value="18",
        unit="%",
        metric="operating margin",
        entity="Acme Corp",
        period="FY 2024",
        extraction_method="deterministic",
    )
    _seed_page(repo, col, "doc-1", 1, t1, facts=(f1,))
    _seed_page(repo, col, "doc-2", 3, t2, facts=(f2,))
    store.save_verifications(
        col,
        [
            VerificationOutcome(
                collection_id=col, document_id="doc-1", page_number=1, fact_id="f-rev",
                status="verified", method="deterministic_check", rationale="OK", page_hash=compute_page_hash(t1),
            ),
            VerificationOutcome(
                collection_id=col, document_id="doc-2", page_number=3, fact_id="f-margin",
                status="verified", method="deterministic_check", rationale="OK", page_hash=compute_page_hash(t2),
            ),
        ],
    )

    reader = SqliteCollectionReader(col, config=config.core)
    embedder = DeterministicHashEmbeddingProvider()
    bm25 = build_or_load_bm25_index(reader, config)
    vidx = asyncio.run(build_or_load_vector_index(reader, embedder, config))
    try:
        retriever = HybridRetriever(config, embedding_service=embedder, vector_index=vidx, bm25_index=bm25)
        llm = _StubLLM(
            lambda _prompt, **_kw: _RawQAResponse(
                status="answered",
                answer="Acme Corp is in Seattle with $100 million FY 2024 revenue and 18% operating margin.",
                claims=(
                    _RawQAClaim(
                        text="Acme Corp is headquartered in Seattle, Washington and reported FY 2024 revenue of $100 million.",
                        citations=(
                            _RawQACitation(
                                document_id="doc-1",
                                page_number=1,
                                quote="Acme Corp FY 2024 revenue was $100 million.",
                                fact_id="f-rev",
                            ),
                        ),
                        is_verified=True,
                    ),
                    _RawQAClaim(
                        text="Acme Corp FY 2024 operating margin was 18%.",
                        citations=(
                            _RawQACitation(
                                document_id="doc-2",
                                page_number=3,
                                quote="Acme Corp FY 2024 operating margin was 18%.",
                                fact_id="f-margin",
                            ),
                        ),
                        is_verified=True,
                    ),
                ),
            )
        )
        resp = asyncio.run(
            answer_question(
                reader, retriever, llm,
                "What were Acme Corp revenue and operating margin in FY 2024?",
                config, store=store,
            )
        )
        assert len(llm.calls) == 1
        assert resp.status == "answered"
        assert "$100 million" in resp.answer
        assert "18%" in resp.answer
        assert len(resp.citations) == 2
        assert all(c.verified_on_page for c in resp.citations)
        assert resp.usage is not None and resp.usage.total_tokens == 165
    finally:
        vidx.close()
        bm25.close()


def test_b5_empty_collection_no_results_degraded_and_stale_index(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    repo = SqliteRepository(config.core)
    store = IntelligenceStore(config)

    # 1. Empty collection -> no LLM call, insufficient_evidence
    repo.register_collection("col-empty", documents=[])
    r_empty = SqliteCollectionReader("col-empty", config=config.core)
    llm_fail_if_called = _StubLLM(lambda *_a, **_kw: AssertionError("LLM should not be called"))
    bm25_empty = build_or_load_bm25_index(r_empty, config)
    try:
        ret_empty = HybridRetriever(config, bm25_index=bm25_empty)
        resp_empty = asyncio.run(
            answer_question(r_empty, ret_empty, llm_fail_if_called, "What is revenue?", config, mode="bm25")
        )
        assert resp_empty.status == "insufficient_evidence"
        assert len(llm_fail_if_called.calls) == 0
    finally:
        bm25_empty.close()

    # 2. Degraded retrieval (BM25 only succeeds when vector index missing) + Stale index
    col = "col-stale-deg"
    t_orig = "Delta Co revenue was $55 million in 2024."
    _seed_page(repo, col, "doc-1", 1, t_orig)
    reader = SqliteCollectionReader(col, config=config.core)
    bm25 = build_or_load_bm25_index(reader, config)
    # Modify page AFTER indexing to trigger stale index!
    t_new = "Delta Co revenue was $55 million in 2024 with revised notes."
    _seed_page(repo, col, "doc-1", 1, t_new)
    try:
        # Hybrid retriever with missing vector index -> degrades to BM25 + detects staleness!
        retriever = HybridRetriever(config, bm25_index=bm25)
        llm = _StubLLM(
            lambda _p, **_kw: _RawQAResponse(
                status="answered",
                answer="Delta Co revenue was $55 million in 2024.",
                claims=(
                    _RawQAClaim(
                        text="Delta Co revenue was $55 million in 2024.",
                        citations=(
                            _RawQACitation(
                                document_id="doc-1",
                                page_number=1,
                                quote="Delta Co revenue was $55 million in 2024.",
                            ),
                        ),
                    ),
                ),
            )
        )
        resp = asyncio.run(answer_question(reader, retriever, llm, "What was Delta Co revenue?", config, store=store))
        assert resp.status == "answered"
        assert any("Vector retrieval failed" in w or "degraded" in w.lower() for w in resp.coverage_warnings)
        assert any("stale" in w.lower() for w in resp.coverage_warnings)
        assert all(not c.verified_on_page for c in resp.citations)

        # Zero retrieval hits -> insufficient_evidence, 0 LLM calls
        resp_none = asyncio.run(
            answer_question(reader, retriever, llm_fail_if_called, "unrelatedquantumterm", config, store=store)
        )
        assert resp_none.status == "insufficient_evidence"
    finally:
        bm25.close()


def test_b5_provider_failure_prompt_bounding_and_collection_isolation(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    repo = SqliteRepository(config.core)
    store = IntelligenceStore(config)
    col = "col-bounds"

    long_text = "Alpha Systems EBITDA was $25 million in 2024. " + (" fillerword" * 400)
    _seed_page(repo, col, "doc-1", 1, long_text)
    reader = SqliteCollectionReader(col, config=config.core)
    bm25 = build_or_load_bm25_index(reader, config)
    try:
        retriever = HybridRetriever(config, bm25_index=bm25)

        # Prompt bound enforcement
        captured: list[str] = []

        def _cap(prompt: str, **_kw: Any) -> _RawQAResponse:
            captured.append(prompt)
            return _RawQAResponse(
                status="answered",
                answer="Alpha Systems EBITDA was $25 million.",
                claims=(
                    _RawQAClaim(
                        text="Alpha Systems EBITDA was $25 million in 2024.",
                        citations=(
                            _RawQACitation(
                                document_id="doc-1",
                                page_number=1,
                                quote="Alpha Systems EBITDA was $25 million in 2024.",
                            ),
                        ),
                    ),
                ),
            )

        resp = asyncio.run(
            answer_question(
                reader, retriever, _StubLLM(_cap), "What is Alpha Systems EBITDA?", config,
                store=store, mode="bm25", max_prompt_chars=700,
            )
        )
        assert len(captured[0]) <= 700
        assert any("truncated" in w.lower() for w in resp.coverage_warnings)

        # Transient/exhausted LLM error -> QuestionAnsweringError
        with pytest.raises(QuestionAnsweringError):
            asyncio.run(
                answer_question(
                    reader, retriever,
                    _StubLLM(lambda *_a, **_kw: OpenAIRetryExhaustedError("rate limit")),
                    "What is Alpha Systems EBITDA?", config, mode="bm25",
                )
            )

        # Auth/config error propagates directly
        with pytest.raises(OpenAIAuthenticationError):
            asyncio.run(
                answer_question(
                    reader, retriever,
                    _StubLLM(lambda *_a, **_kw: OpenAIAuthenticationError("bad key")),
                    "What is Alpha Systems EBITDA?", config, mode="bm25",
                )
            )

        # Cross-collection retrieval result rejected
        foreign_res = RetrievalResult(
            collection_id="other-col",
            query="q",
            corpus_fingerprint="fp-other",
        )
        with pytest.raises(ValueError, match="other-col"):
            asyncio.run(
                answer_question(
                    reader, None, _StubLLM(_cap), "q", config, retrieval_result=foreign_res,
                )
            )
    finally:
        bm25.close()


def test_b5_citation_validation_all_failure_modes_and_refusal(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    repo = SqliteRepository(config.core)
    store = IntelligenceStore(config)
    col = "col-cit-val"

    t1 = "Acme Corp revenue was $100 million in FY 2024."
    t2 = "Beta Ltd debt facility limit is $50 million."
    f_ver = FactRecord(
        collection_id=col, document_id="doc-1", page_number=1, fact_id="f-1",
        evidence_text=t1, raw_value="$100 million", normalized_value="100000000",
        unit="USD", metric="revenue", entity="Acme Corp", period="FY 2024", extraction_method="deterministic",
    )
    f_unv = FactRecord(
        collection_id=col, document_id="doc-2", page_number=2, fact_id="f-2-unv",
        evidence_text=t2, raw_value="$50 million", normalized_value="50000000",
        unit="USD", metric="debt facility", entity="Beta Ltd", period="FY 2024", extraction_method="deterministic",
    )
    _seed_page(repo, col, "doc-1", 1, t1, facts=(f_ver,))
    _seed_page(repo, col, "doc-2", 2, t2, facts=(f_unv,))
    store.save_verifications(
        col,
        [
            VerificationOutcome(
                collection_id=col, document_id="doc-1", page_number=1, fact_id="f-1",
                status="verified", method="deterministic_check", rationale="OK", page_hash=compute_page_hash(t1),
            )
        ],
    )

    reader = SqliteCollectionReader(col, config=config.core)
    pages = {("doc-1", 1): reader.get_page("doc-1", 1), ("doc-2", 2): reader.get_page("doc-2", 2)}
    evs = (
        RetrievedEvidence(
            collection_id=col, document_id="doc-1", page_number=1, source_id="ch-1",
            source_type="chunk", snippet=t1, page_text=t1, rrf_score=0.03,
            page_status="processed", source_page_verified=True,
        ),
        RetrievedEvidence(
            collection_id=col, document_id="doc-2", page_number=2, source_id="ch-2",
            source_type="chunk", snippet=t2, page_text=t2, rrf_score=0.02,
            page_status="processed", source_page_verified=True,
        ),
    )
    fmap = {"f-1": f_ver, "f-2-unv": f_unv}
    pmap = {("doc-1", 1): (f_ver,), ("doc-2", 2): (f_unv,)}

    def _run_val(raw: _RawQAResponse, *, require_verified: bool = False) -> Any:
        return validate_qa_claims(
            collection_id=col,
            raw_response=raw,
            retrieved_evidence=evs,
            hydrated_pages=pages,
            facts_by_id=fmap,
            facts_by_page=pmap,
            index_stale=False,
            require_verified=require_verified,
        )

    # Wrong page -> refused
    v_wrong_page = _run_val(
        _RawQAResponse(
            status="answered", answer="x",
            claims=(_RawQAClaim(text="Acme Corp revenue was $100 million.", citations=(_RawQACitation(document_id="doc-1", page_number=9, quote=t1),)),),
        )
    )
    assert v_wrong_page.status == "insufficient_evidence"

    # Wrong document -> refused
    v_wrong_doc = _run_val(
        _RawQAResponse(
            status="answered", answer="x",
            claims=(_RawQAClaim(text="Acme Corp revenue was $100 million.", citations=(_RawQACitation(document_id="doc-999", page_number=1, quote=t1),)),),
        )
    )
    assert v_wrong_doc.status == "insufficient_evidence"

    # Wrong collection -> refused
    v_wrong_col = _run_val(
        _RawQAResponse(
            status="answered", answer="x",
            claims=(_RawQAClaim(text="Acme Corp revenue was $100 million.", citations=(_RawQACitation(collection_id="other", document_id="doc-1", page_number=1, quote=t1),)),),
        )
    )
    assert v_wrong_col.status == "insufficient_evidence"

    # Fabricated quote -> refused
    v_fab_quote = _run_val(
        _RawQAResponse(
            status="answered", answer="x",
            claims=(_RawQAClaim(text="Acme Corp revenue was $100 million.", citations=(_RawQACitation(document_id="doc-1", page_number=1, quote="Invented quote text."),)),),
        )
    )
    assert v_fab_quote.status == "insufficient_evidence"

    # Nonexistent fact_id -> refused
    v_bad_fid = _run_val(
        _RawQAResponse(
            status="answered", answer="x",
            claims=(_RawQAClaim(text="Acme Corp revenue was $100 million.", citations=(_RawQACitation(document_id="doc-1", page_number=1, quote=t1, fact_id="f-bogus"),)),),
        )
    )
    assert v_bad_fid.status == "insufficient_evidence"

    # Quote present on page, but unsupported numerical claim ($250M vs $100M) -> refused!
    v_bad_num = _run_val(
        _RawQAResponse(
            status="answered", answer="x",
            claims=(_RawQAClaim(text="Acme Corp revenue was $250 million in FY 2024.", citations=(_RawQACitation(document_id="doc-1", page_number=1, quote=t1, fact_id="f-1"),)),),
        )
    )
    assert v_bad_num.status == "insufficient_evidence"

    # Quote present on page, but completely unrelated claim topic -> refused!
    v_unrel_claim = _run_val(
        _RawQAResponse(
            status="answered", answer="x",
            claims=(_RawQAClaim(text="Gamma Industries filed bankruptcy protection across eastern jurisdictions yesterday.", citations=(_RawQACitation(document_id="doc-1", page_number=1, quote=t1),)),),
        )
    )
    assert v_unrel_claim.status == "insufficient_evidence"

    # Unverified evidence: labeled unverified normally, refused under require_verified=True!
    v_unv_norm = _run_val(
        _RawQAResponse(
            status="answered", answer="x",
            claims=(_RawQAClaim(text="Beta Ltd debt facility limit is $50 million.", citations=(_RawQACitation(document_id="doc-2", page_number=2, quote=t2, fact_id="f-2-unv"),)),),
        ),
        require_verified=False,
    )
    assert v_unv_norm.status == "answered"
    assert not v_unv_norm.citations[0].verified_on_page
    assert "[Unverified]" in v_unv_norm.answer

    v_unv_strict = _run_val(
        _RawQAResponse(
            status="answered", answer="x",
            claims=(_RawQAClaim(text="Beta Ltd debt facility limit is $50 million.", citations=(_RawQACitation(document_id="doc-2", page_number=2, quote=t2, fact_id="f-2-unv"),)),),
        ),
        require_verified=True,
    )
    assert v_unv_strict.status == "insufficient_evidence"

    # Duplicate citations collapsed, multiple distinct citations preserved; missing fact_id=None still works for verified page quote.
    v_multi_dup = _run_val(
        _RawQAResponse(
            status="answered", answer="x",
            claims=(
                _RawQAClaim(
                    text="Acme Corp revenue was $100 million in FY 2024.",
                    citations=(
                        _RawQACitation(document_id="doc-1", page_number=1, quote=t1, fact_id="f-1"),
                        _RawQACitation(document_id="doc-1", page_number=1, quote=t1, fact_id="f-1"),
                    ),
                ),
                _RawQAClaim(
                    text="Beta Ltd debt facility limit is $50 million.",
                    citations=(_RawQACitation(document_id="doc-2", page_number=2, quote=t2, fact_id=None),),
                ),
            ),
        )
    )
    assert v_multi_dup.status == "answered"
    assert len(v_multi_dup.citations) == 2


def test_b5_refusal_on_missing_failed_pages_and_contradictory_evidence(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    repo = SqliteRepository(config.core)
    store = IntelligenceStore(config)

    # Failed page refusal without calling LLM
    col_fail = "col-failed-pg"
    _seed_page(repo, col_fail, "doc-f", 1, "", status="failed")
    r_fail = SqliteCollectionReader(col_fail, config=config.core)
    failed_res = RetrievalResult(
        collection_id=col_fail,
        query="What is EBITDA?",
        corpus_fingerprint="fp-1",
        hits=(
            RetrievedEvidence(
                collection_id=col_fail, document_id="doc-f", page_number=1,
                source_id="ch-f", source_type="chunk", snippet="failed placeholder",
                page_text="", rrf_score=0.01, page_status="failed", source_page_verified=False,
            ),
        ),
    )
    llm_unused = _StubLLM(lambda *_a, **_kw: AssertionError("Should not call LLM when all pages failed"))
    resp_fail = asyncio.run(
        answer_question(r_fail, None, llm_unused, "What is EBITDA?", config, store=store, retrieval_result=failed_res)
    )
    assert resp_fail.status == "insufficient_evidence"
    assert len(llm_unused.calls) == 0

    # Contradictory evidence: picking one side silently -> refused; reporting both sides -> answered with conflict warning
    col_con = "col-qa-conflict"
    t_a = "Acme Corp revenue in FY 2024 was $100 million."
    t_b = "Acme Corp revenue in FY 2024 was $140 million."
    fa = FactRecord(
        collection_id=col_con, document_id="doc-a", page_number=1, fact_id="f-ca",
        evidence_text=t_a, raw_value="$100 million", normalized_value="100000000",
        unit="USD", metric="revenue", entity="Acme Corp", period="FY 2024", extraction_method="deterministic",
    )
    fb = FactRecord(
        collection_id=col_con, document_id="doc-b", page_number=1, fact_id="f-cb",
        evidence_text=t_b, raw_value="$140 million", normalized_value="140000000",
        unit="USD", metric="revenue", entity="Acme Corp", period="FY 2024", extraction_method="deterministic",
    )
    _seed_page(repo, col_con, "doc-a", 1, t_a, facts=(fa,))
    _seed_page(repo, col_con, "doc-b", 1, t_b, facts=(fb,))
    r_con = SqliteCollectionReader(col_con, config=config.core)
    con_res = RetrievalResult(
        collection_id=col_con,
        query="Acme Corp FY 2024 revenue",
        corpus_fingerprint="fp-con",
        hits=(
            RetrievedEvidence(
                collection_id=col_con, document_id="doc-a", page_number=1, source_id="ch-a",
                source_type="chunk", snippet=t_a, page_text=t_a, rrf_score=0.03,
                page_status="processed", source_page_verified=True,
            ),
            RetrievedEvidence(
                collection_id=col_con, document_id="doc-b", page_number=1, source_id="ch-b",
                source_type="chunk", snippet=t_b, page_text=t_b, rrf_score=0.03,
                page_status="processed", source_page_verified=True,
            ),
        ),
    )

    llm_one_sided = _StubLLM(
        lambda _p, **_kw: _RawQAResponse(
            status="answered",
            answer="Acme Corp revenue in FY 2024 was $100 million.",
            claims=(
                _RawQAClaim(
                    text="Acme Corp revenue in FY 2024 was $100 million.",
                    citations=(_RawQACitation(document_id="doc-a", page_number=1, quote=t_a, fact_id="f-ca"),),
                ),
            ),
        )
    )
    resp_one_sided = asyncio.run(
        answer_question(r_con, None, llm_one_sided, "Acme Corp FY 2024 revenue", config, store=store, retrieval_result=con_res)
    )
    assert resp_one_sided.status == "insufficient_evidence"

    llm_balanced = _StubLLM(
        lambda _p, **_kw: _RawQAResponse(
            status="answered",
            answer="Sources conflict: doc-a reports $100 million whereas doc-b reports $140 million.",
            claims=(
                _RawQAClaim(
                    text="Doc A reports Acme Corp revenue in FY 2024 was $100 million, whereas Doc B reports $140 million.",
                    citations=(
                        _RawQACitation(document_id="doc-a", page_number=1, quote=t_a, fact_id="f-ca"),
                        _RawQACitation(document_id="doc-b", page_number=1, quote=t_b, fact_id="f-cb"),
                    ),
                ),
            ),
        )
    )
    resp_balanced = asyncio.run(
        answer_question(r_con, None, llm_balanced, "Acme Corp FY 2024 revenue", config, store=store, retrieval_result=con_res)
    )
    assert resp_balanced.status == "answered"
    assert any("conflicting values" in w.lower() for w in resp_balanced.coverage_warnings)


def test_b5_fix1_entity_value_association_same_page_and_fact_id(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    repo = SqliteRepository(config.core)
    store = IntelligenceStore(config)
    col = "col-fix1-assoc"

    page_text = (
        "Acme Corp revenue was $100 million in FY 2024.\n"
        "Beta Ltd revenue was $200 million in FY 2024."
    )
    f_acme = FactRecord(
        collection_id=col,
        document_id="doc-1",
        page_number=1,
        fact_id="f-acme",
        evidence_text="Acme Corp revenue was $100 million in FY 2024.",
        raw_value="$100 million",
        normalized_value="100000000",
        unit="USD",
        metric="revenue",
        entity="Acme Corp",
        period="FY 2024",
        extraction_method="deterministic",
    )
    f_beta = FactRecord(
        collection_id=col,
        document_id="doc-1",
        page_number=1,
        fact_id="f-beta",
        evidence_text="Beta Ltd revenue was $200 million in FY 2024.",
        raw_value="$200 million",
        normalized_value="200000000",
        unit="USD",
        metric="revenue",
        entity="Beta Ltd",
        period="FY 2024",
        extraction_method="deterministic",
    )
    _seed_page(repo, col, "doc-1", 1, page_text, facts=(f_acme, f_beta))
    phash = compute_page_hash(page_text)
    store.save_verifications(
        col,
        [
            VerificationOutcome(
                collection_id=col, document_id="doc-1", page_number=1, fact_id="f-acme",
                status="verified", method="deterministic_check", rationale="OK", page_hash=phash,
            ),
            VerificationOutcome(
                collection_id=col, document_id="doc-1", page_number=1, fact_id="f-beta",
                status="verified", method="deterministic_check", rationale="OK", page_hash=phash,
            ),
        ],
    )
    reader = SqliteCollectionReader(col, config=config.core)
    res = RetrievalResult(
        collection_id=col,
        query="Acme and Beta revenue",
        corpus_fingerprint="fp-assoc",
        hits=(
            RetrievedEvidence(
                collection_id=col, document_id="doc-1", page_number=1, source_id="ch-1",
                source_type="chunk", snippet=page_text, page_text=page_text, rrf_score=0.03,
                page_status="processed", source_page_verified=True,
            ),
        ),
    )

    def _run(raw: _RawQAResponse) -> Any:
        return asyncio.run(
            answer_question(
                reader, None, _StubLLM(lambda _p, **_kw: raw),
                "What was revenue?", config, store=store, retrieval_result=res,
            )
        )

    # 1. Cross-entity mismatch without fact_id -> MUST refuse
    bad_no_fid = _run(
        _RawQAResponse(
            status="answered",
            answer="Beta Ltd revenue was $100 million.",
            claims=(
                _RawQAClaim(
                    text="Beta Ltd revenue was $100 million.",
                    citations=(_RawQACitation(document_id="doc-1", page_number=1, quote=page_text),),
                ),
            ),
        )
    )
    assert bad_no_fid.status == "insufficient_evidence"

    # 2. Valid fact_id (f-acme) with mismatched entity (Beta Ltd) -> MUST refuse
    bad_ent_fid = _run(
        _RawQAResponse(
            status="answered",
            answer="Beta Ltd revenue was $100 million.",
            claims=(
                _RawQAClaim(
                    text="Beta Ltd revenue was $100 million.",
                    citations=(_RawQACitation(document_id="doc-1", page_number=1, quote=f_acme.evidence_text, fact_id="f-acme"),),
                ),
            ),
        )
    )
    assert bad_ent_fid.status == "insufficient_evidence"

    # 3. Valid fact_id (f-acme) with mismatched numeric value ($200 million) -> MUST refuse
    bad_num_fid = _run(
        _RawQAResponse(
            status="answered",
            answer="Acme Corp revenue was $200 million.",
            claims=(
                _RawQAClaim(
                    text="Acme Corp revenue was $200 million.",
                    citations=(_RawQACitation(document_id="doc-1", page_number=1, quote=f_acme.evidence_text, fact_id="f-acme"),),
                ),
            ),
        )
    )
    assert bad_num_fid.status == "insufficient_evidence"

    # 4. Correct Acme $100M claim passes
    ok_acme = _run(
        _RawQAResponse(
            status="answered",
            answer="Acme Corp revenue was $100 million.",
            claims=(
                _RawQAClaim(
                    text="Acme Corp revenue was $100 million in FY 2024.",
                    citations=(_RawQACitation(document_id="doc-1", page_number=1, quote=f_acme.evidence_text, fact_id="f-acme"),),
                ),
            ),
        )
    )
    assert ok_acme.status == "answered"

    # 5. Correct Beta $200M claim passes (even without fact_id)
    ok_beta = _run(
        _RawQAResponse(
            status="answered",
            answer="Beta Ltd revenue was $200 million.",
            claims=(
                _RawQAClaim(
                    text="Beta Ltd revenue was $200 million in FY 2024.",
                    citations=(_RawQACitation(document_id="doc-1", page_number=1, quote=f_beta.evidence_text),),
                ),
            ),
        )
    )
    assert ok_beta.status == "answered"

    # 6. Multiple entities & values in separate sentences on the same page pass cleanly
    ok_both = _run(
        _RawQAResponse(
            status="answered",
            answer="Acme Corp revenue was $100 million and Beta Ltd revenue was $200 million.",
            claims=(
                _RawQAClaim(
                    text="Acme Corp revenue was $100 million. Beta Ltd revenue was $200 million.",
                    citations=(_RawQACitation(document_id="doc-1", page_number=1, quote=page_text),),
                ),
            ),
        )
    )
    assert ok_both.status == "answered"


def test_b5_fix2_conflict_must_disclose_all_values_and_conflict(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    repo = SqliteRepository(config.core)
    store = IntelligenceStore(config)
    col = "col-fix2-conflict"

    t_a = "Acme Corp revenue in FY 2024 was $100 million."
    t_b = "Acme Corp revenue in FY 2024 was $140 million."
    fa = FactRecord(
        collection_id=col, document_id="doc-a", page_number=1, fact_id="f-ca",
        evidence_text=t_a, raw_value="$100 million", normalized_value="100000000",
        unit="USD", metric="revenue", entity="Acme Corp", period="FY 2024", extraction_method="deterministic",
    )
    fb = FactRecord(
        collection_id=col, document_id="doc-b", page_number=1, fact_id="f-cb",
        evidence_text=t_b, raw_value="$140 million", normalized_value="140000000",
        unit="USD", metric="revenue", entity="Acme Corp", period="FY 2024", extraction_method="deterministic",
    )
    _seed_page(repo, col, "doc-a", 1, t_a, facts=(fa,))
    _seed_page(repo, col, "doc-b", 1, t_b, facts=(fb,))
    reader = SqliteCollectionReader(col, config=config.core)
    con_res = RetrievalResult(
        collection_id=col,
        query="Acme Corp FY 2024 revenue",
        corpus_fingerprint="fp-fix2",
        hits=(
            RetrievedEvidence(
                collection_id=col, document_id="doc-a", page_number=1, source_id="ch-a",
                source_type="chunk", snippet=t_a, page_text=t_a, rrf_score=0.03,
                page_status="processed", source_page_verified=True,
            ),
            RetrievedEvidence(
                collection_id=col, document_id="doc-b", page_number=1, source_id="ch-b",
                source_type="chunk", snippet=t_b, page_text=t_b, rrf_score=0.03,
                page_status="processed", source_page_verified=True,
            ),
        ),
    )

    def _ask(raw: _RawQAResponse) -> Any:
        return asyncio.run(
            answer_question(
                reader, None, _StubLLM(lambda _p, **_kw: raw),
                "What was Acme Corp FY 2024 revenue?", config, store=store, retrieval_result=con_res,
            )
        )

    c_both = (
        _RawQACitation(document_id="doc-a", page_number=1, quote=t_a, fact_id="f-ca"),
        _RawQACitation(document_id="doc-b", page_number=1, quote=t_b, fact_id="f-cb"),
    )

    # 1. Generic "conflict" word + only one value -> MUST refuse
    r1 = _ask(
        _RawQAResponse(
            status="answered", answer="Sources conflict; revenue was $100 million.",
            claims=(_RawQAClaim(text="Sources conflict; Acme Corp revenue was $100 million.", citations=(c_both[0],)),),
        )
    )
    assert r1.status == "insufficient_evidence"

    # 2. Generic "however" + only one value -> MUST refuse
    r2 = _ask(
        _RawQAResponse(
            status="answered", answer="Revenue was $100 million, however.",
            claims=(_RawQAClaim(text="Acme Corp revenue was $100 million, however.", citations=(c_both[0],)),),
        )
    )
    assert r2.status == "insufficient_evidence"

    # 3. Both values present WITHOUT conflict explanation -> MUST refuse
    r3 = _ask(
        _RawQAResponse(
            status="answered", answer="Acme Corp revenue was $100 million and $140 million.",
            claims=(_RawQAClaim(text="Acme Corp revenue in FY 2024 was $100 million and $140 million.", citations=c_both),),
        )
    )
    assert r3.status == "insufficient_evidence"

    # 4. Generic word "conflict" WITHOUT both values -> MUST refuse
    r4 = _ask(
        _RawQAResponse(
            status="answered", answer="Sources conflict on Acme Corp revenue.",
            claims=(_RawQAClaim(text="Sources conflict on Acme Corp FY 2024 revenue.", citations=(c_both[0],)),),
        )
    )
    assert r4.status == "insufficient_evidence"

    # 5. Both values disclosed + explicit conflict explanation + valid citations (including normalized equivalent $140,000,000) -> MUST accept
    r5 = _ask(
        _RawQAResponse(
            status="answered",
            answer="Sources report $100 million and $140,000,000, respectively; the values conflict.",
            claims=(
                _RawQAClaim(
                    text="Sources report Acme Corp revenue was $100 million and $140,000,000, respectively; the values conflict.",
                    citations=c_both,
                ),
            ),
        )
    )
    assert r5.status == "answered"
    assert len(r5.citations) == 2


def test_b5_final_linked_fact_entity_loopholes(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    repo = SqliteRepository(config.core)
    store = IntelligenceStore(config)
    col = "col-final-ent-loop"

    page_text = (
        "Acme Corp acquired Beta Ltd; revenue was $100 million.\n"
        "Revenue was $300 million.\n"
        "Beta Ltd revenue was $200 million."
    )
    f_multi_mention = FactRecord(
        collection_id=col,
        document_id="doc-1",
        page_number=1,
        fact_id="f-multi-ent",
        evidence_text="Acme Corp acquired Beta Ltd; revenue was $100 million.",
        raw_value="$100 million",
        normalized_value="100000000",
        unit="USD",
        metric="revenue",
        entity="Acme Corp",
        extraction_method="deterministic",
    )
    f_missing_ent = FactRecord(
        collection_id=col,
        document_id="doc-1",
        page_number=1,
        fact_id="f-missing-ent",
        evidence_text="Revenue was $300 million.",
        raw_value="$300 million",
        normalized_value="300000000",
        unit="USD",
        metric="revenue",
        entity=None,
        extraction_method="deterministic",
    )
    f_beta = FactRecord(
        collection_id=col,
        document_id="doc-1",
        page_number=1,
        fact_id="f-beta-ok",
        evidence_text="Beta Ltd revenue was $200 million.",
        raw_value="$200 million",
        normalized_value="200000000",
        unit="USD",
        metric="revenue",
        entity="Beta Ltd",
        extraction_method="deterministic",
    )
    _seed_page(repo, col, "doc-1", 1, page_text, facts=(f_multi_mention, f_missing_ent, f_beta))
    reader = SqliteCollectionReader(col, config=config.core)
    res = RetrievalResult(
        collection_id=col,
        query="Acme Beta revenue",
        corpus_fingerprint="fp-loop",
        hits=(
            RetrievedEvidence(
                collection_id=col, document_id="doc-1", page_number=1, source_id="ch-1",
                source_type="chunk", snippet=page_text, page_text=page_text, rrf_score=0.03,
                page_status="processed", source_page_verified=True,
            ),
        ),
    )

    def _run(raw: _RawQAResponse) -> Any:
        return asyncio.run(
            answer_question(
                reader, None, _StubLLM(lambda _p, **_kw: raw),
                "What was revenue?", config, store=store, retrieval_result=res,
            )
        )

    # 1. Linked fact has missing entity, claim names Acme Corp -> MUST reject
    r_miss = _run(
        _RawQAResponse(
            status="answered",
            answer="Acme Corp revenue was $300 million.",
            claims=(
                _RawQAClaim(
                    text="Acme Corp revenue was $300 million.",
                    citations=(_RawQACitation(document_id="doc-1", page_number=1, quote=f_missing_ent.evidence_text, fact_id="f-missing-ent"),),
                ),
            ),
        )
    )
    assert r_miss.status == "insufficient_evidence"

    # 2. Linked fact mentions Beta Ltd in evidence_text, but entity field is ONLY Acme Corp -> Beta claim MUST reject
    r_mention = _run(
        _RawQAResponse(
            status="answered",
            answer="Beta Ltd revenue was $100 million.",
            claims=(
                _RawQAClaim(
                    text="Beta Ltd revenue was $100 million.",
                    citations=(_RawQACitation(document_id="doc-1", page_number=1, quote=f_multi_mention.evidence_text, fact_id="f-multi-ent"),),
                ),
            ),
        )
    )
    assert r_mention.status == "insufficient_evidence"

    # 3. Multi-fact claim where missing-entity fact supplies $300M for Acme Corp -> MUST reject
    r_multi_miss = _run(
        _RawQAResponse(
            status="answered",
            answer="Acme Corp revenue was $300 million and Beta Ltd revenue was $200 million.",
            claims=(
                _RawQAClaim(
                    text="Acme Corp revenue was $300 million and Beta Ltd revenue was $200 million.",
                    citations=(
                        _RawQACitation(document_id="doc-1", page_number=1, quote=f_missing_ent.evidence_text, fact_id="f-missing-ent"),
                        _RawQACitation(document_id="doc-1", page_number=1, quote=f_beta.evidence_text, fact_id="f-beta-ok"),
                    ),
                ),
            ),
        )
    )
    assert r_multi_miss.status == "insufficient_evidence"

    # 4. Valid Acme ($100M via f-multi-ent) and Beta ($200M via f-beta-ok) claims pass cleanly
    r_valid = _run(
        _RawQAResponse(
            status="answered",
            answer="Acme Corp revenue was $100 million and Beta Ltd revenue was $200 million.",
            claims=(
                _RawQAClaim(
                    text="Acme Corp revenue was $100 million.",
                    citations=(_RawQACitation(document_id="doc-1", page_number=1, quote=f_multi_mention.evidence_text, fact_id="f-multi-ent"),),
                ),
                _RawQAClaim(
                    text="Beta Ltd revenue was $200 million.",
                    citations=(_RawQACitation(document_id="doc-1", page_number=1, quote=f_beta.evidence_text, fact_id="f-beta-ok"),),
                ),
            ),
        )
    )
    assert r_valid.status == "answered"
    assert len(r_valid.citations) == 2
