"""Deterministic mocked tests for Developer B OpenAIEmbeddingService (no real API calls)."""

from __future__ import annotations

import asyncio
import logging
import math
from types import SimpleNamespace

import httpx
import numpy as np
import openai
import pytest

from core.config import Config
from core.models import ChunkRecord
from intelligence.config import IntelligenceConfig
from intelligence.embeddings import (
    KNOWN_EMBEDDING_DIMENSIONS,
    OpenAIEmbeddingInputError,
    OpenAIEmbeddingService,
    OpenAIEmbeddingValidationError,
    generate_embeddings,
    normalize_embeddings,
    resolve_embedding_dimension,
)
from intelligence.llm_client import (
    ModelPricing,
    OpenAIAuthenticationError,
    OpenAIBudgetExceededError,
    OpenAIConfigurationError,
    OpenAIRateLimitError,
    OpenAIRetryExhaustedError,
)
from intelligence.schemas import IndexableUnit
from intelligence.store import IntelligenceStore


def _make_config(
    tmp_path,
    *,
    api_key: str | None = "sk-test-secret-key-1234567890",
    embedding_model: str = "text-embedding-3-small",
    embedding_dimensions: int | None = None,
    embedding_batch_size: int = 4,
    max_concurrency: int = 2,
    max_retries: int = 2,
    max_tokens: int = 100_000,
    max_cost_usd: float | None = None,
) -> IntelligenceConfig:
    core = Config(
        database_path=tmp_path / "db" / "ledis.sqlite3",
        processed_dir=tmp_path / "processed",
        index_dir=tmp_path / "indexes",
        openai_api_key=api_key,  # type: ignore[arg-type]
        openai_model="gpt-4o-mini",
        openai_max_concurrency=max_concurrency,
        openai_timeout_seconds=10.0,
    )
    return IntelligenceConfig(
        core=core,
        embedding_model=embedding_model,
        embedding_dimensions=embedding_dimensions,
        embedding_batch_size=embedding_batch_size,
        llm_max_retries=max_retries,
        llm_base_backoff_seconds=0.01,
        llm_max_backoff_seconds=0.05,
        max_tokens_per_collection=max_tokens,
        max_cost_usd_per_collection=max_cost_usd,
    )


def _fake_embedding_response(
    vectors: list[list[float]],
    *,
    indices: list[int] | None = None,
    model: str = "text-embedding-3-small",
    prompt_tokens: int | None = 20,
    omit_usage: bool = False,
) -> SimpleNamespace:
    order = indices if indices is not None else list(range(len(vectors)))
    data = [
        SimpleNamespace(index=idx, embedding=vec)
        for idx, vec in zip(order, vectors)
    ]
    usage = None if omit_usage else SimpleNamespace(prompt_tokens=prompt_tokens, total_tokens=prompt_tokens)
    return SimpleNamespace(data=data, model=model, usage=usage)


class _FakeAsyncEmbeddingsSDK:
    def __init__(self, handler=None) -> None:
        self.calls: list[dict] = []
        self._handler = handler
        self.closed = False
        self.embeddings = SimpleNamespace(create=self._create)

    async def _create(self, **kwargs):
        self.calls.append(kwargs)
        if self._handler is not None:
            result = self._handler(kwargs)
            if asyncio.iscoroutine(result):
                return await result
            return result
        texts = kwargs["input"]
        dim = kwargs.get("dimensions") or 4
        vecs = [[float(i + 1), float(i + 2), 0.5, 0.25] + [0.0] * max(0, dim - 4) for i in range(len(texts))]
        return _fake_embedding_response(vecs, model=kwargs["model"], prompt_tokens=len(texts) * 5)

    async def close(self) -> None:
        self.closed = True


def _httpx_response(status_code: int) -> httpx.Response:
    return httpx.Response(
        status_code,
        request=httpx.Request("POST", "https://api.openai.com/v1/embeddings"),
    )


def test_dimension_registry_and_normalization_validation():
    assert KNOWN_EMBEDDING_DIMENSIONS["text-embedding-3-small"] == 1536
    assert KNOWN_EMBEDDING_DIMENSIONS["text-embedding-3-large"] == 3072
    assert KNOWN_EMBEDDING_DIMENSIONS["text-embedding-ada-002"] == 1536

    assert resolve_embedding_dimension("text-embedding-3-small") == 1536
    assert resolve_embedding_dimension("text-embedding-3-small", 512) == 512
    assert resolve_embedding_dimension("custom-embedder", 16) == 16
    assert resolve_embedding_dimension("custom-embedder") is None

    with pytest.raises(OpenAIConfigurationError, match="fixed dimension"):
        resolve_embedding_dimension("text-embedding-ada-002", 512)

    normed = normalize_embeddings([[3.0, 4.0, 0.0], [0.0, 5.0, 12.0]])
    assert normed.dtype == np.float32
    assert normed.shape == (2, 3)
    np.testing.assert_allclose(np.linalg.norm(normed, axis=1), [1.0, 1.0], atol=1e-6)

    for bad in ([0.0, 0.0], [math.nan, 1.0], [math.inf, 1.0], []):
        with pytest.raises(OpenAIEmbeddingValidationError):
            normalize_embeddings(bad)


def test_embedding_service_configuration_and_lifecycle(tmp_path):
    no_key_cfg = _make_config(tmp_path, api_key=None)
    with pytest.raises(OpenAIConfigurationError, match="OPENAI_API_KEY"):
        OpenAIEmbeddingService(no_key_cfg)

    env_cfg = IntelligenceConfig.from_core(
        Config(openai_api_key="sk-test"),
        env={"LEDIS_EMBEDDING_DIMENSIONS": "256"},
    )
    assert env_cfg.embedding_dimensions == 256

    ext = _FakeAsyncEmbeddingsSDK()
    cfg = _make_config(tmp_path, embedding_dimensions=4)
    svc = OpenAIEmbeddingService(cfg, client=ext)

    async def _loop1():
        async with svc:
            vec = await svc.embed_query("query term")
            assert vec.shape == (4,)
            assert np.linalg.norm(vec) == pytest.approx(1.0, abs=1e-6)
        # Idempotent close leaves external client open
        await svc.aclose()
        assert svc.closed is True
        assert ext.closed is False

    asyncio.run(_loop1())
    with pytest.raises(OpenAIConfigurationError, match="closed"):
        asyncio.run(svc.embed_texts(["after close"]))

    svc_cross = OpenAIEmbeddingService(cfg, client=_FakeAsyncEmbeddingsSDK())
    asyncio.run(svc_cross.embed_texts(["first loop"]))
    with pytest.raises(OpenAIConfigurationError, match="different event loop"):
        asyncio.run(svc_cross.embed_texts(["second loop"]))


def test_embed_texts_batching_ordering_empty_and_invalid_inputs(tmp_path):
    cfg = _make_config(tmp_path, embedding_model="text-embedding-3-small", embedding_dimensions=4, embedding_batch_size=2)

    # Shuffled API response indices within each batch to prove input ordering is preserved.
    def shuffled_handler(kw):
        inputs = kw["input"]
        if len(inputs) == 2:
            # Return index 1 first, index 0 second, encoded distinctly from text content.
            v0 = [float(inputs[0].split("_")[1]), 1.0, 0.0, 0.0]
            v1 = [float(inputs[1].split("_")[1]), 1.0, 0.0, 0.0]
            return _fake_embedding_response([v1, v0], indices=[1, 0], model=kw["model"], prompt_tokens=10)
        v0 = [float(inputs[0].split("_")[1]), 1.0, 0.0, 0.0]
        return _fake_embedding_response([v0], indices=[0], model=kw["model"], prompt_tokens=5)

    sdk = _FakeAsyncEmbeddingsSDK(handler=shuffled_handler)
    svc = OpenAIEmbeddingService(cfg, client=sdk)

    async def _run():
        empty_res = await svc.embed_texts([])
        assert empty_res.vectors.shape == (0, 4)
        assert empty_res.vectors.dtype == np.float32
        assert empty_res.prompt_tokens == 0
        assert len(sdk.calls) == 0

        res = await svc.embed_texts(["doc_1", "doc_2", "doc_3", "doc_4", "doc_5"])
        assert len(sdk.calls) == 3  # 5 items / batch_size=2 -> 3 batch requests
        assert res.vectors.shape == (5, 4)
        assert res.dimension == 4
        assert res.prompt_tokens == 25
        np.testing.assert_allclose(np.linalg.norm(res.vectors, axis=1), np.ones(5), atol=1e-6)
        # Verify order matches input doc_1..doc_5 (monotonic increasing first-to-second component ratio)
        ratios = [res.vectors[i, 0] / res.vectors[i, 1] for i in range(5)]
        assert ratios == pytest.approx([1.0, 2.0, 3.0, 4.0, 5.0], abs=1e-5)

        for bad_input in ("single string", ["ok", "   "], ["", "ok"], ["ok", None]):
            with pytest.raises(OpenAIEmbeddingInputError):
                await svc.embed_texts(bad_input)  # type: ignore[arg-type]

    asyncio.run(_run())


def test_embed_texts_rejects_nonfinite_and_mismatched_dimensions(tmp_path):
    cfg = _make_config(tmp_path, embedding_model="text-embedding-3-small", embedding_dimensions=4)

    bad_vectors = [
        [[1.0, float("nan"), 0.0, 0.0]],
        [[1.0, float("inf"), 0.0, 0.0]],
        [[0.0, 0.0, 0.0, 0.0]],
        [[1.0, 2.0, 3.0]],  # Wrong dimension (3 != 4)
    ]
    for vec_batch in bad_vectors:
        sdk = _FakeAsyncEmbeddingsSDK(handler=lambda kw, vb=vec_batch: _fake_embedding_response(vb))
        svc = OpenAIEmbeddingService(cfg, client=sdk)
        with pytest.raises(OpenAIEmbeddingValidationError):
            asyncio.run(svc.embed_texts(["sample"]))

    # Missing/wrong count rejected too
    sdk_short = _FakeAsyncEmbeddingsSDK(handler=lambda kw: _fake_embedding_response([[1.0, 0.0, 0.0, 0.0]]))
    svc_short = OpenAIEmbeddingService(cfg, client=sdk_short)
    with pytest.raises(OpenAIEmbeddingValidationError):
        asyncio.run(svc_short.embed_texts(["one", "two"]))


def test_embed_retries_concurrency_and_secret_text_redaction(tmp_path, caplog):
    cfg = _make_config(tmp_path, embedding_dimensions=4, embedding_batch_size=2, max_concurrency=2, max_retries=2)
    sleep_delays: list[float] = []

    async def record_sleep(d: float) -> None:
        sleep_delays.append(d)

    # 1) Transient 429 + APITimeoutError recover on 3rd attempt
    attempts = 0

    def flaky_handler(kw):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise openai.RateLimitError("rate limited", response=_httpx_response(429), body=None)
        if attempts == 2:
            raise openai.APITimeoutError(request=httpx.Request("POST", "https://api.openai.com/v1/embeddings"))
        return _fake_embedding_response([[1.0, 0.0, 0.0, 0.0]], model=kw["model"], prompt_tokens=11)

    svc = OpenAIEmbeddingService(
        cfg,
        client=_FakeAsyncEmbeddingsSDK(handler=flaky_handler),
        sleep_fn=record_sleep,
        jitter_fn=lambda a, b: 1.0,
    )
    res = asyncio.run(svc.embed_texts(["CONFIDENTIAL DOCUMENT PHRASE"]))
    assert attempts == 3
    assert len(sleep_delays) == 2
    assert res.prompt_tokens == 11

    # 2) Auth error does NOT retry and redacts secrets; document text is never logged
    auth_calls = 0

    def auth_fail(kw):
        nonlocal auth_calls
        auth_calls += 1
        raise openai.AuthenticationError(
            "Invalid API key sk-test-secret-key-1234567890",
            response=_httpx_response(401),
            body=None,
        )

    svc_auth = OpenAIEmbeddingService(cfg, client=_FakeAsyncEmbeddingsSDK(handler=auth_fail), sleep_fn=record_sleep)
    with caplog.at_level(logging.DEBUG):
        with pytest.raises(OpenAIAuthenticationError) as exc_info:
            asyncio.run(svc_auth.embed_texts(["SUPER_SECRET_DOC_CONTENT_XYZ"]))
    assert auth_calls == 1
    assert "sk-test-secret-key" not in str(exc_info.value)
    assert "SUPER_SECRET_DOC_CONTENT_XYZ" not in caplog.text
    assert "sk-test-secret-key" not in caplog.text

    # 3) Retry exhaustion on 429 and timeout
    svc_rl = OpenAIEmbeddingService(
        cfg,
        client=_FakeAsyncEmbeddingsSDK(
            handler=lambda kw: (_ for _ in ()).throw(
                openai.RateLimitError("429", response=_httpx_response(429), body=None)
            )
        ),
        sleep_fn=record_sleep,
    )
    with pytest.raises(OpenAIRateLimitError):
        asyncio.run(svc_rl.embed_texts(["a"]))

    svc_to = OpenAIEmbeddingService(
        cfg,
        client=_FakeAsyncEmbeddingsSDK(
            handler=lambda kw: (_ for _ in ()).throw(
                openai.APITimeoutError(request=httpx.Request("POST", "https://api.openai.com/v1/embeddings"))
            )
        ),
        sleep_fn=record_sleep,
    )
    with pytest.raises(OpenAIRetryExhaustedError):
        asyncio.run(svc_to.embed_texts(["a"]))

    # 4) Concurrency semaphore caps simultaneous calls at max_concurrency=2
    active = 0
    peak = 0

    async def tracked_handler(kw):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.01)
        active -= 1
        return _fake_embedding_response([[1.0, 0.0, 0.0, 0.0] for _ in kw["input"]], prompt_tokens=4)

    svc_conc = OpenAIEmbeddingService(cfg, client=_FakeAsyncEmbeddingsSDK(handler=tracked_handler))
    res_conc = asyncio.run(svc_conc.embed_texts(["t1", "t2", "t3", "t4", "t5", "t6"]))
    assert peak == 2
    assert res_conc.vectors.shape == (6, 4)


def test_embedding_usage_accounting_unknown_usage_and_streaming_chunks(tmp_path):
    cfg = _make_config(tmp_path, embedding_dimensions=4, embedding_batch_size=2, max_tokens=100, max_cost_usd=0.01)
    store = IntelligenceStore(cfg)
    pricing = {"text-embedding-3-small": ModelPricing(input_cost_per_1m_tokens=20.0, output_cost_per_1m_tokens=0.0)}

    # Lazy generator detects any upfront materialization before yield #1
    pulled = 0

    def lazy_chunks():
        nonlocal pulled
        for idx in range(5):
            pulled += 1
            yield ChunkRecord(
                collection_id="col_emb",
                document_id="doc_1",
                page_number=1 + (idx // 2),
                chunk_id=f"c_{idx}",
                chunk_index=idx,
                text=f"Chunk body {idx}",
            )

    svc = OpenAIEmbeddingService(cfg, store=store, pricing=pricing, client=_FakeAsyncEmbeddingsSDK())

    async def _stream_test():
        batches = []
        async for batch in svc.iter_embed_chunks(lazy_chunks(), collection_id="col_emb"):
            if len(batches) == 0:
                # Only first batch of size 2 was pulled before first yield!
                assert pulled == 2
            batches.append(batch)
        return batches

    streamed = asyncio.run(_stream_test())
    assert [len(b.chunks) for b in streamed] == [2, 2, 1]
    assert pulled == 5

    totals = store.get_api_usage_totals("col_emb")
    assert totals.request_count == 3
    assert totals.prompt_tokens == 25  # 5 chunks * 5 tokens each in default fake
    assert totals.completion_tokens == 0
    assert totals.unknown_usage_count == 0
    assert totals.estimated_cost_usd == pytest.approx(25 * 20.0 / 1_000_000.0)

    # Omitted usage marks usage_known=False without fabricating zero and blocks strict budget
    sdk_omitted = _FakeAsyncEmbeddingsSDK(
        handler=lambda kw: _fake_embedding_response([[1.0, 0.0, 0.0, 0.0]], omit_usage=True)
    )
    svc_unk = OpenAIEmbeddingService(cfg, store=store, pricing=pricing, client=sdk_omitted)

    async def _run_omitted():
        unk_res = await svc_unk.embed_texts(["only one"], collection_id="col_emb_unk")
        assert unk_res.usage_known is False
        assert unk_res.prompt_tokens is None
        assert unk_res.usage is None
        assert store.get_api_usage_totals("col_emb_unk").unknown_usage_count == 1
        with pytest.raises(OpenAIBudgetExceededError, match="unknown token usage"):
            await svc_unk.embed_texts(["blocked"], collection_id="col_emb_unk")

    asyncio.run(_run_omitted())

    # generate_embeddings convenience wrapper on IndexableUnit
    units = [
        IndexableUnit(
            collection_id="col_u",
            document_id="d1",
            page_number=1,
            source_id="u1",
            source_type="chunk",
            chunk_index=0,
            text="Unit text one",
        )
    ]
    svc_units = OpenAIEmbeddingService(cfg, store=store, pricing=pricing, client=_FakeAsyncEmbeddingsSDK())
    vecs, usage = asyncio.run(generate_embeddings(units, svc_units))
    assert vecs.shape == (1, 4)
    assert usage is not None
    assert usage.completion_tokens == 0
