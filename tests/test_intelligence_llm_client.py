"""Deterministic mocked tests for Developer B OpenAIClient (no real API calls)."""

from __future__ import annotations

import asyncio
import logging
from types import SimpleNamespace
from typing import Any

import httpx
import openai
import pytest
from pydantic import BaseModel, ConfigDict, SecretStr

from core.config import Config
from intelligence.config import IntelligenceConfig
from intelligence.llm_client import (
    ChatGenerationResult,
    ModelPricing,
    OpenAIAuthenticationError,
    OpenAIBudgetExceededError,
    OpenAIConfigurationError,
    OpenAIClient,
    OpenAIProviderError,
    OpenAIRateLimitError,
    OpenAIRetryExhaustedError,
    OpenAIStructuredOutputError,
)
from intelligence.store import IntelligenceStore


class _FactExtractPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    metric: str
    value: str


def _make_config(
    tmp_path,
    *,
    api_key: str | None = "sk-test-secret-key-1234567890",
    model: str | None = "gpt-4o-mini",
    max_concurrency: int = 4,
    max_retries: int = 2,
    base_backoff: float = 0.5,
    max_backoff: float = 4.0,
    max_tokens: int = 2_000_000,
    max_cost_usd: float | None = None,
) -> IntelligenceConfig:
    core = Config(
        database_path=tmp_path / "db" / "ledis.sqlite3",
        processed_dir=tmp_path / "processed",
        openai_api_key=SecretStr(api_key) if api_key is not None else None,
        openai_model=model,
        openai_timeout_seconds=15.0,
        openai_max_concurrency=max_concurrency,
    )
    return IntelligenceConfig(
        core=core,
        llm_max_retries=max_retries,
        llm_base_backoff_seconds=base_backoff,
        llm_max_backoff_seconds=max_backoff,
        max_tokens_per_collection=max_tokens,
        max_cost_usd_per_collection=max_cost_usd,
    )


def _httpx_response(status_code: int, *, headers: dict[str, str] | None = None) -> httpx.Response:
    req = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    return httpx.Response(status_code=status_code, headers=headers or {}, request=req)


def _httpx_request() -> httpx.Request:
    return httpx.Request("POST", "https://api.openai.com/v1/chat/completions")


def _fake_completion(
    *,
    content: str | None = "Hello world",
    parsed: Any = None,
    refusal: str | None = None,
    finish_reason: str = "stop",
    model: str = "gpt-4o-mini-2024-07-18",
    prompt_tokens: int = 100,
    completion_tokens: int = 25,
    total_tokens: int | None = None,
    omit_usage: bool = False,
) -> SimpleNamespace:
    msg = SimpleNamespace(content=content, parsed=parsed, refusal=refusal)
    choice = SimpleNamespace(message=msg, finish_reason=finish_reason)
    usage = (
        None
        if omit_usage
        else SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens if total_tokens is not None else prompt_tokens + completion_tokens,
        )
    )
    return SimpleNamespace(choices=[choice], model=model, usage=usage)


class _FakeCompletions:
    def __init__(self, create_handler=None, parse_handler=None) -> None:
        self.create_calls: list[dict[str, Any]] = []
        self.parse_calls: list[dict[str, Any]] = []
        self._create_handler = create_handler
        self._parse_handler = parse_handler

    async def create(self, **kwargs: Any) -> Any:
        self.create_calls.append(kwargs)
        if self._create_handler is None:
            return _fake_completion()
        res = self._create_handler(kwargs)
        if asyncio.iscoroutine(res):
            return await res
        return res

    async def parse(self, **kwargs: Any) -> Any:
        self.parse_calls.append(kwargs)
        if self._parse_handler is None:
            return _fake_completion(content='{"metric":"Revenue","value":"100"}', parsed=_FactExtractPayload(metric="Revenue", value="100"))
        res = self._parse_handler(kwargs)
        if asyncio.iscoroutine(res):
            return await res
        return res


class _FakeAsyncOpenAI:
    def __init__(self, create_handler=None, parse_handler=None) -> None:
        self.completions = _FakeCompletions(create_handler, parse_handler)
        self.chat = SimpleNamespace(completions=self.completions)
        self.closed = False

    async def close(self) -> None:
        self.closed = True


def test_client_initialization_and_owned_async_openai_lifecycle(tmp_path):
    cfg = _make_config(tmp_path)
    client = OpenAIClient(cfg)
    assert client.config == cfg
    assert not client.closed
    assert client._client.max_retries == 0  # Avoid nested SDK retries.
    assert "sk-test-secret" not in repr(client)

    async def _close():
        async with client as entered:
            assert entered is client
            assert not entered.closed
        assert client.closed
        with pytest.raises(OpenAIConfigurationError, match="closed"):
            await client.generate(system_prompt="sys", user_prompt="hi")

    asyncio.run(_close())


def test_missing_api_key_and_missing_default_model_validation(tmp_path):
    cfg_no_key = _make_config(tmp_path, api_key=None)
    with pytest.raises(OpenAIConfigurationError, match="OPENAI_API_KEY"):
        OpenAIClient(cfg_no_key)

    cfg_blank_key = _make_config(tmp_path, api_key="   ")
    with pytest.raises(OpenAIConfigurationError, match="OPENAI_API_KEY"):
        OpenAIClient(cfg_blank_key)

    cfg_no_model = _make_config(tmp_path, model=None)
    fake_sdk = _FakeAsyncOpenAI()
    client = OpenAIClient(cfg_no_model, client=fake_sdk)

    async def _run():
        with pytest.raises(OpenAIConfigurationError, match="LEDIS_OPENAI_MODEL"):
            await client.generate(system_prompt="sys", user_prompt="hello")
        # Explicit model override succeeds even when default model is None.
        res = await client.generate(system_prompt="sys", user_prompt="hello", model="gpt-4.1-mini")
        assert res.model == "gpt-4o-mini-2024-07-18"
        assert fake_sdk.completions.create_calls[0]["model"] == "gpt-4.1-mini"

    asyncio.run(_run())


def test_explicit_model_override_and_text_generation_parameters(tmp_path):
    cfg = _make_config(tmp_path, model="gpt-4o-mini")
    fake_sdk = _FakeAsyncOpenAI(
        create_handler=lambda kw: _fake_completion(
            content="Total revenue was 100.",
            model=kw["model"],
            prompt_tokens=40,
            completion_tokens=12,
        )
    )
    client = OpenAIClient(cfg, client=fake_sdk)

    async def _run():
        res = await client.generate(
            system_prompt="Be concise.",
            user_prompt="Summarize.",
            model="gpt-4.1",
            temperature=0.2,
            max_output_tokens=250,
            metadata={"collection_id": "c1"},
        )
        assert isinstance(res, ChatGenerationResult)
        assert res.text == "Total revenue was 100."
        assert res.parsed is None
        assert res.model == "gpt-4.1"
        assert res.prompt_tokens == 40
        assert res.completion_tokens == 12
        assert res.total_tokens == 52
        assert res.estimated_cost_usd is None
        assert res.cost_known is False
        assert res.usage.estimated_cost_usd == 0.0

        call = fake_sdk.completions.create_calls[0]
        assert call["messages"] == [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "Summarize."},
        ]
        assert call["temperature"] == 0.2
        assert call["max_completion_tokens"] == 250
        assert call["metadata"] == {"collection_id": "c1"}
        assert call["timeout"] == 15.0

    asyncio.run(_run())


def test_structured_json_generation_and_malformed_handling(tmp_path):
    cfg = _make_config(tmp_path)

    # 1) Pydantic schema via completions.parse
    fake_sdk = _FakeAsyncOpenAI()
    client = OpenAIClient(cfg, client=fake_sdk)

    async def _run_valid():
        res = await client.generate(
            system_prompt="Extract fact.",
            user_prompt="Revenue 100",
            response_schema=_FactExtractPayload,
        )
        assert isinstance(res.parsed, _FactExtractPayload)
        assert res.parsed == _FactExtractPayload(metric="Revenue", value="100")
        assert fake_sdk.completions.parse_calls[0]["response_format"] is _FactExtractPayload

        # 2) json_object mode via completions.create
        fake_json = _FakeAsyncOpenAI(
            create_handler=lambda kw: _fake_completion(content='{"status": "ok"}')
        )
        client_json = OpenAIClient(cfg, client=fake_json)
        res_obj = await client_json.generate(
            system_prompt="Return JSON.",
            user_prompt="Status?",
            json_object=True,
        )
        assert res_obj.parsed == {"status": "ok"}
        assert fake_json.completions.create_calls[0]["response_format"] == {"type": "json_object"}

    asyncio.run(_run_valid())

    # 3) Malformed JSON, refusal, truncation, and schema mismatch raise OpenAIStructuredOutputError
    bad_payloads = [
        _FakeAsyncOpenAI(create_handler=lambda kw: _fake_completion(content="{not valid json")),
        _FakeAsyncOpenAI(create_handler=lambda kw: _fake_completion(content='["array_not_object"]')),
    ]
    for sdk in bad_payloads:
        c = OpenAIClient(cfg, client=sdk)
        with pytest.raises(OpenAIStructuredOutputError):
            asyncio.run(c.generate(system_prompt="sys", user_prompt="u", json_object=True))

    schema_bad_sdks = [
        _FakeAsyncOpenAI(parse_handler=lambda kw: _fake_completion(content=None, parsed=None, refusal="Cannot comply")),
        _FakeAsyncOpenAI(parse_handler=lambda kw: _fake_completion(content='{"metric": "Rev"}', parsed=None)),
        _FakeAsyncOpenAI(parse_handler=lambda kw: _fake_completion(content='{"metric":"Rev","value":"1"}', parsed=None, finish_reason="length")),
    ]
    for sdk in schema_bad_sdks:
        c = OpenAIClient(cfg, client=sdk)
        with pytest.raises(OpenAIStructuredOutputError):
            asyncio.run(c.generate(system_prompt="sys", user_prompt="u", response_schema=_FactExtractPayload))
        assert len(sdk.completions.parse_calls) == 1  # Never retried.


def test_token_cost_accounting_and_store_persistence_and_failure_resilience(tmp_path, caplog):
    cfg = _make_config(tmp_path, max_tokens=1500, max_cost_usd=0.05)
    store = IntelligenceStore(cfg)
    pricing = {
        "gpt-4o-mini": ModelPricing(input_cost_per_1m_tokens=0.15, output_cost_per_1m_tokens=0.60),
    }
    fake_sdk = _FakeAsyncOpenAI(
        create_handler=lambda kw: _fake_completion(
            content="Answer",
            model="gpt-4o-mini",
            prompt_tokens=1000,
            completion_tokens=200,
        )
    )
    client = OpenAIClient(cfg, store=store, pricing=pricing, client=fake_sdk)

    res = asyncio.run(
        client.generate(
            system_prompt="sys",
            user_prompt="q",
            collection_id="col_1",
            operation="qa",
        )
    )
    expected_cost = (1000 * 0.15 + 200 * 0.60) / 1_000_000.0
    assert res.cost_known is True
    assert res.estimated_cost_usd == pytest.approx(expected_cost)

    totals = store.get_api_usage_totals("col_1")
    assert totals.request_count == 1
    assert totals.prompt_tokens == 1000
    assert totals.completion_tokens == 200
    assert totals.total_tokens == 1200
    assert totals.estimated_cost_usd == pytest.approx(expected_cost)

    # Usage persistence failure does not discard successful response or leak API key.
    def failing_record(*args, **kwargs):
        raise RuntimeError("sqlite locked with sk-test-secret-key-1234567890")

    store_failing = IntelligenceStore(cfg)
    store_failing.record_api_usage = failing_record  # type: ignore[method-assign]
    client_resilient = OpenAIClient(cfg, store=store_failing, pricing=pricing, client=fake_sdk)
    with caplog.at_level(logging.WARNING):
        res2 = asyncio.run(
            client_resilient.generate(
                system_prompt="sys",
                user_prompt="q",
                collection_id="col_1",
                operation="qa",
            )
        )
    assert res2.text == "Answer"
    assert "sk-test-secret" not in caplog.text
    assert "[REDACTED]" in caplog.text

    # Pre-flight budget exceeded blocks further requests once persisted total >= budget.
    asyncio.run(client.generate(system_prompt="sys", user_prompt="q", collection_id="col_1", operation="qa"))
    with pytest.raises(OpenAIBudgetExceededError, match="token budget"):
        asyncio.run(client.generate(system_prompt="sys", user_prompt="q", collection_id="col_1", operation="qa"))


def test_retries_on_rate_limit_server_and_timeout_errors_with_backoff(tmp_path):
    cfg = _make_config(tmp_path, max_retries=2, base_backoff=1.0, max_backoff=5.0)
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    # 1) RateLimitError with Retry-After header -> succeeds on attempt 3
    attempts = 0

    def rate_then_ok(kw):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise openai.RateLimitError("rate limited", response=_httpx_response(429, headers={"retry-after": "2.5"}), body=None)
        if attempts == 2:
            raise openai.InternalServerError("server error", response=_httpx_response(503), body=None)
        return _fake_completion(content="Recovered")

    sdk = _FakeAsyncOpenAI(create_handler=rate_then_ok)
    client = OpenAIClient(cfg, client=sdk, sleep_fn=fake_sleep, jitter_fn=lambda a, b: 0.5)
    res = asyncio.run(client.generate(system_prompt="sys", user_prompt="u"))
    assert res.text == "Recovered"
    assert attempts == 3
    assert sleeps == [2.5, 1.0]  # 1st honors Retry-After=2.5, 2nd is min(5, 1*2^1)*0.5 = 1.0

    # 2) Timeout retry -> succeeds on attempt 2
    sleeps.clear()
    timeout_attempts = 0

    def timeout_then_ok(kw):
        nonlocal timeout_attempts
        timeout_attempts += 1
        if timeout_attempts == 1:
            raise openai.APITimeoutError(request=_httpx_request())
        return _fake_completion(content="After timeout")

    sdk_timeout = _FakeAsyncOpenAI(create_handler=timeout_then_ok)
    client_timeout = OpenAIClient(cfg, client=sdk_timeout, sleep_fn=fake_sleep, jitter_fn=lambda a, b: 1.0)
    assert asyncio.run(client_timeout.generate(system_prompt="sys", user_prompt="u")).text == "After timeout"
    assert sleeps == [1.0]


def test_no_retry_on_auth_or_invalid_request_and_exhaustion_errors(tmp_path):
    cfg = _make_config(tmp_path, max_retries=3)
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    # Auth error -> 1 attempt, no sleep, secret redacted
    sdk_auth = _FakeAsyncOpenAI(
        create_handler=lambda kw: (_ for _ in ()).throw(
            openai.AuthenticationError(
                "Invalid API key sk-test-secret-key-1234567890",
                response=_httpx_response(401),
                body=None,
            )
        )
    )
    client_auth = OpenAIClient(cfg, client=sdk_auth, sleep_fn=fake_sleep)
    with pytest.raises(OpenAIAuthenticationError) as auth_exc:
        asyncio.run(client_auth.generate(system_prompt="sys", user_prompt="u"))
    assert len(sdk_auth.completions.create_calls) == 1
    assert sleeps == []
    assert "sk-test-secret" not in str(auth_exc.value)
    assert "[REDACTED]" in str(auth_exc.value)

    # Invalid request (400) -> 1 attempt, no sleep
    sdk_bad = _FakeAsyncOpenAI(
        create_handler=lambda kw: (_ for _ in ()).throw(
            openai.BadRequestError("Bad parameter", response=_httpx_response(400), body=None)
        )
    )
    client_bad = OpenAIClient(cfg, client=sdk_bad, sleep_fn=fake_sleep)
    with pytest.raises(OpenAIProviderError):
        asyncio.run(client_bad.generate(system_prompt="sys", user_prompt="u"))
    assert len(sdk_bad.completions.create_calls) == 1
    assert sleeps == []

    # Rate limit exhaustion -> 1 + 3 attempts, 3 sleeps
    sdk_rl = _FakeAsyncOpenAI(
        create_handler=lambda kw: (_ for _ in ()).throw(
            openai.RateLimitError("Too many requests", response=_httpx_response(429), body=None)
        )
    )
    client_rl = OpenAIClient(cfg, client=sdk_rl, sleep_fn=fake_sleep, jitter_fn=lambda a, b: 1.0)
    with pytest.raises(OpenAIRateLimitError) as rl_exc:
        asyncio.run(client_rl.generate(system_prompt="sys", user_prompt="u"))
    assert rl_exc.value.attempts == 4
    assert len(sdk_rl.completions.create_calls) == 4
    assert len(sleeps) == 3

    # Transient server/timeout exhaustion -> OpenAIRetryExhaustedError
    sleeps.clear()
    sdk_500 = _FakeAsyncOpenAI(
        create_handler=lambda kw: (_ for _ in ()).throw(
            openai.APIConnectionError(request=_httpx_request())
        )
    )
    client_500 = OpenAIClient(cfg, client=sdk_500, sleep_fn=fake_sleep, jitter_fn=lambda a, b: 1.0)
    with pytest.raises(OpenAIRetryExhaustedError) as retry_exc:
        asyncio.run(client_500.generate(system_prompt="sys", user_prompt="u"))
    assert retry_exc.value.attempts == 4
    assert len(sdk_500.completions.create_calls) == 4
    assert len(sleeps) == 3


def test_async_cancellation_propagates_immediately(tmp_path):
    cfg = _make_config(tmp_path, max_retries=3)
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    async def cancel_call(kw):
        raise asyncio.CancelledError()

    sdk = _FakeAsyncOpenAI(create_handler=cancel_call)
    client = OpenAIClient(cfg, client=sdk, sleep_fn=fake_sleep)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(client.generate(system_prompt="sys", user_prompt="u"))
    assert len(sdk.completions.create_calls) == 1
    assert sleeps == []


def test_max_concurrency_enforced_with_reused_semaphore(tmp_path):
    cfg = _make_config(tmp_path, max_concurrency=2)
    active = 0
    peak = 0

    async def slow_handler(kw):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.02)
        active -= 1
        return _fake_completion(content="ok")

    sdk = _FakeAsyncOpenAI(create_handler=slow_handler)
    client = OpenAIClient(cfg, client=sdk)

    async def _run_batch():
        results = await asyncio.gather(
            *(client.generate(system_prompt="sys", user_prompt=f"u{i}") for i in range(6))
        )
        assert len(results) == 6
        await client.aclose()

    asyncio.run(_run_batch())
    assert peak == 2
    assert active == 0


def test_context_manager_closes_injected_owned_vs_external_client(tmp_path):
    cfg = _make_config(tmp_path)
    external = _FakeAsyncOpenAI()

    async def _run():
        async with OpenAIClient(cfg, client=external) as c:
            await c.generate(system_prompt="sys", user_prompt="u")
        assert c.closed is True
        # Externally provided client is not closed by wrapper.
        assert external.closed is False

    asyncio.run(_run())
