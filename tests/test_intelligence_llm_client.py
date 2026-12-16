"""Deterministic mocked tests for Developer B OpenAIClient (no real API calls)."""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta, timezone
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
    OpenAIAccountingError,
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

    async def _run_budget_calls():
        res = await client.generate(
            system_prompt="sys",
            user_prompt="q",
            collection_id="col_1",
            operation="qa",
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

        # Second call consumes another 1200 tokens (total 2400 >= 1500).
        await client.generate(system_prompt="sys", user_prompt="q", collection_id="col_1", operation="qa")
        with pytest.raises(OpenAIBudgetExceededError, match="token budget"):
            await client.generate(system_prompt="sys", user_prompt="q", collection_id="col_1", operation="qa")

    asyncio.run(_run_budget_calls())

    # Usage persistence failure transitions reservation to reconciliation_pending without losing result or leaking key.
    def failing_record(*args, **kwargs):
        raise RuntimeError("sqlite locked with sk-test-secret-key-1234567890")

    store_failing = IntelligenceStore(cfg)
    store_failing.reconcile_reservation = failing_record  # type: ignore[method-assign]
    client_resilient = OpenAIClient(cfg, store=store_failing, pricing=pricing, client=fake_sdk)
    with caplog.at_level(logging.WARNING):
        res2 = asyncio.run(
            client_resilient.generate(
                system_prompt="sys",
                user_prompt="q",
                collection_id="col_resilient",
                operation="qa",
            )
        )
    assert res2.text == "Answer"
    assert res2.accounting_status == "reconciliation_pending"
    assert "sk-test-secret" not in caplog.text
    assert "[REDACTED]" in caplog.text
    assert store.get_active_reservations("col_resilient") == ()
    assert len(store.get_pending_reservations("col_resilient")) == 1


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


def test_omitted_usage_vs_actual_zero_usage_and_strict_budget(tmp_path):
    cfg = _make_config(tmp_path, max_tokens=1000)
    store = IntelligenceStore(cfg)

    # 1) Genuine zero tokens reported by provider
    sdk_zero = _FakeAsyncOpenAI(
        create_handler=lambda kw: _fake_completion(content="Zero", prompt_tokens=0, completion_tokens=0, total_tokens=0)
    )
    client_zero = OpenAIClient(cfg, store=store, client=sdk_zero)
    res_zero = asyncio.run(
        client_zero.generate(system_prompt="sys", user_prompt="u", collection_id="col_zero", max_output_tokens=100)
    )
    assert res_zero.usage_known is True
    assert res_zero.prompt_tokens == 0
    assert res_zero.completion_tokens == 0
    assert res_zero.total_tokens == 0
    assert res_zero.usage is not None
    assert store.get_api_usage_totals("col_zero").unknown_usage_count == 0

    # 2) Omitted usage metadata -> usage_known=False, no fabricated zeros, blocks further budget calls
    sdk_omitted = _FakeAsyncOpenAI(
        create_handler=lambda kw: _fake_completion(content="Unmetered", omit_usage=True)
    )
    client_omitted = OpenAIClient(cfg, store=store, client=sdk_omitted)

    async def _run_omitted():
        res_omitted = await client_omitted.generate(
            system_prompt="sys", user_prompt="u", collection_id="col_unk", max_output_tokens=100
        )
        assert res_omitted.usage_known is False
        assert res_omitted.prompt_tokens is None
        assert res_omitted.completion_tokens is None
        assert res_omitted.total_tokens is None
        assert res_omitted.estimated_cost_usd is None
        assert res_omitted.cost_known is False
        assert res_omitted.usage is None

        totals_unk = store.get_api_usage_totals("col_unk")
        assert totals_unk.unknown_usage_count == 1
        assert totals_unk.total_tokens == 0
        entries_unk = list(store.iter_api_usage("col_unk"))
        assert len(entries_unk) == 1
        assert entries_unk[0].usage_known is False
        assert entries_unk[0].prompt_tokens is None

        # Subsequent request under strict token budget must be blocked
        with pytest.raises(OpenAIBudgetExceededError, match="unknown token usage"):
            await client_omitted.generate(
                system_prompt="sys", user_prompt="u", collection_id="col_unk", max_output_tokens=100
            )

    asyncio.run(_run_omitted())


def test_concurrent_budget_reservations_across_multiple_clients(tmp_path):
    cfg = _make_config(tmp_path, max_tokens=1000, max_concurrency=4)
    store = IntelligenceStore(cfg)

    gate = asyncio.Event()
    entered = asyncio.Event()

    async def waiting_handler(kw):
        entered.set()
        await gate.wait()
        return _fake_completion(content="ok", prompt_tokens=100, completion_tokens=200)

    sdk_a = _FakeAsyncOpenAI(create_handler=waiting_handler)
    sdk_b = _FakeAsyncOpenAI(create_handler=lambda kw: _fake_completion(content="b", prompt_tokens=50, completion_tokens=50))
    client_a = OpenAIClient(cfg, store=store, client=sdk_a)
    client_b = OpenAIClient(cfg, store=store, client=sdk_b)

    async def _run():
        task_a = asyncio.create_task(
            client_a.generate(system_prompt="sys", user_prompt="a", collection_id="col_shared", max_output_tokens=600)
        )
        await entered.wait()
        # provider_started reservation of 600 exists while task_a is in flight (no longer active).
        assert store.get_active_reservations("col_shared") == ()
        assert len(store.get_provider_started_reservations("col_shared")) == 1

        # Second client sharing the same store cannot reserve another 600 tokens.
        with pytest.raises(OpenAIBudgetExceededError, match="insufficient remaining token budget"):
            await client_b.generate(system_prompt="sys", user_prompt="b", collection_id="col_shared", max_output_tokens=600)

        # Unrelated collection B is completely unaffected.
        res_other_col = await client_b.generate(
            system_prompt="sys", user_prompt="other", collection_id="col_isolated", max_output_tokens=600
        )
        assert res_other_col.text == "b"

        gate.set()
        res_a = await task_a
        assert res_a.total_tokens == 300
        assert store.get_active_reservations("col_shared") == ()
        assert store.get_api_usage_totals("col_shared").total_tokens == 300

        # After reconciliation (300 used, 700 left), client_b's 600-token request now fits!
        res_b = await client_b.generate(
            system_prompt="sys", user_prompt="b2", collection_id="col_shared", max_output_tokens=600
        )
        assert res_b.text == "b"
        assert store.get_api_usage_totals("col_shared").total_tokens == 400

    asyncio.run(_run())


def test_reservation_released_on_auth_failure_retry_exhaustion_and_cancellation(tmp_path):
    cfg = _make_config(tmp_path, max_tokens=1000, max_retries=1, base_backoff=0.01, max_backoff=0.05)
    store = IntelligenceStore(cfg)

    async def no_sleep(_: float) -> None:
        return None

    # 1) Auth error releases reservation
    sdk_auth = _FakeAsyncOpenAI(
        create_handler=lambda kw: (_ for _ in ()).throw(
            openai.AuthenticationError("bad key", response=_httpx_response(401), body=None)
        )
    )
    c_auth = OpenAIClient(cfg, store=store, client=sdk_auth, sleep_fn=no_sleep)
    with pytest.raises(OpenAIAuthenticationError):
        asyncio.run(c_auth.generate(system_prompt="sys", user_prompt="u", collection_id="col_rel", max_output_tokens=800))
    assert store.get_active_reservations("col_rel") == ()

    # 2) Retry exhaustion releases reservation
    sdk_rl = _FakeAsyncOpenAI(
        create_handler=lambda kw: (_ for _ in ()).throw(
            openai.RateLimitError("limited", response=_httpx_response(429), body=None)
        )
    )
    c_rl = OpenAIClient(cfg, store=store, client=sdk_rl, sleep_fn=no_sleep)
    with pytest.raises(OpenAIRateLimitError):
        asyncio.run(c_rl.generate(system_prompt="sys", user_prompt="u", collection_id="col_rel", max_output_tokens=800))
    assert store.get_active_reservations("col_rel") == ()

    # 3) Async cancellation during in-flight provider call marks reservation reconciliation_pending
    started = asyncio.Event()
    never = asyncio.Event()

    async def hang_handler(kw):
        started.set()
        await never.wait()
        return _fake_completion()

    c_cancel = OpenAIClient(cfg, store=store, client=_FakeAsyncOpenAI(create_handler=hang_handler))

    async def _run_cancel_in_flight():
        task = asyncio.create_task(
            c_cancel.generate(system_prompt="sys", user_prompt="u", collection_id="col_rel", max_output_tokens=800)
        )
        await started.wait()
        assert store.get_active_reservations("col_rel") == ()
        assert len(store.get_provider_started_reservations("col_rel")) == 1
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert store.get_active_reservations("col_rel") == ()
        assert store.get_provider_started_reservations("col_rel") == ()
        pending = store.get_pending_reservations("col_rel")
        assert len(pending) == 1
        assert pending[0].pending_payload is not None
        assert pending[0].pending_payload.usage_known is False
        assert pending[0].pending_payload.outcome_kind == "cancelled_in_flight"

    asyncio.run(_run_cancel_in_flight())

    # 4) Async cancellation BEFORE provider request starts (waiting on semaphore) releases reservation cleanly
    cfg_seq = _make_config(tmp_path, max_tokens=1000, max_concurrency=1)
    first_entered = asyncio.Event()
    release_first = asyncio.Event()

    async def blocking_first(kw):
        first_entered.set()
        await release_first.wait()
        return _fake_completion(prompt_tokens=10, completion_tokens=10)

    c_wait = OpenAIClient(cfg_seq, store=store, client=_FakeAsyncOpenAI(create_handler=blocking_first))

    async def _run_cancel_waiting():
        t_first = asyncio.create_task(
            c_wait.generate(system_prompt="sys", user_prompt="first", collection_id="col_sem_cancel", max_output_tokens=200)
        )
        await first_entered.wait()
        t_second = asyncio.create_task(
            c_wait.generate(system_prompt="sys", user_prompt="second", collection_id="col_sem_cancel", max_output_tokens=200)
        )
        await asyncio.sleep(0)
        assert len(store.get_provider_started_reservations("col_sem_cancel")) == 1
        assert len(store.get_active_reservations("col_sem_cancel")) == 1
        t_second.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t_second
        # Second reservation released safely because provider call never started
        assert store.get_active_reservations("col_sem_cancel") == ()
        assert len(store.get_provider_started_reservations("col_sem_cancel")) == 1
        assert store.get_pending_reservations("col_sem_cancel") == ()
        release_first.set()
        await t_first
        assert store.get_active_reservations("col_sem_cancel") == ()
        assert store.get_provider_started_reservations("col_sem_cancel") == ()

    asyncio.run(_run_cancel_waiting())


def test_cost_budget_with_known_and_unknown_pricing(tmp_path):
    cfg = _make_config(tmp_path, max_tokens=10_000_000, max_cost_usd=0.005)
    store = IntelligenceStore(cfg)
    pricing = {"gpt-4o-mini": ModelPricing(input_cost_per_1m_tokens=1.0, output_cost_per_1m_tokens=2.0)}

    # Unpriced model under strict cost budget is rejected safely
    c_unpriced = OpenAIClient(cfg, store=store, pricing=None, client=_FakeAsyncOpenAI())
    with pytest.raises(OpenAIBudgetExceededError, match="unpriced model"):
        asyncio.run(
            c_unpriced.generate(system_prompt="sys", user_prompt="u", collection_id="col_cost", max_output_tokens=500)
        )

    # Priced model reserves output cost (2000 * 2.0 / 1e6 = $0.004 <= $0.005) and rejects 2nd concurrent 2000-token call
    gate = asyncio.Event()
    entered = asyncio.Event()

    async def priced_handler(kw):
        entered.set()
        await gate.wait()
        return _fake_completion(model="gpt-4o-mini", prompt_tokens=1000, completion_tokens=500)  # cost = $0.002

    c_priced = OpenAIClient(cfg, store=store, pricing=pricing, client=_FakeAsyncOpenAI(create_handler=priced_handler))

    async def _run_cost():
        t1 = asyncio.create_task(
            c_priced.generate(system_prompt="sys", user_prompt="u1", collection_id="col_cost", max_output_tokens=2000)
        )
        await entered.wait()
        with pytest.raises(OpenAIBudgetExceededError, match="cost budget"):
            await c_priced.generate(
                system_prompt="sys", user_prompt="u2", collection_id="col_cost", max_output_tokens=2000
            )
        gate.set()
        res1 = await t1
        assert res1.estimated_cost_usd == pytest.approx(0.002)

    asyncio.run(_run_cost())


def test_event_loop_ownership_and_idempotent_close(tmp_path):
    cfg = _make_config(tmp_path)
    owned_client = OpenAIClient(cfg)
    close_calls = 0

    async def counted_close():
        nonlocal close_calls
        close_calls += 1

    owned_client._client.close = counted_close  # type: ignore[method-assign]

    # Bind to loop 1 and test idempotent aclose()
    async def _loop1():
        async with owned_client:
            pass
        await owned_client.aclose()  # Second close is a safe no-op

    asyncio.run(_loop1())
    assert close_calls == 1
    assert owned_client.closed

    # Cross-event-loop reuse is rejected cleanly
    reusable = OpenAIClient(cfg, client=_FakeAsyncOpenAI())
    asyncio.run(reusable.generate(system_prompt="sys", user_prompt="loop1"))

    with pytest.raises(OpenAIConfigurationError, match="different event loop"):
        asyncio.run(reusable.generate(system_prompt="sys", user_prompt="loop2"))
    with pytest.raises(OpenAIConfigurationError, match="event loop that owns it"):
        asyncio.run(reusable.aclose())


def test_reconciliation_failure_pending_persistence_and_recovery_flow(tmp_path):
    cfg = _make_config(tmp_path, max_tokens=500, max_cost_usd=0.0010)
    store = IntelligenceStore(cfg)
    pricing = {"gpt-4o-mini": ModelPricing(input_cost_per_1m_tokens=1.0, output_cost_per_1m_tokens=2.0)}

    original_reconcile = store.reconcile_reservation

    def broken_reconcile(*args, **kwargs):
        raise RuntimeError("transient sqlite write error")

    store.reconcile_reservation = broken_reconcile  # type: ignore[method-assign]
    sdk = _FakeAsyncOpenAI(
        create_handler=lambda kw: _fake_completion(model="gpt-4o-mini", prompt_tokens=200, completion_tokens=200)
    )  # 400 tokens, cost = 200*1/1e6 + 200*2/1e6 = $0.0006
    client = OpenAIClient(cfg, store=store, pricing=pricing, client=sdk)

    async def _run():
        res = await client.generate(
            system_prompt="sys",
            user_prompt="u1",
            collection_id="col_recov",
            operation="qa",
            max_output_tokens=300,
        )
        assert res.accounting_status == "reconciliation_pending"
        assert res.total_tokens == 400
        assert res.estimated_cost_usd == pytest.approx(0.0006)

        # Pending reservation remains visible and blocks another 200-token call (only 100 left)
        pending = store.get_pending_reservations("col_recov")
        assert len(pending) == 1
        assert pending[0].pending_payload is not None
        assert pending[0].pending_payload.total_tokens == 400

        with pytest.raises(OpenAIBudgetExceededError, match="token budget"):
            await client.generate(
                system_prompt="sys",
                user_prompt="u2",
                collection_id="col_recov",
                operation="qa",
                max_output_tokens=200,
            )

    asyncio.run(_run())

    # Restore reconcile and recover pending reservation idempotently
    store.reconcile_reservation = original_reconcile  # type: ignore[method-assign]
    assert store.retry_pending_reconciliation("col_recov") == 1
    assert store.retry_pending_reconciliation("col_recov") == 0
    assert store.get_pending_reservations("col_recov") == ()
    totals = store.get_api_usage_totals("col_recov")
    assert totals.request_count == 1
    assert totals.total_tokens == 400
    assert totals.estimated_cost_usd == pytest.approx(0.0006)


def test_double_accounting_failure_raises_without_releasing_reservation(tmp_path, caplog):
    cfg = _make_config(tmp_path, max_tokens=500)
    store = IntelligenceStore(cfg)

    store.reconcile_reservation = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("reconcile fail sk-test-secret-key-1234567890"))  # type: ignore[method-assign]
    store.mark_reservation_pending = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("pending fail sk-test-secret-key-1234567890"))  # type: ignore[method-assign]

    sdk = _FakeAsyncOpenAI(create_handler=lambda kw: _fake_completion(content="Model answer", prompt_tokens=150, completion_tokens=50))
    client = OpenAIClient(cfg, store=store, client=sdk)

    with caplog.at_level(logging.ERROR):
        with pytest.raises(OpenAIAccountingError) as exc_info:
            asyncio.run(
                client.generate(
                    system_prompt="sys",
                    user_prompt="u",
                    collection_id="col_double_fail",
                    operation="qa",
                    max_output_tokens=300,
                )
            )

    assert exc_info.value.result is not None
    assert exc_info.value.result.text == "Model answer"
    assert exc_info.value.result.total_tokens == 200
    assert exc_info.value.result.accounting_status == "provider_started"
    assert exc_info.value.reservation.status == "provider_started"
    assert "sk-test-secret" not in str(exc_info.value)
    assert "sk-test-secret" not in caplog.text
    assert "[REDACTED]" in caplog.text

    # Reservation must NOT be released or left expirable as active; stays durable in provider_started
    assert store.get_active_reservations("col_double_fail") == ()
    started = store.get_provider_started_reservations("col_double_fail")
    assert len(started) == 1
    assert started[0].reservation_id == exc_info.value.reservation.reservation_id
    assert store.expire_stale_reservations("col_double_fail", now=datetime.now(timezone.utc) + timedelta(days=30)) == 0
    assert len(store.get_provider_started_reservations("col_double_fail")) == 1


def test_b142_provider_started_persistence_failure_prevents_sdk_call(tmp_path):
    cfg = _make_config(tmp_path, max_tokens=500, max_retries=2)
    store = IntelligenceStore(cfg)

    called = 0

    def create_handler(kw):
        nonlocal called
        called += 1
        return _fake_completion()

    store.mark_reservation_provider_started = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("sqlite locked"))  # type: ignore[method-assign]
    client = OpenAIClient(cfg, store=store, client=_FakeAsyncOpenAI(create_handler=create_handler))

    with pytest.raises(OpenAIAccountingError, match="provider call was not invoked") as exc_info:
        asyncio.run(
            client.generate(
                system_prompt="sys",
                user_prompt="u",
                collection_id="col_fail_closed",
                max_output_tokens=200,
            )
        )

    assert called == 0
    assert exc_info.value.result is None
    assert store.get_active_reservations("col_fail_closed") == ()
    assert store.get_provider_started_reservations("col_fail_closed") == ()


def test_b142_in_flight_cancel_when_pending_persistence_fails_preserves_provider_started(tmp_path):
    cfg = _make_config(tmp_path, max_tokens=500)
    store = IntelligenceStore(cfg)
    store.mark_reservation_pending = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("disk io error"))  # type: ignore[method-assign]

    started = asyncio.Event()
    never = asyncio.Event()

    async def hang_handler(kw):
        started.set()
        await never.wait()
        return _fake_completion()

    client = OpenAIClient(cfg, store=store, client=_FakeAsyncOpenAI(create_handler=hang_handler))

    async def _run():
        task = asyncio.create_task(
            client.generate(
                system_prompt="sys",
                user_prompt="u",
                collection_id="col_cancel_double_fail",
                max_output_tokens=300,
            )
        )
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(_run())
    assert store.get_active_reservations("col_cancel_double_fail") == ()
    assert len(store.get_provider_started_reservations("col_cancel_double_fail")) == 1
    assert (
        store.expire_stale_reservations(
            "col_cancel_double_fail",
            now=datetime.now(timezone.utc) + timedelta(days=30),
        )
        == 0
    )
    assert len(store.get_provider_started_reservations("col_cancel_double_fail")) == 1


def test_b142_parsing_failures_preserve_accounting_and_original_error(tmp_path):
    cfg = _make_config(tmp_path, max_tokens=1000)
    store = IntelligenceStore(cfg)

    # 1) Local malformed JSON parsing failure reconciles actual usage from completion
    sdk_bad_json = _FakeAsyncOpenAI(
        create_handler=lambda kw: _fake_completion(
            content="{not valid json",
            prompt_tokens=120,
            completion_tokens=30,
        )
    )
    client = OpenAIClient(cfg, store=store, client=sdk_bad_json)
    with pytest.raises(OpenAIStructuredOutputError, match="Malformed JSON"):
        asyncio.run(
            client.generate(
                system_prompt="sys",
                user_prompt="u",
                json_object=True,
                collection_id="col_parse_fail",
                max_output_tokens=200,
            )
        )
    assert store.get_active_reservations("col_parse_fail") == ()
    assert store.get_provider_started_reservations("col_parse_fail") == ()
    totals = store.get_api_usage_totals("col_parse_fail")
    assert totals.request_count == 1
    assert totals.total_tokens == 150

    # 2) SDK LengthFinishReasonError on parse() marks unknown usage if completion lacks usage (never released)
    completion_no_usage = SimpleNamespace(choices=[], model="gpt-4o-mini", usage=None)
    sdk_length_err = _FakeAsyncOpenAI(
        parse_handler=lambda kw: (_ for _ in ()).throw(
            openai.LengthFinishReasonError(completion=completion_no_usage)  # type: ignore[arg-type]
        )
    )
    client_len = OpenAIClient(cfg, store=store, client=sdk_length_err)
    with pytest.raises(OpenAIStructuredOutputError, match="LengthFinishReasonError"):
        asyncio.run(
            client_len.generate(
                system_prompt="sys",
                user_prompt="u",
                response_schema=_FactExtractPayload,
                collection_id="col_parse_len",
                max_output_tokens=200,
            )
        )
    assert store.get_active_reservations("col_parse_len") == ()
    assert store.get_api_usage_totals("col_parse_len").unknown_usage_count == 1

    # 3) Local parsing failure + reconcile failure falls back to reconciliation_pending
    store_fallback = IntelligenceStore(cfg)
    store_fallback.reconcile_reservation = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("sqlite busy"))  # type: ignore[method-assign]
    sdk_bad_schema = _FakeAsyncOpenAI(
        parse_handler=lambda kw: _fake_completion(
            content='{"wrong": 1}',
            prompt_tokens=90,
            completion_tokens=10,
        )
    )
    client_fb = OpenAIClient(cfg, store=store_fallback, client=sdk_bad_schema)
    with pytest.raises(OpenAIStructuredOutputError):
        asyncio.run(
            client_fb.generate(
                system_prompt="sys",
                user_prompt="u",
                response_schema=_FactExtractPayload,
                collection_id="col_parse_fb",
                max_output_tokens=200,
            )
        )
    assert store_fallback.get_active_reservations("col_parse_fb") == ()
    fb_pending = store_fallback.get_pending_reservations("col_parse_fb")
    assert len(fb_pending) == 1
    assert fb_pending[0].pending_payload is not None
    assert fb_pending[0].pending_payload.total_tokens == 100
    assert fb_pending[0].pending_payload.outcome_kind == "completed"


def test_b142_uncertain_timeout_and_retry_preserves_earlier_uncertain_attempt(tmp_path):
    cfg = _make_config(
        tmp_path,
        max_tokens=1000,
        max_cost_usd=0.01,
        max_retries=1,
        base_backoff=0.01,
        max_backoff=0.05,
    )
    store = IntelligenceStore(cfg)
    pricing = {"gpt-4o-mini": ModelPricing(input_cost_per_1m_tokens=1.0, output_cost_per_1m_tokens=2.0)}

    async def no_sleep(_: float) -> None:
        return None

    attempts = 0

    def flaky_handler(kw):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise openai.APITimeoutError(request=httpx.Request("POST", "https://api.openai.com/v1/chat/completions"))
        return _fake_completion(content="Recovered answer", model="gpt-4o-mini", prompt_tokens=100, completion_tokens=50)

    client = OpenAIClient(
        cfg,
        store=store,
        pricing=pricing,
        client=_FakeAsyncOpenAI(create_handler=flaky_handler),
        sleep_fn=no_sleep,
    )

    async def _run_retry():
        result = await client.generate(
            system_prompt="sys",
            user_prompt="u",
            collection_id="col_retry_uncertain",
            operation="qa",
            max_output_tokens=400,
        )
        assert attempts == 2
        assert result.text == "Recovered answer"
        assert result.total_tokens == 150
        assert result.accounting_status == "reconciled"

        # Attempt 1 uncertain timeout MUST remain durable as reconciliation_pending (NOT released/erased!)
        assert store.get_active_reservations("col_retry_uncertain") == ()
        assert store.get_provider_started_reservations("col_retry_uncertain") == ()
        pending = store.get_pending_reservations("col_retry_uncertain")
        assert len(pending) == 1
        assert pending[0].pending_payload is not None
        assert pending[0].pending_payload.usage_known is False
        assert pending[0].pending_payload.outcome_kind == "uncertain_transport"

        # Automatic recovery must NOT fabricate zero usage for uncertain attempt
        assert store.retry_pending_reconciliation("col_retry_uncertain") == 0
        assert len(store.get_pending_reservations("col_retry_uncertain")) == 1

        # Budget reflects BOTH Attempt 1 reserved (400) + Attempt 2 logged (150) = 550 used (only 450 left)
        with pytest.raises(OpenAIBudgetExceededError, match="insufficient remaining token budget"):
            await client.generate(
                system_prompt="sys",
                user_prompt="u2",
                collection_id="col_retry_uncertain",
                max_output_tokens=500,
            )

        # Remaining 400 fits cleanly inside remaining 450 without touching earlier uncertain reservation
        second = await client.generate(
            system_prompt="sys",
            user_prompt="u3",
            collection_id="col_retry_uncertain",
            max_output_tokens=400,
        )
        assert second.accounting_status == "reconciled"
        assert len(store.get_pending_reservations("col_retry_uncertain")) == 1

    asyncio.run(_run_retry())

    # Also test APIConnectionError exhaustion preserves uncertain reservation for every attempt
    def conn_fail_handler(kw):
        raise openai.APIConnectionError(request=httpx.Request("POST", "https://api.openai.com/v1/chat/completions"))

    client_conn = OpenAIClient(
        cfg,
        store=store,
        pricing=pricing,
        client=_FakeAsyncOpenAI(create_handler=conn_fail_handler),
        sleep_fn=no_sleep,
    )
    with pytest.raises(OpenAIRetryExhaustedError):
        asyncio.run(
            client_conn.generate(
                system_prompt="sys",
                user_prompt="u3",
                collection_id="col_conn_fail",
                max_output_tokens=300,
            )
        )
    # 2 attempts (1 + 1 retry) -> 2 distinct durable uncertain reservations preserved
    conn_pending = store.get_pending_reservations("col_conn_fail")
    assert len(conn_pending) == 2
    assert all(
        r.pending_payload is not None and r.pending_payload.outcome_kind == "uncertain_transport"
        for r in conn_pending
    )
