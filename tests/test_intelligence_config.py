"""Focused unit tests for Developer B IntelligenceConfig (no API key or network)."""

import math

import pytest
from pydantic import SecretStr, ValidationError

from core.config import Config
from intelligence.config import IntelligenceConfig


def test_intelligence_config_defaults():
    cfg = IntelligenceConfig()
    assert isinstance(cfg.core, Config)
    assert cfg.embedding_model == "text-embedding-3-small"
    assert cfg.embedding_batch_size == 64
    assert cfg.llm_max_retries == 4
    assert cfg.llm_base_backoff_seconds == 1.0
    assert cfg.llm_max_backoff_seconds == 30.0
    assert cfg.max_tokens_per_collection == 2_000_000
    assert cfg.max_cost_usd_per_collection is None
    assert cfg.rrf_k == 60
    assert cfg.default_top_k == 8


def test_intelligence_config_from_core_and_env_overrides():
    core = Config.from_env(
        {
            "LEDIS_OPENAI_MODEL": "gpt-4o-mini",
            "LEDIS_OPENAI_MAX_CONCURRENCY": "6",
            "LEDIS_OPENAI_TIMEOUT_SECONDS": "45",
        }
    )
    cfg = IntelligenceConfig.from_core(
        core,
        env={
            "LEDIS_EMBEDDING_MODEL": "text-embedding-3-large",
            "LEDIS_EMBEDDING_BATCH_SIZE": "128",
            "LEDIS_LLM_MAX_RETRIES": "2",
            "LEDIS_LLM_BASE_BACKOFF_SECONDS": "0.5",
            "LEDIS_LLM_MAX_BACKOFF_SECONDS": "12.5",
            "LEDIS_MAX_TOKENS_PER_COLLECTION": "500000",
            "LEDIS_MAX_COST_USD_PER_COLLECTION": "15.75",
            "LEDIS_RRF_K": "40",
            "LEDIS_DEFAULT_TOP_K": "12",
        },
    )
    assert cfg.core is core
    assert cfg.core.openai_model == "gpt-4o-mini"
    assert cfg.core.openai_max_concurrency == 6
    assert cfg.embedding_model == "text-embedding-3-large"
    assert cfg.embedding_batch_size == 128
    assert cfg.llm_max_retries == 2
    assert cfg.llm_base_backoff_seconds == 0.5
    assert cfg.llm_max_backoff_seconds == 12.5
    assert cfg.max_tokens_per_collection == 500_000
    assert cfg.max_cost_usd_per_collection == 15.75
    assert cfg.rrf_k == 40
    assert cfg.default_top_k == 12


def test_intelligence_config_from_env_empty_values_use_defaults():
    cfg = IntelligenceConfig.from_env(
        {
            "LEDIS_EMBEDDING_MODEL": "",
            "LEDIS_EMBEDDING_BATCH_SIZE": "",
            "LEDIS_MAX_COST_USD_PER_COLLECTION": "",
        }
    )
    assert cfg.embedding_model == "text-embedding-3-small"
    assert cfg.embedding_batch_size == 64
    assert cfg.max_cost_usd_per_collection is None


@pytest.mark.parametrize(
    "overrides",
    [
        {"embedding_model": ""},
        {"embedding_model": "   "},
        {"embedding_batch_size": 0},
        {"embedding_batch_size": -4},
        {"llm_max_retries": -1},
        {"llm_base_backoff_seconds": 0},
        {"llm_base_backoff_seconds": -0.5},
        {"llm_max_backoff_seconds": 0},
        {"llm_base_backoff_seconds": 10.0, "llm_max_backoff_seconds": 5.0},
        {"llm_base_backoff_seconds": math.nan},
        {"llm_max_backoff_seconds": math.inf},
        {"max_tokens_per_collection": -1},
        {"max_cost_usd_per_collection": -0.01},
        {"max_cost_usd_per_collection": math.nan},
        {"rrf_k": 0},
        {"rrf_k": -5},
        {"default_top_k": 0},
        {"default_top_k": -1},
    ],
)
def test_intelligence_config_rejects_invalid_values(overrides):
    with pytest.raises(ValidationError):
        IntelligenceConfig(**overrides)


@pytest.mark.parametrize(
    "env",
    [
        {"LEDIS_OPENAI_MAX_CONCURRENCY": "0"},
        {"LEDIS_OPENAI_MAX_CONCURRENCY": "-2"},
        {"LEDIS_MAX_WORKERS": "0"},
        {"LEDIS_LLM_MAX_RETRIES": "-1"},
        {"LEDIS_EMBEDDING_BATCH_SIZE": "0"},
        {"LEDIS_MAX_TOKENS_PER_COLLECTION": "-10"},
        {"LEDIS_MAX_COST_USD_PER_COLLECTION": "-1.0"},
        {"LEDIS_EMBEDDING_MODEL": "   "},
    ],
)
def test_intelligence_config_from_env_rejects_invalid_values(env):
    with pytest.raises(ValidationError):
        IntelligenceConfig.from_env(env)


def test_intelligence_config_forbids_extra_and_is_frozen():
    with pytest.raises(ValidationError):
        IntelligenceConfig(openai_api_key="should-not-be-duplicated")  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        IntelligenceConfig(unknown_setting="abc")  # type: ignore[call-arg]

    cfg = IntelligenceConfig()
    with pytest.raises(ValidationError):
        cfg.rrf_k = 10  # type: ignore[misc]


def test_intelligence_config_secret_not_exposed_in_repr_or_serialization():
    secret_val = "sk-test-secret-do-not-leak-98765"
    cfg = IntelligenceConfig.from_env({"OPENAI_API_KEY": secret_val})
    assert isinstance(cfg.core.openai_api_key, SecretStr)
    assert cfg.core.openai_api_key.get_secret_value() == secret_val

    serialized = cfg.model_dump_json()
    dumped = str(cfg.model_dump())
    represented = repr(cfg)
    assert secret_val not in serialized
    assert secret_val not in dumped
    assert secret_val not in represented
    assert "openai_api_key" not in serialized
