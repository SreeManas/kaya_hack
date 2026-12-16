"""Developer B intelligence and retrieval configuration composing core.config.Config."""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Self

from pydantic import ConfigDict, Field, model_validator

from core.config import Config
from core.models import Contract, NonBlank


class IntelligenceConfig(Contract):
    """Settings for AI extraction, retrieval, and analytics layered over core Config."""

    model_config = ConfigDict(extra="forbid", frozen=True, validate_default=True)

    core: Config = Field(default_factory=Config)
    embedding_model: NonBlank = "text-embedding-3-small"
    embedding_dimensions: int | None = Field(default=None, ge=1)
    embedding_batch_size: int = Field(default=64, ge=1)
    llm_max_retries: int = Field(default=4, ge=0)
    llm_base_backoff_seconds: float = Field(default=1.0, gt=0, allow_inf_nan=False)
    llm_max_backoff_seconds: float = Field(default=30.0, gt=0, allow_inf_nan=False)
    max_tokens_per_collection: int = Field(default=2_000_000, ge=0)
    max_cost_usd_per_collection: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    rrf_k: int = Field(default=60, ge=1)
    vector_rrf_weight: float = Field(default=1.0, ge=0.0, allow_inf_nan=False)
    bm25_rrf_weight: float = Field(default=1.0, ge=0.0, allow_inf_nan=False)
    default_top_k: int = Field(default=8, ge=1)

    @model_validator(mode="after")
    def validate_backoff_bounds(self) -> Self:
        if self.llm_max_backoff_seconds < self.llm_base_backoff_seconds:
            raise ValueError("llm_max_backoff_seconds must be >= llm_base_backoff_seconds")
        if self.vector_rrf_weight + self.bm25_rrf_weight <= 0.0:
            raise ValueError("vector_rrf_weight + bm25_rrf_weight must be > 0")
        return self

    @classmethod
    def from_core(
        cls,
        core: Config,
        env: Mapping[str, str] | None = None,
    ) -> Self:
        """Build an IntelligenceConfig from an existing core Config and LEDIS_* env vars."""
        source = os.environ if env is None else env
        values: dict[str, object] = {"core": core}
        for field in cls.model_fields:
            if field == "core":
                continue
            name = f"LEDIS_{field.upper()}"
            if value := source.get(name):
                values[field] = value
        return cls.model_validate(values)

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Self:
        """Load both core Config and intelligence settings from environment variables."""
        source = os.environ if env is None else env
        return cls.from_core(Config.from_env(source), env=source)
