"""Settings, read from the environment and ``.env`` (prefix ``INBOX_TRIAGE_``).

Every value is validated at startup, so a typo fails fast with a clear message
instead of surfacing mid-request. Secrets (API keys, the IMAP password) are
``SecretStr``: they never appear in ``repr``, logs or error messages.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

FORBIDDEN_MODEL_WORDS = ("fable", "mythos")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="INBOX_TRIAGE_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # -- LLM ------------------------------------------------------------------
    # "claude-code" (headless `claude -p`, no key), "anthropic" (optional SDK,
    # needs INBOX_TRIAGE_ANTHROPIC_API_KEY) or "heuristic" (deterministic
    # zero-LLM baseline).
    provider: Literal["claude-code", "anthropic", "heuristic"] = "claude-code"
    model: str = "claude-opus-5-5"
    judge_model: str = "claude-opus-5-5"  # the eval's LLM-as-judge
    claude_bin: str = ""  # empty: `claude` on PATH, else ~/.local/bin/claude
    anthropic_api_key: SecretStr = SecretStr("")
    # Reasoning effort per call (low|medium|high|xhigh|max), with per-task
    # overrides, e.g. "classify=low,critique=low".
    effort: Literal["low", "medium", "high", "xhigh", "max"] = "medium"
    effort_overrides: str = ""
    # Resilience on every LLM call: a per-call timeout, bounded concurrency, a
    # token-bucket rate limit, and backpressure (callers beyond max_waiting are
    # rejected immediately instead of queueing without bound).
    llm_timeout_s: float = Field(180.0, gt=0, le=1800)
    llm_max_concurrency: int = Field(4, ge=1, le=64)
    llm_rate_per_minute: float = Field(120.0, gt=0)
    llm_max_waiting: int = Field(256, ge=1)
    # Response cache directory; empty = off (the eval turns it on).
    llm_cache_dir: str = ""

    # -- Knowledge base and retrieval ------------------------------------------
    kb_dir: str = "data/kb"
    # Dense half of hybrid search: "lsa" (numpy, no download) or "fastembed".
    embedder: Literal["lsa", "fastembed"] = "lsa"
    retrieval_k: int = Field(5, ge=1, le=50)
    # The organisation replies are written for. A knowledge base may carry its
    # own profile (kb.json); these override it when set.
    company_name: str = ""
    support_signoff: str = ""

    # -- Agent graph -------------------------------------------------------------
    max_revisions: int = Field(1, ge=0, le=5)  # critic -> drafter rounds
    min_confidence: float = Field(0.4, ge=0.0, le=1.0)  # below: send to a human
    use_critic: bool = True  # ablation switch
    use_retrieval: bool = True  # ablation switch

    # -- Storage and the durable work queue ---------------------------------------
    db_path: str = "inbox_triage.db"
    worker_concurrency: int = Field(3, ge=1, le=64)
    job_max_attempts: int = Field(4, ge=1, le=20)
    job_backoff_base_s: float = Field(2.0, gt=0)
    job_backoff_max_s: float = Field(300.0, gt=0)
    job_lease_s: float = Field(900.0, gt=0)  # a crashed worker's job is retried
    queue_max_pending: int = Field(10_000, ge=1)  # intake backpressure

    # -- IMAP / Gmail (read at runtime only; never commit real values) ------------
    imap_host: str = ""
    imap_port: int = Field(993, ge=1, le=65535)
    imap_user: str = ""
    imap_password: SecretStr = SecretStr("")
    imap_folder: str = "INBOX"

    # -- HTTP service ----------------------------------------------------------------
    host: str = "127.0.0.1"
    port: int = Field(8000, ge=1, le=65535)
    # Comma-separated API keys. With none set, auth is off and the server
    # refuses to bind to a non-loopback address.
    api_keys: SecretStr = SecretStr("")
    cors_origins: str = ""  # comma-separated origins; empty = same-origin only

    # -- Logs and traces ---------------------------------------------------------------
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    log_format: Literal["json", "text"] = "json"
    # Tracing: "none", "console", "jsonl" (to otel_path) or "otlp".
    otel_exporter: Literal["none", "console", "jsonl", "otlp"] = "jsonl"
    otel_path: str = "traces/spans.jsonl"
    otlp_endpoint: str = ""

    @field_validator("model", "judge_model")
    @classmethod
    def _allowed_model(cls, value: str) -> str:
        if any(word in value.lower() for word in FORBIDDEN_MODEL_WORDS):
            raise ValueError(f"model {value!r} is not allowed in this project")
        return value

    @field_validator("log_level", mode="before")
    @classmethod
    def _upper(cls, value: object) -> object:
        return value.upper() if isinstance(value, str) else value

    @model_validator(mode="after")
    def _consistent(self) -> Settings:
        if (
            self.provider == "anthropic"
            and not self.anthropic_api_key.get_secret_value()
        ):
            raise ValueError(
                "INBOX_TRIAGE_PROVIDER=anthropic needs INBOX_TRIAGE_ANTHROPIC_API_KEY"
            )
        if self.otel_exporter == "otlp" and not self.otlp_endpoint:
            raise ValueError(
                "INBOX_TRIAGE_OTEL_EXPORTER=otlp needs INBOX_TRIAGE_OTLP_ENDPOINT"
            )
        if self.job_backoff_max_s < self.job_backoff_base_s:
            raise ValueError("job_backoff_max_s must be >= job_backoff_base_s")
        return self

    @property
    def effort_by_task(self) -> dict[str, str]:
        out: dict[str, str] = {}
        for part in self.effort_overrides.split(","):
            if "=" in part:
                task, level = (x.strip() for x in part.split("=", 1))
                if level not in ("low", "medium", "high", "xhigh", "max"):
                    raise ValueError(f"bad effort {level!r} for task {task!r}")
                out[task] = level
        return out

    @property
    def api_key_list(self) -> list[str]:
        raw = self.api_keys.get_secret_value()
        return [k.strip() for k in raw.split(",") if k.strip()]

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


def with_kb_profile(settings: Settings) -> Settings:
    """Fill company_name / support_signoff from ``<kb_dir>/kb.json`` when unset.

    The organisation a knowledge base belongs to travels with the knowledge
    base, so the code and prompts stay organisation-neutral."""
    if settings.company_name and settings.support_signoff:
        return settings
    path = Path(settings.kb_dir) / "kb.json"
    try:
        profile = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return settings
    updates = {
        key: str(profile[key])
        for key in ("company_name", "support_signoff")
        if not getattr(settings, key) and profile.get(key)
    }
    return settings.model_copy(update=updates) if updates else settings


@lru_cache
def get_settings() -> Settings:
    return with_kb_profile(Settings())
