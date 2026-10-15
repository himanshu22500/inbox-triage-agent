"""Settings, read from the environment and ``.env`` (prefix ``INBOX_TRIAGE_``).

Secrets (IMAP password, an optional API key) are read at runtime only and never
logged. See ``.env.example`` for every setting.
"""

from __future__ import annotations

from functools import lru_cache

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="INBOX_TRIAGE_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM provider: "claude-code" (headless `claude -p`, no key), "anthropic"
    # (optional, needs INBOX_TRIAGE_ANTHROPIC_API_KEY) or "heuristic" (a
    # deterministic zero-LLM baseline).
    provider: str = "claude-code"
    model: str = "claude-opus-5-5"
    # The eval's LLM-as-judge model (kept separate so it can differ).
    judge_model: str = "claude-opus-5-5"
    claude_bin: str = ""  # empty: `claude` on PATH, else ~/.local/bin/claude
    llm_timeout_s: float = 180.0
    anthropic_api_key: SecretStr = SecretStr("")

    # Storage and knowledge base.
    db_path: str = "inbox_triage.db"
    kb_dir: str = "data/kb"
    # Dense encoder for hybrid search: "lsa" (numpy, no download) or
    # "fastembed" (BAAI/bge-small-en-v1.5; `uv sync --extra embeddings`).
    embedder: str = "lsa"
    retrieval_k: int = 5

    # Agent graph.
    max_revisions: int = 1  # critic -> drafter rounds before escalating
    min_confidence: float = 0.4  # below this, the classifier result goes to a human

    # IMAP / Gmail (read at runtime only; never commit real values).
    imap_host: str = ""
    imap_port: int = 993
    imap_user: str = ""
    imap_password: SecretStr = SecretStr("")
    imap_folder: str = "INBOX"

    # Observability: "none", "console", "jsonl" (to otel_path) or "otlp".
    otel_exporter: str = "jsonl"
    otel_path: str = "traces/spans.jsonl"
    otlp_endpoint: str = ""

    # Web service.
    host: str = "127.0.0.1"
    port: int = 8000


@lru_cache
def get_settings() -> Settings:
    return Settings()
