"""LLM providers behind one interface (see ``base.LLMProvider``)."""

from __future__ import annotations

from inbox_triage.config import Settings
from inbox_triage.llm.base import (
    CallMeter,
    LLMError,
    LLMProvider,
    LLMResponse,
    Overloaded,
    RateLimiter,
    Usage,
    current_meter,
    metered,
    structured,
)

__all__ = [
    "CallMeter",
    "LLMError",
    "LLMProvider",
    "LLMResponse",
    "Overloaded",
    "RateLimiter",
    "Usage",
    "current_meter",
    "get_provider",
    "metered",
    "structured",
]


def get_provider(
    settings: Settings, *, name: str | None = None, model: str | None = None
) -> LLMProvider:
    """Build the provider named in settings (or ``name``)."""
    name = (name or settings.provider).strip().lower()
    model = model or settings.model
    if name == "claude-code":
        from inbox_triage.llm.claude_code import ClaudeCodeProvider

        return ClaudeCodeProvider(
            model=model,
            binary=settings.claude_bin,
            timeout_s=settings.llm_timeout_s,
            max_concurrency=settings.llm_max_concurrency,
            rate_per_minute=settings.llm_rate_per_minute,
            max_waiting=settings.llm_max_waiting,
            effort=settings.effort,
            effort_by_task=settings.effort_by_task,
        )
    if name == "anthropic":
        from inbox_triage.llm.anthropic_api import AnthropicAPIProvider

        return AnthropicAPIProvider(
            api_key=settings.anthropic_api_key.get_secret_value(),
            model=model,
            max_concurrency=settings.llm_max_concurrency,
        )
    if name == "heuristic":
        from inbox_triage.llm.heuristic import HeuristicProvider

        return HeuristicProvider()
    raise ValueError(f"unknown provider {name!r} (claude-code, anthropic, heuristic)")
