"""Optional provider: the Claude API through the official ``anthropic`` SDK.

Not needed to run anything (the default provider is the Claude Code CLI). Install
with ``uv sync --extra anthropic`` and set ``INBOX_TRIAGE_ANTHROPIC_API_KEY``.
Structured replies use ``output_config.format`` (JSON schema); the schema is made
strict (every property required, no extra properties) as that mode expects.
"""

from __future__ import annotations

import json
from typing import Any

from inbox_triage.llm.base import LLMError, LLMProvider, LLMResponse, Usage
from inbox_triage.llm.claude_code import check_model, inline_refs


def strict_schema(schema: dict) -> dict:
    """Inline ``$defs``, then require every property and forbid extras."""

    def tighten(node: Any) -> Any:
        if isinstance(node, dict):
            node = {
                k: tighten(v) for k, v in node.items() if k not in ("default", "title")
            }
            if node.get("type") == "object" and "properties" in node:
                node["required"] = list(node["properties"])
                node["additionalProperties"] = False
            return node
        if isinstance(node, list):
            return [tighten(v) for v in node]
        return node

    return tighten(inline_refs(schema))


class AnthropicAPIProvider(LLMProvider):
    name = "anthropic"

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "claude-opus-5-5",
        max_concurrency: int = 3,
        client: Any = None,
    ) -> None:
        super().__init__(model=check_model(model), max_concurrency=max_concurrency)
        if client is None:
            if not api_key:
                raise LLMError(
                    "the anthropic provider needs INBOX_TRIAGE_ANTHROPIC_API_KEY"
                )
            try:
                import anthropic
            except ImportError as exc:  # optional extra
                raise LLMError("install the extra: uv sync --extra anthropic") from exc
            client = anthropic.AsyncAnthropic(api_key=api_key)
        self.client = client

    async def _complete(
        self, *, task: str, system: str, prompt: str, schema: dict | None, model: str
    ) -> LLMResponse:
        kwargs: dict[str, Any] = {
            "model": model,
            "max_tokens": 16000,
            "system": system,
            "messages": [{"role": "user", "content": prompt}],
            "output_config": {"effort": "medium"},
        }
        if schema is not None:
            kwargs["output_config"]["format"] = {
                "type": "json_schema",
                "schema": strict_schema(schema),
            }
        response = await self.client.messages.create(**kwargs)
        if getattr(response, "stop_reason", None) == "refusal":
            raise LLMError(f"{task}: the model declined the request")
        text = "".join(
            getattr(block, "text", "")
            for block in response.content
            if getattr(block, "type", "") == "text"
        )
        data = None
        if schema is not None:
            try:
                data = json.loads(text)
            except json.JSONDecodeError as exc:
                raise LLMError(f"{task}: reply was not JSON") from exc
        usage = response.usage
        cache_read = int(getattr(usage, "cache_read_input_tokens", 0) or 0)
        return LLMResponse(
            text=text,
            data=data,
            usage=Usage(
                input_tokens=int(usage.input_tokens or 0)
                + int(getattr(usage, "cache_creation_input_tokens", 0) or 0)
                + cache_read,
                output_tokens=int(usage.output_tokens or 0),
                cache_read_tokens=cache_read,
            ),
            model=model,
        )
