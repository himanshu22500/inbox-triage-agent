"""The default provider: the headless Claude Code CLI (``claude -p``).

Uses the Claude Code sign-in already on the machine, so no API key is needed.
Prompts carry untrusted email text, so every call is locked down (the same
pattern as the author's daily-agent project):

- ``--tools ""`` and ``--strict-mcp-config``: no tools, no MCP servers;
- ``disableAllHooks``: user hooks never fire from a background call;
- ``--no-session-persistence``: no transcript is written;
- ``--system-prompt`` replaces Claude Code's agent prompt with the task's, and
  the call runs from an empty temporary directory (no project ``CLAUDE.md``);
- the prompt goes in on stdin, never on the command line;
- ``ANTHROPIC_API_KEY`` / ``ANTHROPIC_AUTH_TOKEN`` are not passed on, so a key in
  the environment can't override the CLI's own sign-in.

``--json-schema`` makes the CLI return ``structured_output`` that matches the
schema; ``usage`` gives the token counts recorded per call.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

from inbox_triage.llm.base import LLMError, LLMProvider, LLMResponse, Usage

_DROPPED_VARS = (
    "CLAUDECODE",
    "CLAUDE_CODE_ENTRYPOINT",
    "CLAUDE_CODE_SSE_PORT",
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
)
_FORBIDDEN_MODEL_WORDS = ("fable", "mythos")


class PlanLimitError(LLMError):
    """The Claude plan's usage limit was hit; retrying now won't help."""


def claude_binary(configured: str = "") -> str:
    """``configured``, else ``INBOX_TRIAGE_CLAUDE_BIN``, else ``claude`` on PATH."""
    path = configured or os.environ.get("INBOX_TRIAGE_CLAUDE_BIN", "").strip()
    if path:
        return path
    return shutil.which("claude") or str(Path.home() / ".local" / "bin" / "claude")


def check_model(model: str) -> str:
    """Refuse model names this project must not use (Fable / Mythos tiers)."""
    if any(word in model.lower() for word in _FORBIDDEN_MODEL_WORDS):
        raise ValueError(f"model {model!r} is not allowed in this project")
    return model


def inline_refs(schema: dict) -> dict:
    """A JSON schema with local ``$defs`` references expanded in place."""
    defs = schema.get("$defs", {})

    def expand(node: Any) -> Any:
        if isinstance(node, dict):
            ref = node.get("$ref")
            if isinstance(ref, str) and ref.startswith("#/$defs/"):
                return expand(defs[ref.split("/")[-1]])
            return {k: expand(v) for k, v in node.items() if k != "$defs"}
        if isinstance(node, list):
            return [expand(v) for v in node]
        return node

    return expand(schema)


def build_args(
    binary: str,
    *,
    model: str,
    system: str,
    schema: dict | None,
    effort: str | None = None,
) -> list[str]:
    args = [
        binary,
        "-p",
        "--model",
        check_model(model),
        "--output-format",
        "json",
        "--tools",
        "",
        "--strict-mcp-config",
        "--settings",
        json.dumps({"disableAllHooks": True}),
        "--no-session-persistence",
        "--system-prompt",
        system,
    ]
    if effort:
        args += ["--effort", effort]
    if schema is not None:
        args += ["--json-schema", json.dumps(inline_refs(schema))]
    return args


def child_env() -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if k not in _DROPPED_VARS}


def _is_plan_limit(text: str, status: Any) -> bool:
    lowered = text.lower()
    return str(status or "") == "429" or (
        "limit" in lowered and ("hit your" in lowered or "usage limit" in lowered)
    )


def parse_output(stdout: bytes, *, want_structured: bool, model: str) -> LLMResponse:
    """Read the CLI's final ``result`` JSON object."""
    data: dict | None = None
    for line in reversed(stdout.decode(errors="replace").strip().splitlines()):
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict):
            data = event
            if event.get("type") == "result":
                break
    if data is None:
        raise LLMError("claude returned no JSON result")
    message = str(data.get("result") or "").strip()
    if data.get("is_error") or data.get("subtype") not in (None, "success"):
        status = data.get("api_error_status")
        detail = message.splitlines()[0][:200] if message else "unknown error"
        error = f"claude error{f' {status}' if status else ''}: {detail}"
        if _is_plan_limit(message, status):
            raise PlanLimitError(error)
        raise LLMError(error)
    structured = data.get("structured_output")
    if want_structured and structured is None:
        # Some CLI versions put the JSON in `result` only.
        try:
            structured = json.loads(message)
        except (json.JSONDecodeError, TypeError):
            raise LLMError("claude returned no structured output") from None
    usage = data.get("usage") or {}
    cache_read = int(usage.get("cache_read_input_tokens") or 0)
    input_tokens = (
        int(usage.get("input_tokens") or 0)
        + int(usage.get("cache_creation_input_tokens") or 0)
        + cache_read
    )
    try:
        cost = float(data.get("total_cost_usd") or 0.0)
    except (TypeError, ValueError):
        cost = 0.0
    return LLMResponse(
        text=message,
        data=structured,
        usage=Usage(
            input_tokens=input_tokens,
            output_tokens=int(usage.get("output_tokens") or 0),
            cache_read_tokens=cache_read,
            cost_usd=cost,
        ),
        latency_ms=float(data.get("duration_ms") or 0.0),
        model=model,
    )


class ClaudeCodeProvider(LLMProvider):
    name = "claude-code"

    def __init__(
        self,
        *,
        model: str = "claude-opus-5-5",
        binary: str = "",
        timeout_s: float = 180.0,
        max_concurrency: int = 3,
        rate_per_minute: float | None = None,
        max_waiting: int | None = None,
        attempts: int = 2,
        effort: str | None = None,
        effort_by_task: dict[str, str] | None = None,
    ) -> None:
        super().__init__(
            model=check_model(model),
            max_concurrency=max_concurrency,
            rate_per_minute=rate_per_minute,
            max_waiting=max_waiting,
        )
        self.binary = binary
        self.timeout_s = timeout_s
        self.attempts = attempts
        self.effort = effort
        self.effort_by_task = dict(effort_by_task or {})

    def cache_options(self, task: str) -> str:
        return f"effort={self.effort_by_task.get(task, self.effort)}"

    async def _complete(
        self, *, task: str, system: str, prompt: str, schema: dict | None, model: str
    ) -> LLMResponse:
        last: LLMError | None = None
        for attempt in range(self.attempts):
            try:
                return await self._once(
                    system=system,
                    prompt=prompt,
                    schema=schema,
                    model=model,
                    effort=self.effort_by_task.get(task, self.effort),
                )
            except PlanLimitError:
                raise
            except LLMError as exc:  # transient CLI / network failure: retry once
                last = exc
                await asyncio.sleep(2.0 * (attempt + 1))
        raise last or LLMError("claude failed")

    async def _once(
        self,
        *,
        system: str,
        prompt: str,
        schema: dict | None,
        model: str,
        effort: str | None = None,
    ) -> LLMResponse:
        args = build_args(
            claude_binary(self.binary),
            model=model,
            system=system,
            schema=schema,
            effort=effort,
        )
        with (
            tempfile.TemporaryDirectory(prefix="inbox-triage-claude-") as workdir,
            tempfile.TemporaryFile() as stdin,
        ):
            # A file, not a pipe: all input is there when the process starts.
            stdin.write(prompt.encode())
            stdin.flush()
            stdin.seek(0)
            try:
                proc = await asyncio.create_subprocess_exec(
                    *args,
                    stdin=stdin,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    cwd=workdir,
                    env=child_env(),
                )
            except FileNotFoundError as exc:
                raise LLMError(f"claude CLI not found at {args[0]}") from exc
            try:
                stdout, stderr = await asyncio.wait_for(
                    proc.communicate(), self.timeout_s
                )
            except TimeoutError as exc:
                proc.kill()
                await proc.wait()
                raise LLMError(f"claude timed out after {self.timeout_s:.0f}s") from exc
        if not stdout.strip():
            tail = stderr.decode(errors="replace").strip().splitlines()
            detail = (tail or ["no output"])[-1][:200]
            if _is_plan_limit("\n".join(tail[-5:]), None):
                raise PlanLimitError(f"claude exited {proc.returncode}: {detail}")
            raise LLMError(f"claude exited {proc.returncode}: {detail}")
        return parse_output(stdout, want_structured=schema is not None, model=model)
