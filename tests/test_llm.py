"""Provider layer: the locked-down `claude -p` call, metering, validation."""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from inbox_triage.llm import CallMeter, LLMError, metered, structured
from inbox_triage.llm.anthropic_api import AnthropicAPIProvider, strict_schema
from inbox_triage.llm.claude_code import ClaudeCodeProvider, PlanLimitError, check_model
from inbox_triage.llm.scripted import ScriptedProvider

# A stand-in for the `claude` CLI: records how it was called, prints a result.
FAKE = """\
import json, os, sys
with open(os.environ["FAKE_CLAUDE_LOG"], "w") as fh:
    json.dump({"argv": sys.argv[1:], "stdin": sys.stdin.read(), "cwd": os.getcwd(),
               "cwd_files": os.listdir(os.getcwd()),
               "keys": [os.environ.get(k) for k in ("ANTHROPIC_API_KEY", "CLAUDECODE")]}, fh)
mode = os.environ.get("FAKE_CLAUDE_MODE", "ok")
if mode == "limit":
    print(json.dumps({"type": "result", "subtype": "success", "is_error": True,
                      "api_error_status": 429, "result": "You've hit your limit"}))
    sys.exit(1)
if mode == "crash":
    print("not signed in", file=sys.stderr)
    sys.exit(2)
print(json.dumps({"type": "result", "subtype": "success", "is_error": False,
                  "result": "", "duration_ms": 1234,
                  "structured_output": json.loads(os.environ["FAKE_CLAUDE_JSON"]),
                  "usage": {"input_tokens": 3, "cache_creation_input_tokens": 1000,
                            "cache_read_input_tokens": 500, "output_tokens": 40},
                  "total_cost_usd": 0.01}))
"""


class Label(BaseModel):
    label: str
    score: float


@pytest.fixture
def fake_claude(tmp_path, monkeypatch):
    script = tmp_path / "claude"
    script.write_text(f"#!{sys.executable}\n{FAKE}")
    script.chmod(0o755)
    log = tmp_path / "call.json"
    monkeypatch.setenv("INBOX_TRIAGE_CLAUDE_BIN", str(script))
    monkeypatch.setenv("FAKE_CLAUDE_LOG", str(log))
    monkeypatch.setenv("FAKE_CLAUDE_JSON", '{"label": "refund", "score": 0.9}')
    monkeypatch.setenv("ANTHROPIC_API_KEY", "must-not-leak")
    monkeypatch.setenv("CLAUDECODE", "1")
    return lambda: json.loads(log.read_text())


def _flag(argv, name):
    return argv[argv.index(name) + 1]


async def test_claude_code_call_is_locked_down(fake_claude):
    provider = ClaudeCodeProvider(model="claude-opus-5-5")
    with metered() as meter:
        out = await structured(
            provider, Label, task="classify", system="Be terse.", prompt="secret email"
        )
    assert out == Label(label="refund", score=0.9)
    call = fake_claude()
    argv = call["argv"]
    assert argv[0] == "-p" and _flag(argv, "--model") == "claude-opus-5-5"
    assert _flag(argv, "--tools") == "" and "--strict-mcp-config" in argv
    assert json.loads(_flag(argv, "--settings")) == {"disableAllHooks": True}
    assert "--no-session-persistence" in argv
    assert _flag(argv, "--system-prompt") == "Be terse."
    assert "label" in json.loads(_flag(argv, "--json-schema"))["properties"]
    assert call["stdin"] == "secret email"  # on stdin, never in argv
    assert all("secret" not in a for a in argv)
    assert call["cwd_files"] == []  # empty dir: no project CLAUDE.md
    assert call["keys"] == [None, None]  # no API key, not a nested session
    # Metering: input = uncached + cache creation + cache read.
    assert meter.n_calls == 1
    assert meter.input_tokens == 1503 and meter.output_tokens == 40
    assert meter.calls[0].latency_ms == 1234


async def test_plan_limit_is_not_retried(fake_claude, monkeypatch):
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "limit")
    with pytest.raises(PlanLimitError):
        await ClaudeCodeProvider().complete(task="t", system="s", prompt="p", schema={})


async def test_crash_raises_llm_error(fake_claude, monkeypatch):
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "crash")
    provider = ClaudeCodeProvider(attempts=1)
    with pytest.raises(LLMError, match="not signed in"):
        await provider.complete(task="t", system="s", prompt="p")


def test_fable_models_are_refused():
    with pytest.raises(ValueError):
        check_model("claude-fable-5-2")
    with pytest.raises(ValueError):
        ClaudeCodeProvider(model="fable")
    assert check_model("claude-opus-5-5") == "claude-opus-5-5"


async def test_structured_retries_one_malformed_reply():
    provider = ScriptedProvider(
        {"classify": [{"label": "x"}, {"label": "refund", "score": 0.5}]}
    )
    meter = CallMeter()
    with metered(meter):
        out = await structured(provider, Label, task="classify", system="", prompt="hi")
    assert out.label == "refund"
    assert meter.n_calls == 2
    assert "previous reply was invalid" in provider.calls[1].prompt


async def test_structured_gives_up_after_retries():
    provider = ScriptedProvider({"classify": {"nope": 1}})
    with pytest.raises(LLMError, match="invalid structured output"):
        await structured(provider, Label, task="classify", system="", prompt="hi")


async def test_unknown_task_fails_loudly():
    with pytest.raises(LLMError):
        await ScriptedProvider({}).complete(task="draft", system="", prompt="")


def test_strict_schema_requires_everything():
    schema = strict_schema(Label.model_json_schema())
    assert schema["required"] == ["label", "score"]
    assert schema["additionalProperties"] is False


async def test_anthropic_adapter_uses_output_config_format():
    seen = {}

    class Messages:
        async def create(self, **kwargs):
            seen.update(kwargs)
            return SimpleNamespace(
                stop_reason="end_turn",
                content=[SimpleNamespace(type="text", text='{"label":"a","score":1}')],
                usage=SimpleNamespace(
                    input_tokens=10,
                    output_tokens=5,
                    cache_creation_input_tokens=0,
                    cache_read_input_tokens=0,
                ),
            )

    provider = AnthropicAPIProvider(
        api_key="", client=SimpleNamespace(messages=Messages())
    )
    out = await structured(provider, Label, task="t", system="sys", prompt="p")
    assert out.label == "a"
    assert seen["model"] == "claude-opus-5-5"
    assert seen["output_config"]["format"]["type"] == "json_schema"


async def test_backpressure_rejects_when_too_many_wait():
    import asyncio

    from inbox_triage.llm.base import Overloaded

    release = asyncio.Event()

    async def slow(call):
        return {"label": "x", "score": 1}

    class Slow(ScriptedProvider):
        async def _complete(self, **kw):
            await release.wait()
            return await super()._complete(**kw)

    provider = Slow({"t": {"label": "x", "score": 1.0}})
    provider._gate = asyncio.Semaphore(1)
    provider._max_waiting = 1
    first = asyncio.create_task(
        provider.complete(task="t", system="", prompt="", schema={})
    )
    await asyncio.sleep(0)
    second = asyncio.create_task(
        provider.complete(task="t", system="", prompt="", schema={})
    )
    await asyncio.sleep(0)
    with pytest.raises(Overloaded):
        await provider.complete(task="t", system="", prompt="", schema={})
    release.set()
    await asyncio.gather(first, second)


async def test_timeout_becomes_llm_error():
    import asyncio

    class Hang(ScriptedProvider):
        async def _complete(self, **kw):
            await asyncio.sleep(10)

    provider = Hang({})
    provider.timeout_s = 0.05
    with pytest.raises(LLMError, match="timed out"):
        await provider.complete(task="t", system="", prompt="")


async def test_rate_limiter_spaces_calls():
    from inbox_triage.llm.base import RateLimiter

    now = [0.0]
    limiter = RateLimiter(60, clock=lambda: now[0])  # 1/s, burst 6
    for _ in range(6):
        await limiter.acquire()  # the burst is free
    assert limiter.tokens < 1
    now[0] += 1.0  # one second refills one token
    await limiter.acquire()
    assert limiter.tokens < 1


async def test_effort_per_task(fake_claude):
    provider = ClaudeCodeProvider(effort="medium", effort_by_task={"classify": "low"})
    await provider.complete(task="classify", system="s", prompt="p", schema={})
    assert _flag(fake_claude()["argv"], "--effort") == "low"
    await provider.complete(task="draft", system="s", prompt="p", schema={})
    assert _flag(fake_claude()["argv"], "--effort") == "medium"


def test_effort_overrides_are_validated():
    from inbox_triage.config import Settings

    s = Settings(effort_overrides="classify=low, critique=high")
    assert s.effort_by_task == {"classify": "low", "critique": "high"}
    with pytest.raises(ValueError):
        _ = Settings(effort_overrides="classify=turbo").effort_by_task


def test_json_schema_is_built_once_per_type():
    from pydantic import BaseModel

    from inbox_triage.llm.base import json_schema

    class Out(BaseModel):
        answer: str

    first = json_schema(Out)
    assert first is json_schema(Out)  # cached, not regenerated per call
    assert first == Out.model_json_schema()


async def test_response_cache_replays_without_a_model_call(tmp_path):
    from inbox_triage.llm.base import (
        CallMeter,
        LLMProvider,
        LLMResponse,
        ResponseCache,
        Usage,
        metered,
    )

    class Counting(LLMProvider):
        name = "counting"

        def __init__(self) -> None:
            super().__init__(model="m")
            self.n = 0

        async def _complete(self, *, task, system, prompt, schema, model):
            self.n += 1
            return LLMResponse(
                text="{}", data={"n": self.n}, usage=Usage(10, 2), latency_ms=1234.0
            )

    p = Counting()
    p.cache = ResponseCache(tmp_path)
    first = await p.complete(task="t", system="s", prompt="hello", schema={"a": 1})
    with metered(CallMeter()) as meter:
        again = await p.complete(task="t", system="s", prompt="hello", schema={"a": 1})
    assert p.n == 1 and again.data == first.data == {"n": 1}
    assert meter.n_calls == 1 and meter.cache_hits == 1
    assert meter.calls[0].latency_ms == 1234.0 and meter.input_tokens == 10
    # Any change to what shapes the reply misses the cache.
    await p.complete(task="t", system="s", prompt="hello!", schema={"a": 1})
    await p.complete(task="t", system="s2", prompt="hello", schema={"a": 1})
    assert p.n == 3
    assert p.cache.stats()["hits"] == 1 and p.cache.stats()["misses"] == 3


def test_cache_key_includes_effort_per_task():
    from inbox_triage.llm.claude_code import ClaudeCodeProvider

    p = ClaudeCodeProvider(
        model="m", effort="medium", effort_by_task={"classify": "low"}
    )
    assert p.cache_options("classify") == "effort=low"
    assert p.cache_options("draft") == "effort=medium"


def test_get_provider_attaches_cache_only_when_configured(tmp_path):
    from inbox_triage.config import Settings
    from inbox_triage.llm import get_provider

    assert get_provider(Settings()).cache is None
    s = Settings(llm_cache_dir=str(tmp_path))
    assert get_provider(s).cache is not None
    assert get_provider(s, name="heuristic").cache is None  # rule-based: no cache
