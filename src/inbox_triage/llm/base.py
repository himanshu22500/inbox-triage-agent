"""The provider interface every agent calls, plus per-email call metering.

Agents never talk to a model SDK or CLI directly. They call
``structured(provider, OutputModel, task=..., system=..., prompt=...)``, which:

1. asks the provider for JSON matching ``OutputModel``'s schema,
2. validates it into the Pydantic model (one retry on a malformed reply),
3. records the call (latency, tokens) on the current ``CallMeter``.

A ``CallMeter`` is bound per email with ``metered()``, so the pipeline can report
LLM calls and tokens per email even when emails run concurrently.
"""

from __future__ import annotations

import asyncio
import contextvars
import functools
import hashlib
import json
import os
import time
from abc import ABC, abstractmethod
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    """The provider failed, timed out, or returned no usable output."""


class Overloaded(LLMError):
    """Backpressure: too many calls are already waiting; retry later."""


class RateLimiter:
    """Async token bucket: at most ``rate_per_minute`` calls, bursts up to a
    tenth of that (at least 1). Waiters are served in arrival order."""

    def __init__(self, rate_per_minute: float, *, clock=time.monotonic) -> None:
        if rate_per_minute <= 0:
            raise ValueError("rate_per_minute must be positive")
        self.rate = rate_per_minute / 60.0  # tokens per second
        self.capacity = max(1.0, rate_per_minute / 10.0)
        self.tokens = self.capacity
        self.clock = clock
        self.updated = clock()
        self._lock = asyncio.Lock()

    def _refill(self) -> None:
        now = self.clock()
        self.tokens = min(self.capacity, self.tokens + (now - self.updated) * self.rate)
        self.updated = now

    async def acquire(self) -> None:
        async with self._lock:
            self._refill()
            if self.tokens < 1.0:
                await asyncio.sleep((1.0 - self.tokens) / self.rate)
                self._refill()
            self.tokens -= 1.0


@dataclass
class Usage:
    input_tokens: int = 0  # uncached + cache-creation + cache-read input tokens
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cost_usd: float = 0.0  # as reported by the provider (list price), if any


@dataclass
class LLMResponse:
    text: str
    data: Any  # parsed JSON when a schema was given, else None
    usage: Usage = field(default_factory=Usage)
    latency_ms: float = 0.0
    model: str = ""


@dataclass
class CallRecord:
    task: str
    latency_ms: float
    input_tokens: int
    output_tokens: int
    ok: bool = True
    cached: bool = False  # answered from the response cache, no model call


@dataclass
class CallMeter:
    """Every LLM call made while this meter is bound (one email, usually)."""

    calls: list[CallRecord] = field(default_factory=list)

    @property
    def n_calls(self) -> int:
        return len(self.calls)

    @property
    def cache_hits(self) -> int:
        return sum(c.cached for c in self.calls)

    @property
    def input_tokens(self) -> int:
        return sum(c.input_tokens for c in self.calls)

    @property
    def output_tokens(self) -> int:
        return sum(c.output_tokens for c in self.calls)

    def mark(self) -> int:
        """A position to measure a step's calls from (see ``since``)."""
        return len(self.calls)

    def since(self, mark: int) -> list[CallRecord]:
        return self.calls[mark:]


_METER: contextvars.ContextVar[CallMeter | None] = contextvars.ContextVar(
    "inbox_triage_meter", default=None
)


def current_meter() -> CallMeter | None:
    return _METER.get()


@contextmanager
def metered(meter: CallMeter | None = None) -> Iterator[CallMeter]:
    """Bind a meter for the calls made inside the block (async-task safe)."""
    meter = meter or CallMeter()
    token = _METER.set(meter)
    try:
        yield meter
    finally:
        _METER.reset(token)


class ResponseCache:
    """Structured LLM replies on disk, keyed by everything that shapes a reply.

    The key hashes the provider, model, provider-specific options (effort),
    task, system prompt, prompt and schema, so any change to a prompt misses
    the cache. Used by the eval so a re-run, or an ablation that shares
    upstream stages with an earlier run, costs no model calls. A hit replays the
    original latency and token counts on the meter, flagged ``cached``. Off in
    serving by default (``INBOX_TRIAGE_LLM_CACHE_DIR`` empty).
    """

    def __init__(self, directory: str | Path) -> None:
        self.dir = Path(directory)
        self.hits = 0
        self.misses = 0

    @staticmethod
    def key(*parts: object) -> str:
        blob = json.dumps(parts, sort_keys=True, default=str, ensure_ascii=False)
        return hashlib.sha256(blob.encode()).hexdigest()

    def _path(self, key: str) -> Path:
        return self.dir / key[:2] / f"{key}.json"

    def get(self, key: str) -> LLMResponse | None:
        try:
            raw = json.loads(self._path(key).read_text())
        except (OSError, ValueError):
            self.misses += 1
            return None
        self.hits += 1
        return LLMResponse(
            text=raw.get("text", ""),
            data=raw.get("data"),
            usage=Usage(**raw.get("usage", {})),
            latency_ms=float(raw.get("latency_ms", 0.0)),
            model=raw.get("model", ""),
        )

    def put(self, key: str, response: LLMResponse) -> None:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "text": response.text,
            "data": response.data,
            "usage": {
                "input_tokens": response.usage.input_tokens,
                "output_tokens": response.usage.output_tokens,
            },
            "latency_ms": response.latency_ms,
            "model": response.model,
        }
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(payload, default=str))
        os.replace(tmp, path)

    def stats(self) -> dict[str, Any]:
        return {"dir": str(self.dir), "hits": self.hits, "misses": self.misses}


class LLMProvider(ABC):
    """One model backend. ``complete`` returns JSON when ``schema`` is given."""

    name: str = "base"
    # False for rule-based providers: their calls are not LLM calls and are
    # not counted on the meter (so a zero-LLM baseline reports zero calls).
    is_llm: bool = True

    def __init__(
        self,
        *,
        model: str = "",
        max_concurrency: int = 3,
        rate_per_minute: float | None = None,
        max_waiting: int | None = None,
        timeout_s: float | None = None,
    ) -> None:
        self.model = model
        # Bounded fan-out: the machine is shared and the plan has limits.
        self._gate = asyncio.Semaphore(max_concurrency)
        self._limiter = RateLimiter(rate_per_minute) if rate_per_minute else None
        self._max_waiting = max_waiting
        self._waiting = 0
        self.timeout_s = timeout_s
        self.cache: ResponseCache | None = None

    def cache_options(self, task: str) -> str:
        """Provider options that change a reply (e.g. effort), for cache keys."""
        return ""

    @abstractmethod
    async def _complete(
        self,
        *,
        task: str,
        system: str,
        prompt: str,
        schema: dict | None,
        model: str,
    ) -> LLMResponse: ...

    async def complete(
        self,
        *,
        task: str,
        system: str,
        prompt: str,
        schema: dict | None = None,
        model: str | None = None,
    ) -> LLMResponse:
        """One call, behind backpressure, a concurrency gate, a rate limit and a
        timeout. Raises ``Overloaded`` at once when too many calls are waiting."""
        cache_key = ""
        if self.cache is not None and self.is_llm:
            cache_key = ResponseCache.key(
                self.name,
                model or self.model,
                self.cache_options(task),
                task,
                system,
                prompt,
                schema,
            )
            hit = self.cache.get(cache_key)
            if hit is not None:
                meter = current_meter()
                if meter is not None:
                    meter.calls.append(
                        CallRecord(
                            task=task,
                            latency_ms=hit.latency_ms,
                            input_tokens=hit.usage.input_tokens,
                            output_tokens=hit.usage.output_tokens,
                            cached=True,
                        )
                    )
                return hit
        if self._max_waiting is not None and self._waiting >= self._max_waiting:
            raise Overloaded(f"{self._waiting} LLM calls already waiting")
        self._waiting += 1
        try:
            await self._gate.acquire()
        finally:
            self._waiting -= 1
        try:
            if self._limiter is not None:
                await self._limiter.acquire()
            start = time.perf_counter()
            call = self._complete(
                task=task,
                system=system,
                prompt=prompt,
                schema=schema,
                model=model or self.model,
            )
            try:
                response = await (
                    asyncio.wait_for(call, self.timeout_s) if self.timeout_s else call
                )
            except TimeoutError as exc:
                self._record_failure(task, start)
                raise LLMError(
                    f"{task}: timed out after {self.timeout_s:.0f}s"
                ) from exc
            except Exception:
                self._record_failure(task, start)
                raise
        finally:
            self._gate.release()
        if not response.latency_ms:
            response.latency_ms = (time.perf_counter() - start) * 1000
        if cache_key and self.cache is not None:
            self.cache.put(cache_key, response)
        meter = current_meter()
        if meter is not None and self.is_llm:
            meter.calls.append(
                CallRecord(
                    task=task,
                    latency_ms=response.latency_ms,
                    input_tokens=response.usage.input_tokens,
                    output_tokens=response.usage.output_tokens,
                )
            )
        return response

    def _record_failure(self, task: str, start: float) -> None:
        # A failed call still costs time (and usually tokens); count it so an
        # error result does not under-report the calls it made.
        meter = current_meter()
        if meter is not None and self.is_llm:
            meter.calls.append(
                CallRecord(
                    task=task,
                    latency_ms=(time.perf_counter() - start) * 1000,
                    input_tokens=0,
                    output_tokens=0,
                    ok=False,
                )
            )


@functools.cache
def json_schema(output_type: type[BaseModel]) -> dict:
    """The JSON schema for ``output_type``, built once per type.

    Pydantic regenerates a schema on every ``model_json_schema()`` call; doing
    that on every LLM call was the largest single cost on the non-LLM path
    (``benchmarks/results/profile-before-*.json``). Callers treat the result as
    read-only; the providers build new dicts from it.
    """
    return output_type.model_json_schema()


async def structured(
    provider: LLMProvider,
    output_type: type[T],
    *,
    task: str,
    system: str,
    prompt: str,
    model: str | None = None,
    retries: int = 1,
) -> T:
    """Ask for ``output_type`` as JSON and validate it; retry a malformed reply."""
    schema = json_schema(output_type)
    last_error: Exception | None = None
    for attempt in range(retries + 1):
        nudge = (
            ""
            if attempt == 0
            else f"\n\nYour previous reply was invalid ({last_error}). "
            "Reply with JSON that matches the schema exactly."
        )
        response = await provider.complete(
            task=task, system=system, prompt=prompt + nudge, schema=schema, model=model
        )
        try:
            if response.data is None:
                raise LLMError("no structured output")
            return output_type.model_validate(response.data)
        except (ValidationError, LLMError) as exc:
            last_error = exc
    raise LLMError(f"{task}: invalid structured output after retries: {last_error}")
