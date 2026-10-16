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
import time
from abc import ABC, abstractmethod
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    """The provider failed, timed out, or returned no usable output."""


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


@dataclass
class CallMeter:
    """Every LLM call made while this meter is bound (one email, usually)."""

    calls: list[CallRecord] = field(default_factory=list)

    @property
    def n_calls(self) -> int:
        return len(self.calls)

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


class LLMProvider(ABC):
    """One model backend. ``complete`` returns JSON when ``schema`` is given."""

    name: str = "base"

    def __init__(self, *, model: str = "", max_concurrency: int = 3) -> None:
        self.model = model
        # Bounded fan-out: the machine is shared and the plan has limits.
        self._gate = asyncio.Semaphore(max_concurrency)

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
        async with self._gate:
            start = time.perf_counter()
            response = await self._complete(
                task=task,
                system=system,
                prompt=prompt,
                schema=schema,
                model=model or self.model,
            )
        if not response.latency_ms:
            response.latency_ms = (time.perf_counter() - start) * 1000
        meter = current_meter()
        if meter is not None:
            meter.calls.append(
                CallRecord(
                    task=task,
                    latency_ms=response.latency_ms,
                    input_tokens=response.usage.input_tokens,
                    output_tokens=response.usage.output_tokens,
                )
            )
        return response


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
    schema = output_type.model_json_schema()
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
