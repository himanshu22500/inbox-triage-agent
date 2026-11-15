"""OpenTelemetry tracing: one span per agent step, one root span per email.

    setup_tracing(settings)                  # once, at startup (idempotent)
    with email_span(email.id, thread_id) as root:
        with step("classify", state) as s:   # span "triage.classify"
            ...
            s.set({"triage.category": c.category})
        s.metric                             # StepMetric(latency, LLM calls/tokens)
        record_result(root, result)

Exporters (``settings.otel_exporter``): ``none``, ``console``, ``jsonl`` (one
JSON object per span appended to ``settings.otel_path``) or ``otlp`` (needs the
optional ``opentelemetry-exporter-otlp-proto-http``: ``uv sync --extra otlp``).

Privacy: spans carry ids, labels, counts and timings only, never email text,
names or addresses. Exceptions are recorded by type only (an exception message
can quote model output, which can quote the email).

The tracer provider is kept in this module rather than installed as the global
OpenTelemetry provider, so reconfiguring it (tests, a CLI flag) never hits the
global's set-once rule.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from typing import Any

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    ConsoleSpanExporter,
    SimpleSpanProcessor,
    SpanExporter,
    SpanExportResult,
)
from opentelemetry.trace import Span, Status, StatusCode, Tracer

from inbox_triage.config import Settings, get_settings
from inbox_triage.llm.base import current_meter
from inbox_triage.models import StepMetric, TriageResult

TRACER_NAME = "inbox_triage"
SERVICE_NAME = "inbox-triage-agent"
EXPORTERS = ("none", "console", "jsonl", "otlp")
OTLP_TRACES_PATH = "/v1/traces"


# --------------------------------------------------------------------------- #
# Exporters and setup
# --------------------------------------------------------------------------- #


def _iso(ns: int | None) -> str | None:
    if ns is None:
        return None
    return datetime.fromtimestamp(ns / 1e9, tz=UTC).isoformat(timespec="microseconds")


def span_to_dict(span: ReadableSpan) -> dict[str, Any]:
    ctx = span.get_span_context()
    start, end = span.start_time, span.end_time
    return {
        "name": span.name,
        "trace_id": format(ctx.trace_id, "032x") if ctx else None,
        "span_id": format(ctx.span_id, "016x") if ctx else None,
        "parent_id": format(span.parent.span_id, "016x") if span.parent else None,
        "start": _iso(start),
        "end": _iso(end),
        "duration_ms": round((end - start) / 1e6, 3) if start and end else None,
        "status": span.status.status_code.name,
        "attributes": dict(span.attributes or {}),
        "events": [
            {"name": e.name, "attributes": dict(e.attributes or {})}
            for e in span.events
        ],
    }


class JsonlSpanExporter(SpanExporter):
    """Appends one JSON object per finished span to a file."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        lines = "".join(json.dumps(span_to_dict(s), default=str) + "\n" for s in spans)
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self._lock, self.path.open("a", encoding="utf-8") as fh:
                fh.write(lines)
        except OSError:
            return SpanExportResult.FAILURE
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        return None

    def force_flush(self, timeout_millis: int = 30_000) -> bool:
        return True


def _otlp_exporter(endpoint: str) -> SpanExporter:
    try:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
            OTLPSpanExporter,
        )
    except ImportError as exc:
        raise RuntimeError(
            "INBOX_TRIAGE_OTEL_EXPORTER=otlp needs the optional OTLP exporter: "
            "uv sync --extra otlp"
        ) from exc
    endpoint = endpoint.rstrip("/")
    if endpoint and not endpoint.endswith(OTLP_TRACES_PATH):
        endpoint += OTLP_TRACES_PATH
    exporter: SpanExporter = OTLPSpanExporter(endpoint=endpoint or None)
    return exporter


@dataclass
class _Tracing:
    key: tuple[Any, ...]
    provider: TracerProvider
    tracer: Tracer


_lock = threading.Lock()
_current: _Tracing | None = None


def setup_tracing(
    settings: Settings | None = None, *, exporter: SpanExporter | None = None
) -> TracerProvider:
    """Configure tracing from settings; calling it again with the same
    configuration returns the existing provider.

    ``exporter`` overrides the configured exporter (e.g. an
    ``InMemorySpanExporter`` in tests) and always installs a fresh provider.
    """
    global _current
    settings = settings or get_settings()
    kind = (settings.otel_exporter or "none").strip().lower()
    if exporter is None and kind not in EXPORTERS:
        raise ValueError(
            f"unknown otel exporter {kind!r} (one of {', '.join(EXPORTERS)})"
        )
    key: tuple[Any, ...] = (
        ("custom", id(exporter))
        if exporter is not None
        else (kind, settings.otel_path, settings.otlp_endpoint)
    )
    with _lock:
        if _current is not None and _current.key == key:
            return _current.provider
        provider = TracerProvider(
            resource=Resource.create({"service.name": SERVICE_NAME})
        )
        if exporter is not None:
            provider.add_span_processor(SimpleSpanProcessor(exporter))
        elif kind == "console":
            provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))
        elif kind == "jsonl":
            provider.add_span_processor(
                SimpleSpanProcessor(JsonlSpanExporter(settings.otel_path))
            )
        elif kind == "otlp":
            provider.add_span_processor(
                BatchSpanProcessor(_otlp_exporter(settings.otlp_endpoint))
            )
        previous, _current = (
            _current,
            _Tracing(key, provider, provider.get_tracer(TRACER_NAME)),
        )
    if previous is not None:
        previous.provider.shutdown()
    return provider


def reset_tracing() -> None:
    """Flush and drop the configured provider (spans become no-ops)."""
    global _current
    with _lock:
        previous, _current = _current, None
    if previous is not None:
        previous.provider.shutdown()


def get_tracer() -> Tracer:
    """The configured tracer, or OpenTelemetry's global (no-op by default)."""
    current = _current
    return current.tracer if current is not None else trace.get_tracer(TRACER_NAME)


# --------------------------------------------------------------------------- #
# Spans
# --------------------------------------------------------------------------- #

AttrValue = str | bool | int | float | Sequence[str]


def _attr_value(value: Any) -> AttrValue | None:
    if value is None:
        return None
    if isinstance(value, Enum):
        return str(value.value)
    if isinstance(value, str | bool | int | float):
        return value
    if isinstance(value, list | tuple | set | frozenset):
        return [str(_attr_value(v)) for v in value]
    return str(value)


def set_attributes(span: Span, attrs: Mapping[str, Any]) -> None:
    """Set span attributes from labels, ids and counts (``None`` is skipped).
    Callers pass only labels, ids, counts and timings: never message text."""
    for key, value in attrs.items():
        converted = _attr_value(value)
        if converted is not None:
            span.set_attribute(key, converted)


def record_error(span: Span, exc: BaseException) -> None:
    """Mark the span failed, recording the exception type only."""
    name = type(exc).__name__
    span.set_status(Status(StatusCode.ERROR, name))
    span.set_attribute("error.type", name)
    span.add_event("exception", {"exception.type": name})


@dataclass
class StepRecorder:
    """Handle for the step in progress: add outcome attributes, mark a failure.
    ``metric`` is filled in when the step ends."""

    name: str
    span: Span
    metric: StepMetric | None = None
    failed: bool = field(default=False)

    def set(self, attrs: Mapping[str, Any]) -> None:
        set_attributes(self.span, attrs)

    def fail(self, exc: BaseException) -> None:
        self.failed = True
        record_error(self.span, exc)


@contextmanager
def step(
    name: str, state: Mapping[str, Any] | None = None, *, email_id: str = ""
) -> Iterator[StepRecorder]:
    """Run one agent step inside span ``triage.<name>``.

    Records latency and the LLM calls/tokens made inside the block (the delta of
    the bound ``CallMeter``) as span attributes and as ``recorder.metric``.
    An exception escaping the block is recorded (by type) and re-raised.
    Usable from async code: nothing in it blocks.
    """
    email_id = email_id or str((state or {}).get("email_id", ""))
    meter = current_meter()
    mark = meter.mark() if meter is not None else 0
    start = time.perf_counter()
    with get_tracer().start_as_current_span(
        f"triage.{name}", record_exception=False, set_status_on_exception=False
    ) as span:
        set_attributes(span, {"email.id": email_id or None, "triage.step": name})
        recorder = StepRecorder(name=name, span=span)
        try:
            yield recorder
        except BaseException as exc:
            recorder.fail(exc)
            raise
        finally:
            calls = meter.since(mark) if meter is not None else []
            recorder.metric = StepMetric(
                step=name,
                latency_ms=round((time.perf_counter() - start) * 1000, 3),
                llm_calls=len(calls),
                input_tokens=sum(c.input_tokens for c in calls),
                output_tokens=sum(c.output_tokens for c in calls),
            )
            set_attributes(
                span,
                {
                    "llm.calls": recorder.metric.llm_calls,
                    "llm.input_tokens": recorder.metric.input_tokens,
                    "llm.output_tokens": recorder.metric.output_tokens,
                    "step.latency_ms": recorder.metric.latency_ms,
                },
            )


@contextmanager
def email_span(email_id: str, thread_id: str = "") -> Iterator[Span]:
    """The root span ``triage.email`` that every step span nests under."""
    with get_tracer().start_as_current_span(
        "triage.email", record_exception=False, set_status_on_exception=False
    ) as span:
        set_attributes(span, {"email.id": email_id, "thread.id": thread_id or None})
        try:
            yield span
        except BaseException as exc:
            record_error(span, exc)
            raise


def result_attributes(result: TriageResult) -> dict[str, Any]:
    """Totals and labels of a finished triage, for the root span and logs."""
    attrs: dict[str, Any] = {
        "triage.status": result.status,
        "triage.latency_ms": result.latency_ms,
        "triage.critic_rounds": result.critic_rounds,
        "triage.steps": len(result.steps),
        "retrieval.count": len(result.retrieved),
        "llm.calls": result.llm_calls,
        "llm.input_tokens": result.input_tokens,
        "llm.output_tokens": result.output_tokens,
    }
    if c := result.classification:
        attrs |= {
            "triage.category": c.category,
            "triage.intent": c.intent,
            "triage.priority": c.priority,
            "triage.sentiment": c.sentiment,
            "triage.confidence": c.confidence,
            "triage.flags": [f.value for f in c.flags],
        }
    if r := result.routing:
        attrs |= {"triage.route": r.route, "triage.escalate": r.escalate}
    if result.critic is not None:
        attrs["critic.verdict"] = result.critic.verdict
    return attrs


def record_result(span: Span, result: TriageResult) -> None:
    set_attributes(span, result_attributes(result))
    if result.status == "error":
        span.set_status(Status(StatusCode.ERROR, "triage failed"))
