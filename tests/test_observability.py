"""Tracing: one span per executed step under a root span, metrics as
attributes, and no email text anywhere in a span."""

from __future__ import annotations

import json
import sys
from collections.abc import Iterator
from typing import Any

import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from test_agents_fakes import FakeRetriever, happy_replies, message

from inbox_triage import observability
from inbox_triage.config import Settings
from inbox_triage.llm.base import LLMError, metered
from inbox_triage.llm.scripted import ScriptedProvider
from inbox_triage.pipeline import TriagePipeline

BODY = (
    "Zebediah here: I was charged twice for my subscription and my neighbour at "
    "42 Quince Lane says the same. Write to zeb@example.org."
)
SUBJECT = "Duplicate charge on my plan"
SENDER = "Zebediah Quill <zeb@example.org>"
SECRETS = (BODY, SUBJECT, "Zebediah", "Quince", "zeb@example.org", "charged twice")


@pytest.fixture
def spans() -> Iterator[InMemorySpanExporter]:
    exporter = InMemorySpanExporter()
    observability.setup_tracing(Settings(otel_exporter="none"), exporter=exporter)
    yield exporter
    observability.reset_tracing()


async def triage(replies: dict[str, Any]) -> None:
    pipeline = TriagePipeline(
        ScriptedProvider(replies),
        FakeRetriever(),
        settings=Settings(otel_exporter="none"),
    )
    await pipeline.triage(message(BODY, subject=SUBJECT, sender=SENDER))


def _values(attributes: Any) -> list[str]:
    out: list[str] = []
    for value in (attributes or {}).values():
        out += [str(v) for v in value] if isinstance(value, tuple) else [str(value)]
    return out


def all_text(exporter: InMemorySpanExporter) -> list[str]:
    text: list[str] = []
    for span in exporter.get_finished_spans():
        text += [span.name, *_values(span.attributes)]
        if span.status.description:
            text.append(span.status.description)
        for event in span.events:
            text += [event.name, *_values(event.attributes)]
    return text


async def test_one_span_per_step_under_the_root(spans):
    await triage(happy_replies())
    finished = spans.get_finished_spans()
    names = [s.name for s in finished]
    assert names == [
        "triage.classify",
        "triage.route",
        "triage.retrieve",
        "triage.draft",
        "triage.critique",
        "triage.finalize",
        "triage.email",
    ]
    root = finished[-1]
    assert all(s.parent is not None for s in finished[:-1])
    assert all(
        s.parent is not None and s.parent.span_id == root.context.span_id
        for s in finished[:-1]
    )
    for s in finished[:-1]:
        attrs = s.attributes or {}
        assert attrs["email.id"] == "e1"
        assert attrs["triage.step"] == s.name.removeprefix("triage.")
        assert {"llm.calls", "llm.input_tokens", "llm.output_tokens"} <= set(attrs)

    by_name = {s.name: s.attributes or {} for s in finished}
    assert by_name["triage.classify"]["llm.calls"] == 1
    assert by_name["triage.classify"]["triage.category"] == "billing"
    assert by_name["triage.route"]["triage.route"] == "billing"
    assert by_name["triage.critique"]["critic.verdict"] == "approve"
    assert by_name["triage.finalize"]["triage.status"] == "queued"
    assert by_name["triage.email"]["llm.calls"] == 3
    assert by_name["triage.email"]["llm.input_tokens"] == 300
    assert by_name["triage.email"]["triage.status"] == "queued"


async def test_no_email_text_in_any_span(spans):
    await triage(happy_replies())
    text = all_text(spans)
    assert text
    for value in text:
        for secret in SECRETS:
            assert secret.lower() not in value.lower(), (secret, value)


async def test_failures_are_recorded_by_type_only(spans):
    await triage(happy_replies(classify=LLMError(f"bad output: {BODY}")))
    finished = {s.name: s for s in spans.get_finished_spans()}
    classify = finished["triage.classify"]
    assert classify.status.status_code.name == "ERROR"
    assert [e.name for e in classify.events] == ["exception"]
    assert (classify.events[0].attributes or {})["exception.type"] == "LLMError"
    assert finished["triage.email"].status.status_code.name == "ERROR"
    for value in all_text(spans):
        assert "Zebediah" not in value


async def test_step_records_the_meter_delta(spans):
    provider = ScriptedProvider({"t": {"x": 1}}, tokens=(7, 3))
    with metered():
        await provider.complete(task="t", system="", prompt="", schema={})
        with observability.step("probe", {"email_id": "e9"}) as rec:
            await provider.complete(task="t", system="", prompt="", schema={})
            rec.set({"triage.category": None, "probe.ids": ["a", "b"]})
    assert rec.metric is not None
    assert (rec.metric.llm_calls, rec.metric.input_tokens) == (1, 7)
    span = spans.get_finished_spans()[-1]
    attrs = span.attributes or {}
    assert attrs["email.id"] == "e9" and attrs["llm.output_tokens"] == 3
    assert attrs["probe.ids"] == ("a", "b") and "triage.category" not in attrs


def test_step_reraises_and_still_records(spans):
    with pytest.raises(ValueError), observability.step("boom") as rec:
        raise ValueError("secret text")
    assert rec.failed and rec.metric is not None
    assert "secret text" not in " ".join(all_text(spans))


def test_jsonl_exporter_writes_one_object_per_span(tmp_path):
    path = tmp_path / "traces" / "spans.jsonl"
    settings = Settings(otel_exporter="jsonl", otel_path=str(path))
    try:
        observability.setup_tracing(settings)
        with (
            observability.email_span("e1", "t1"),
            observability.step("probe", email_id="e1"),
        ):
            pass
    finally:
        observability.reset_tracing()
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert [r["name"] for r in records] == ["triage.probe", "triage.email"]
    probe, root = records
    assert probe["parent_id"] == root["span_id"]
    assert probe["trace_id"] == root["trace_id"]
    assert probe["attributes"]["email.id"] == "e1"
    assert root["attributes"]["thread.id"] == "t1"
    assert probe["duration_ms"] >= 0


def test_setup_is_idempotent():
    settings = Settings(otel_exporter="none")
    try:
        first = observability.setup_tracing(settings)
        assert observability.setup_tracing(settings) is first
        console = observability.setup_tracing(Settings(otel_exporter="console"))
        assert console is not first
    finally:
        observability.reset_tracing()


def test_otlp_without_the_extra_explains_how_to_install(monkeypatch):
    monkeypatch.setitem(
        sys.modules, "opentelemetry.exporter.otlp.proto.http.trace_exporter", None
    )
    settings = Settings(otel_exporter="otlp", otlp_endpoint="http://localhost:4318")
    with pytest.raises(RuntimeError, match="uv sync --extra otlp"):
        observability.setup_tracing(settings)
    observability.reset_tracing()


def test_without_setup_spans_are_no_ops():
    observability.reset_tracing()
    with observability.step("probe") as rec:
        pass
    assert rec.metric is not None and rec.metric.llm_calls == 0
