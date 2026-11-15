"""The pipeline: per-email metrics, concurrency, persistence, audit, learning."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime
from typing import Any

import pytest
from test_agents_fakes import (
    BILLING_BODY,
    CUSTOMER,
    FakeRetriever,
    classification,
    happy_replies,
    message,
)

from inbox_triage.config import Settings
from inbox_triage.llm.base import LLMError, LLMResponse
from inbox_triage.llm.heuristic import HeuristicProvider
from inbox_triage.llm.scripted import ScriptedProvider
from inbox_triage.models import EmailMessage
from inbox_triage.pipeline import TriagePipeline, build_pipeline, feedback_chunk
from inbox_triage.store import Review, Store


def settings(**kw: Any) -> Settings:
    return Settings(otel_exporter="none", company_name="Acme Climate", **kw)


def pipeline(provider, **kw: Any) -> TriagePipeline:
    retriever = kw.pop("retriever", FakeRetriever())
    return TriagePipeline(provider, retriever, settings=settings(), **kw)


@pytest.fixture
def store(tmp_path) -> Store:
    return Store(tmp_path / "triage.db")


async def test_metrics_match_the_model_calls():
    provider = ScriptedProvider(happy_replies(), tokens=(100, 20))
    result = await pipeline(provider).triage(message(BILLING_BODY))

    assert result.status == "queued"
    assert result.llm_calls == len(provider.calls) == 3
    assert (result.input_tokens, result.output_tokens) == (300, 60)
    per_step = {s.step: s.llm_calls for s in result.steps}
    assert per_step == {
        "classify": 1,
        "route": 0,
        "retrieve": 0,
        "draft": 1,
        "critique": 1,
        "finalize": 0,
    }
    assert sum(s.input_tokens for s in result.steps) == result.input_tokens
    assert result.latency_ms >= sum(s.latency_ms for s in result.steps) * 0.5
    assert result.thread_id == "t1"


async def test_a_failed_call_still_reports_metrics():
    provider = ScriptedProvider(happy_replies(classify=LLMError("model unavailable")))
    result = await pipeline(provider).triage(message(BILLING_BODY))
    assert result.status == "error" and "LLMError" in result.error
    assert [s.step for s in result.steps] == ["classify", "finalize"]
    # The failed call is still counted: it cost time.
    assert result.llm_calls == 1 and result.latency_ms > 0


async def test_an_unexpected_graph_error_becomes_an_error_result(monkeypatch):
    p = pipeline(ScriptedProvider(happy_replies()))

    async def boom(*_: Any, **__: Any) -> Any:
        raise RuntimeError("graph bug")

    monkeypatch.setattr(p.graph, "ainvoke", boom)
    result = await p.triage(message(BILLING_BODY))
    assert result.status == "error" and result.error == "RuntimeError: graph bug"


async def test_clean_body_is_filled_from_the_raw_body():
    raw = (
        "My second charge is still there.\n\n"
        "On Mon, Jan 5, 2026 at 9:00 AM Support <support@acme.example> wrote:\n"
        "> QUOTED-HISTORY-LINE\n"
    )
    provider = ScriptedProvider(happy_replies())
    await pipeline(provider).triage(message(raw, clean=False))
    prompt = provider.calls_for("classify")[0].prompt
    assert "My second charge is still there." in prompt
    assert "QUOTED-HISTORY-LINE" not in prompt


class SlowProvider(ScriptedProvider):
    """Tracks how many calls are in flight at once."""

    def __init__(self, replies: dict[str, Any]) -> None:
        super().__init__(replies)
        self.in_flight = 0
        self.peak = 0

    async def _complete(self, **kw: Any) -> LLMResponse:
        self.in_flight += 1
        self.peak = max(self.peak, self.in_flight)
        try:
            await asyncio.sleep(0.01)
            return await super()._complete(**kw)
        finally:
            self.in_flight -= 1


async def test_triage_many_bounds_concurrency_and_keeps_order():
    provider = SlowProvider(happy_replies())
    emails = [message(BILLING_BODY, id=f"e{i}", thread_id=f"t{i}") for i in range(6)]
    items: list[Any] = [*emails[:3], *((m, []) for m in emails[3:])]

    results = await pipeline(provider).triage_many(items, concurrency=2)

    assert [r.email_id for r in results] == [m.id for m in emails]
    assert provider.peak == 2
    assert all(r.llm_calls == 3 for r in results)  # meters don't bleed across emails


async def test_results_and_emails_are_saved(store):
    provider = ScriptedProvider(happy_replies())
    earlier = message("first message", id="e0")
    await pipeline(provider, store=store).triage(message(BILLING_BODY), [earlier])

    saved = store.get_triage("e1")
    assert saved is not None and saved.status == "queued"
    assert saved.steps and saved.llm_calls == 3
    email = store.get_email("e1")
    assert email is not None and email.clean_body == BILLING_BODY
    assert store.get_email("e0") is not None


async def test_history_is_loaded_from_the_store(store):
    earlier = message("EARLIER-CONTEXT", id="e0")
    earlier.date = datetime(2026, 1, 1, tzinfo=UTC)
    later = message("LATER-MESSAGE", id="e2")
    later.date = datetime(2026, 1, 3, tzinfo=UTC)
    store.add_emails([earlier, later], source="imap")
    latest = message(BILLING_BODY)
    latest.date = datetime(2026, 1, 2, tzinfo=UTC)

    provider = ScriptedProvider(happy_replies())
    await pipeline(provider, store=store).triage(latest)

    prompt = provider.calls_for("classify")[0].prompt
    assert "EARLIER-CONTEXT" in prompt and "LATER-MESSAGE" not in prompt
    assert store.list_emails()  # the ingestion source is kept, nothing replaced


async def test_reviewer_feedback_reaches_the_drafter(store):
    provider = ScriptedProvider(happy_replies())
    p = pipeline(provider, store=store)
    await p.triage(message(BILLING_BODY, id="old"))
    store.record_review(
        "old", "edit", final_body="EDITED-REPLY", reason="REVIEWER-REASON"
    )
    await p.triage(message(BILLING_BODY, id="new"))
    prompt = provider.calls_for("draft")[-1].prompt
    assert "EDITED-REPLY" in prompt and "REVIEWER-REASON" in prompt


async def test_audit_hook_sees_every_decision_and_no_email_text():
    entries: list[tuple[str, str, str, dict]] = []
    provider = ScriptedProvider(happy_replies())
    p = pipeline(provider, audit=lambda *entry: entries.append(entry))
    await p.triage(message(BILLING_BODY))

    assert [(actor, action) for _, actor, action, _ in entries] == [
        ("classifier", "classified"),
        ("router", "routed"),
        ("retriever", "retrieved"),
        ("drafter", "drafted"),
        ("critic", "critiqued"),
        ("pipeline", "finalized"),
    ]
    assert {email_id for email_id, *_ in entries} == {"e1"}
    details = {action: detail for _, _, action, detail in entries}
    assert details["classified"]["category"] == "billing"
    assert details["routed"]["route"] == "billing"
    assert details["retrieved"]["chunks"][0].keys() == {"id", "score"}
    assert details["drafted"] == {
        "revision": 0,
        "cited": ["billing#0"],
        "feedback_examples": 0,
    }
    assert details["critiqued"]["verdict"] == "approve"
    assert details["finalized"]["status"] == "queued"
    assert details["finalized"]["llm_calls"] == 3

    dumped = json.dumps([e[3] for e in entries]).lower()
    for secret in ("charged twice for my subscription", "ann", "example.com"):
        assert secret not in dumped


async def test_escalation_and_errors_are_audited():
    entries: list[tuple] = []
    provider = ScriptedProvider(
        happy_replies(
            classify=classification(flags=["legal_threat"]), draft=LLMError("down")
        )
    )
    await pipeline(provider, audit=lambda *e: entries.append(e)).triage(
        message(BILLING_BODY)
    )
    escalated = [e for e in entries if e[2] == "escalated"]
    assert escalated and escalated[0][1] == "escalation"
    assert "drafting failed" in escalated[0][3]["reasons"]

    entries.clear()
    failing = ScriptedProvider(happy_replies(classify=LLMError("down")))
    await pipeline(failing, audit=lambda *e: entries.append(e)).triage(
        message(BILLING_BODY)
    )
    assert entries[-1][2] == "finalized"
    assert entries[-1][3]["error_type"] == "classify/LLMError"


async def test_build_pipeline_writes_the_audit_log_to_the_store(store):
    p = build_pipeline(
        settings(),
        store=store,
        provider=ScriptedProvider(happy_replies()),
        retriever=FakeRetriever(),
    )
    await p.triage(message(BILLING_BODY))
    actions = [entry.action for entry in store.audit_log("e1")]
    assert actions[0] == "classified" and actions[-1] == "finalized"
    assert "critiqued" in actions


async def test_build_pipeline_with_the_heuristic_baseline():
    p = build_pipeline(settings(provider="heuristic"), retriever=FakeRetriever())
    assert isinstance(p.provider, HeuristicProvider)
    result = await p.triage(message(BILLING_BODY))
    assert result.status == "queued"
    assert result.classification is not None
    assert result.classification.category.value == "billing"
    assert result.input_tokens == 0


def _review(action: str, **kw: Any) -> Review:
    fields: dict[str, Any] = {
        "id": 7,
        "email_id": "e1",
        "action": action,
        "category": "billing",
        "subject": "Charged twice",
        "customer_text": f"{BILLING_BODY} Reach me at ann@example.com.",
        "draft_body": "draft",
        "final_body": "Hi Ann, duplicate charges are investigated within 3 business "
        "days. Call 212-555-0142 if needed.",
        "reason": "",
        "created_at": "2026-01-01T00:00:00+00:00",
    }
    fields.update(kw)
    return Review(**fields)


def test_learn_adds_a_redacted_feedback_chunk():
    retriever = FakeRetriever([])
    p = pipeline(ScriptedProvider({}), retriever=retriever)
    chunk = p.learn(_review("approve"))

    assert chunk is not None and retriever.chunks == [chunk]
    assert chunk.chunk_id == "feedback-7#0" and chunk.doc_id == "feedback-7"
    assert chunk.source == "feedback"
    assert "duplicate charges are investigated" in chunk.text
    assert "ann@example.com" not in chunk.text and "555-0142" not in chunk.text
    assert p.learn(_review("edit", id=8)) is not None
    assert len(retriever.chunks) == 2


def test_rejections_are_not_indexed():
    retriever = FakeRetriever([])
    p = pipeline(ScriptedProvider({}), retriever=retriever)
    assert p.learn(_review("reject")) is None
    assert p.learn(_review("edit", final_body="  ")) is None
    assert retriever.chunks == []


def test_feedback_chunk_is_valid_for_any_review():
    chunk = feedback_chunk(_review("approve", subject="", customer_text=""))
    assert chunk.title == "Reviewed reply: (no subject)"


async def test_the_callers_message_is_not_mutated():
    m = message(BILLING_BODY, clean=False)
    history: list[EmailMessage] = [message("earlier", id="e0", clean=False)]
    await pipeline(ScriptedProvider(happy_replies())).triage(m, history)
    assert m.clean_body == "" and history[0].clean_body == ""
    assert m.sender == CUSTOMER
