from datetime import UTC, datetime

import pytest

from inbox_triage.models import (
    Classification,
    Draft,
    EmailMessage,
    RoutingDecision,
    TriageResult,
)
from inbox_triage.store import Store


def _email(i: int, thread: str = "t1") -> EmailMessage:
    return EmailMessage(
        id=f"e{i}",
        thread_id=thread,
        sender="Ann <ann@example.com>",
        subject=f"Subject {i}",
        date=datetime(2026, 1, i, tzinfo=UTC),
        body=f"body {i}",
        clean_body=f"body {i}",
    )


def _result(email_id: str) -> TriageResult:
    return TriageResult(
        email_id=email_id,
        classification=Classification(
            intent="request_refund",
            category="refund",
            priority="normal",
            sentiment="negative",
            summary="wants a refund",
        ),
        routing=RoutingDecision(route="billing", escalate=False),
        draft=Draft(subject="Re: refund", body="Hello, ..."),
        status="queued",
    )


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "t.db")


def test_emails_round_trip_and_threads(store):
    store.add_emails([_email(2), _email(1), _email(3, thread="t2")], source="test")
    assert store.get_email("e1").subject == "Subject 1"
    assert [m.id for m in store.thread("t1")] == ["e1", "e2"]
    assert [s.id for s in store.list_emails()] == ["e3", "e2", "e1"]
    assert all(s.status == "new" for s in store.list_emails())


def test_triage_and_review_queue(store):
    store.add_emails([_email(1), _email(2)])
    store.save_triage(_result("e1"))
    assert store.get_triage("e1").routing.route == "billing"
    assert [s.id for s in store.review_queue()] == ["e1"]
    assert [s.id for s in store.list_emails(status="new")] == ["e2"]


def test_edits_and_rejections_become_feedback(store):
    store.add_emails([_email(1), _email(2), _email(3)])
    for i in (1, 2, 3):
        store.save_triage(_result(f"e{i}"))
    store.record_review("e1", "approve")
    store.record_review("e2", "edit", final_body="Better reply", reason="too vague")
    store.record_review("e3", "reject", reason="promised a refund outside policy")
    assert store.get_triage("e1").status == "approved"
    assert store.get_triage("e2").status == "edited"
    examples = store.feedback_examples("refund")
    assert [r.action for r in examples] == ["reject", "edit"]
    assert examples[1].final_body == "Better reply"
    assert store.review_queue() == []


def test_review_validation(store):
    store.add_emails([_email(1)])
    store.save_triage(_result("e1"))
    with pytest.raises(ValueError):
        store.record_review("e1", "edit", final_body=" ")
    with pytest.raises(ValueError):
        store.record_review("e1", "delete")
    with pytest.raises(KeyError):
        store.record_review("missing", "approve")


def test_reviews_and_decisions_are_audited(store):
    store.add_emails([_email(1)])
    store.save_triage(_result("e1"))
    store.audit("e1", "classifier", "classified", {"category": "refund"})
    store.record_review("e1", "edit", final_body="New text", actor="human:abc123")
    log = store.audit_log("e1")
    assert [(e.actor, e.action) for e in log] == [
        ("classifier", "classified"),
        ("human:abc123", "edited"),
    ]
    assert log[1].detail["edited"] is True
    # The audit trail never stores the reply text itself.
    assert "New text" not in str(log[1].detail)
