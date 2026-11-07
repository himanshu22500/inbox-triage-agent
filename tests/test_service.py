"""The FastAPI service and review UI: offline, with a fake pipeline and tmp SQLite."""

from __future__ import annotations

import hashlib
import logging
import time
from datetime import UTC, datetime

import pytest
from fastapi.testclient import TestClient

from inbox_triage.config import Settings
from inbox_triage.models import (
    Citation,
    Classification,
    CriticReport,
    Draft,
    EmailMessage,
    KBChunk,
    RetrievedChunk,
    RoutingDecision,
    StepMetric,
    TriageResult,
)
from inbox_triage.queue import JobQueue, Worker, triage_handler
from inbox_triage.service import create_app
from inbox_triage.service.app import STATIC_DIR, actor_for_key
from inbox_triage.store import Review, Store

SECRET_BODY = "my card ends 4242 and my code is swordfish"

EMAILS = [
    EmailMessage(
        id="e1",
        thread_id="t1",
        sender="Ann Lee <ann@example.com>",
        subject="Refund for order 1001",
        date=datetime(2026, 1, 1, 9, tzinfo=UTC),
        body=f"I want a refund. {SECRET_BODY}\n-- \nAnn",
        clean_body=f"I want a refund. {SECRET_BODY}",
    ),
    EmailMessage(
        id="e2",
        thread_id="t1",
        sender="Ann Lee <ann@example.com>",
        subject="Re: Refund for order 1001",
        date=datetime(2026, 1, 2, 9, tzinfo=UTC),
        body="Any update?\n> I want a refund.",
        clean_body="Any update?",
    ),
    EmailMessage(
        id="e3",
        thread_id="t2",
        sender="promo@spam.example",
        subject="You won",
        date=datetime(2026, 1, 3, 9, tzinfo=UTC),
        body="Click here",
        clean_body="Click here",
    ),
    EmailMessage(
        id="e4",
        thread_id="t3",
        sender="Bo <bo@example.com>",
        subject="Thermostat offline",
        date=datetime(2026, 1, 4, 9, tzinfo=UTC),
        body="It won't connect.",
        clean_body="It won't connect.",
    ),
]

CHUNK = KBChunk(
    chunk_id="refund-policy#2",
    doc_id="refund-policy",
    title="Refund policy: eligibility",
    source="policy",
    text="Refunds are available within 30 days of delivery.",
)


def _result(
    email_id: str,
    *,
    status: str = "queued",
    route: str = "billing",
    category: str = "refund",
    intent: str = "request_refund",
    latency: float = 100.0,
    llm_calls: int = 3,
    tokens: tuple[int, int] = (100, 50),
    draft: bool = True,
) -> TriageResult:
    return TriageResult(
        email_id=email_id,
        classification=Classification(
            intent=intent,
            category=category,
            priority="high",
            sentiment="negative",
            summary="Wants a refund.",
            confidence=0.9,
        ),
        routing=RoutingDecision(
            route=route, escalate=status == "escalated", draft_reply=draft
        ),
        retrieved=[RetrievedChunk(chunk=CHUNK, score=0.03, bm25_rank=1, dense_rank=2)],
        draft=(
            Draft(
                subject="Re: Refund",
                body="You can get a refund within 30 days [refund-policy#2].",
                citations=[
                    Citation(chunk_id="refund-policy#2", quote="within 30 days")
                ],
            )
            if draft
            else None
        ),
        critic=CriticReport(
            verdict="approve",
            grounded=True,
            pii_leak=False,
            tone_ok=True,
            policy_ok=True,
        ),
        status=status,
        steps=[
            StepMetric(step="classify", latency_ms=latency * 0.25, llm_calls=1),
            StepMetric(
                step="draft", latency_ms=latency * 0.75, llm_calls=llm_calls - 1
            ),
        ],
        latency_ms=latency,
        llm_calls=llm_calls,
        input_tokens=tokens[0],
        output_tokens=tokens[1],
    )


def _spam(email_id: str) -> TriageResult:
    return _result(
        email_id,
        status="spam",
        route="spam",
        category="spam",
        intent="spam",
        draft=False,
    )


class FakeRetriever:
    def __init__(self, chunks: list[KBChunk]) -> None:
        self.chunks = {c.chunk_id: c for c in chunks}

    def get(self, chunk_id: str) -> KBChunk | None:
        return self.chunks.get(chunk_id)

    def __len__(self) -> int:
        return len(self.chunks)


class FakePipeline:
    """Canned results; records what it was asked. Never calls a model."""

    def __init__(
        self,
        results: dict[str, TriageResult] | None = None,
        *,
        store: Store | None = None,
        fail: bool = False,
        learn_fails: bool = False,
        chunks: list[KBChunk] | None = None,
    ) -> None:
        self.retriever = FakeRetriever([CHUNK] if chunks is None else chunks)
        self.results = results or {}
        self.store = store  # like the real pipeline in queue mode: saves its result
        self.fail = fail
        self.learn_fails = learn_fails
        self.calls: list[tuple[str, list[str]]] = []
        self.learned: list[Review] = []

    async def triage(
        self, message: EmailMessage, history: list[EmailMessage] | None = None
    ) -> TriageResult:
        self.calls.append((message.id, [m.id for m in history or []]))
        if self.fail:
            raise RuntimeError(f"model choked on: {message.body}")
        result = self.results.get(message.id) or _result(message.id)
        if self.store is not None:
            self.store.save_triage(result)
        return result

    def learn(self, review: Review) -> None:
        if self.learn_fails:
            raise RuntimeError("index is read-only")
        self.learned.append(review)


class FakeWorker:
    def __init__(self) -> None:
        self.events: list[str] = []

    async def start(self) -> None:
        self.events.append("start")

    async def stop(self, timeout: float = 30.0) -> None:
        self.events.append("stop")


def _settings(**overrides) -> Settings:
    return Settings(_env_file=None, **overrides)


@pytest.fixture
def store(tmp_path) -> Store:
    s = Store(tmp_path / "t.db")
    s.add_emails(EMAILS, source="test")
    return s


@pytest.fixture
def pipeline() -> FakePipeline:
    return FakePipeline({"e3": _spam("e3")})


@pytest.fixture
def client(store, pipeline) -> TestClient:
    return TestClient(create_app(store, pipeline, _settings()))


def _ids(rows: list[dict]) -> list[str]:
    return [r["id"] for r in rows]


# --------------------------------------------------------------------------- #
# UI, liveness, readiness
# --------------------------------------------------------------------------- #


def test_ui_and_static_assets_are_served(client):
    page = client.get("/")
    assert page.status_code == 200
    assert page.headers["content-type"].startswith("text/html")
    assert "<title>Inbox Triage</title>" in page.text
    assert "/static/app.js" in page.text and "/static/style.css" in page.text

    js = client.get("/static/app.js")
    assert js.status_code == 200 and "javascript" in js.headers["content-type"]
    css = client.get("/static/style.css")
    assert css.status_code == 200 and css.headers["content-type"].startswith("text/css")
    assert "prefers-color-scheme: dark" in css.text
    assert client.get("/static/missing.js").status_code == 404


def test_ui_never_renders_text_as_html_and_names_no_company():
    js = (STATIC_DIR / "app.js").read_text()
    for sink in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write"):
        assert sink not in js, f"app.js must not use {sink}"
    for name in ("index.html", "app.js", "style.css"):
        text = (STATIC_DIR / name).read_text().lower()
        assert "hearthly" not in text
        assert "//cdn" not in text and "https://" not in text  # works offline


def test_healthz_is_cheap_liveness(client):
    assert client.get("/healthz").json() == {"ok": True}


def test_readyz_checks_db_pipeline_and_knowledge_base(store):
    ready = TestClient(create_app(store, FakePipeline(), _settings())).get("/readyz")
    assert ready.status_code == 200
    assert ready.json() == {
        "ready": True,
        "checks": {"database": True, "pipeline": True, "knowledge_base": True},
        "failing": [],
    }

    no_pipeline = TestClient(create_app(store, None, _settings())).get("/readyz")
    assert no_pipeline.status_code == 503
    assert no_pipeline.json()["failing"] == ["pipeline", "knowledge_base"]

    empty_kb = TestClient(create_app(store, FakePipeline(chunks=[]), _settings()))
    assert empty_kb.get("/readyz").json()["failing"] == ["knowledge_base"]


def test_readyz_reports_a_broken_database(store, monkeypatch):
    def broken() -> int:
        raise OSError("disk gone")

    monkeypatch.setattr(store, "count_emails", broken)
    response = TestClient(create_app(store, FakePipeline(), _settings())).get("/readyz")
    assert response.status_code == 503
    assert response.json()["checks"]["database"] is False


# --------------------------------------------------------------------------- #
# Emails
# --------------------------------------------------------------------------- #


def test_list_emails_newest_first_with_status_filters(client):
    rows = client.get("/api/emails").json()
    assert _ids(rows) == ["e4", "e3", "e2", "e1"]
    assert {r["status"] for r in rows} == {"new"}

    client.post("/api/emails/e1/triage")
    client.post("/api/emails/e3/triage")
    assert _ids(client.get("/api/emails", params={"status": "new"}).json()) == [
        "e4",
        "e2",
    ]
    queued = client.get("/api/emails", params={"status": "queued"}).json()
    assert _ids(queued) == ["e1"]
    assert queued[0]["route"] == "billing" and queued[0]["priority"] == "high"
    both = client.get("/api/emails", params={"status": "queued,spam"}).json()
    assert _ids(both) == ["e3", "e1"]
    assert client.get("/api/emails", params={"status": "approved"}).json() == []


def test_email_detail_has_thread_triage_and_reviews(client):
    detail = client.get("/api/emails/e2").json()
    assert detail["email"]["subject"] == "Re: Refund for order 1001"
    assert [m["id"] for m in detail["thread"]] == ["e1"]  # the others, not itself
    assert detail["triage"] is None and detail["reviews"] == []
    assert client.get("/api/emails/e4").json()["thread"] == []

    client.post("/api/emails/e2/triage")
    client.post("/api/emails/e2/review", json={"action": "approve"})
    detail = client.get("/api/emails/e2").json()
    assert detail["triage"]["status"] == "approved"
    assert detail["triage"]["draft"]["citations"][0]["chunk_id"] == "refund-policy#2"
    assert [r["action"] for r in detail["reviews"]] == ["approve"]


def test_unknown_ids_are_404(client):
    assert client.get("/api/emails/nope").status_code == 404
    assert client.get("/api/emails/nope/audit").status_code == 404
    assert client.post("/api/emails/nope/triage").status_code == 404
    review = client.post("/api/emails/nope/review", json={"action": "approve"})
    assert review.status_code == 404
    assert client.get("/api/chunks/nope").status_code == 404


# --------------------------------------------------------------------------- #
# Triage (inline)
# --------------------------------------------------------------------------- #


def test_triage_saves_result_and_passes_only_earlier_history(client, store, pipeline):
    response = client.post("/api/emails/e2/triage")
    assert response.status_code == 200
    assert response.json()["status"] == "queued"
    assert response.json()["email_id"] == "e2"
    assert store.get_triage("e2").status == "queued"

    client.post("/api/emails/e1/triage")
    assert pipeline.calls == [("e2", ["e1"]), ("e1", [])]


def test_triage_without_pipeline_or_queue_is_503(store):
    client = TestClient(create_app(store, None, _settings()))
    assert client.post("/api/emails/e1/triage").status_code == 503
    assert client.post("/api/triage/pending").status_code == 503
    assert client.get("/api/jobs/stats").status_code == 503
    assert client.get("/api/dead-letters").status_code == 503
    assert client.get("/api/chunks/refund-policy%232").status_code == 404
    assert client.get("/api/emails").status_code == 200  # the rest still works


def test_review_works_without_a_pipeline(store):
    store.save_triage(_result("e1"))
    client = TestClient(create_app(store, None, _settings()))
    response = client.post("/api/emails/e1/review", json={"action": "approve"})
    assert response.status_code == 200
    assert store.get_triage("e1").status == "approved"


def test_pipeline_crash_is_saved_as_error_without_echoing_the_email(store, caplog):
    client = TestClient(create_app(store, FakePipeline(fail=True), _settings()))
    with caplog.at_level(logging.DEBUG):
        response = client.post("/api/emails/e1/triage")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "error"
    assert "RuntimeError" in body["error"]
    assert SECRET_BODY not in response.text
    assert SECRET_BODY not in caplog.text
    assert store.get_triage("e1").status == "error"


def test_triage_pending_inline_oldest_first_up_to_limit(client, pipeline):
    first = client.post("/api/triage/pending", params={"limit": 2})
    assert first.status_code == 200
    assert first.json() == {
        "triaged": 2,
        "queued": 0,
        "results": [
            {"id": "e1", "status": "queued", "job_id": None},
            {"id": "e2", "status": "queued", "job_id": None},
        ],
    }
    second = client.post("/api/triage/pending").json()
    assert second["triaged"] == 2
    assert [(r["id"], r["status"]) for r in second["results"]] == [
        ("e3", "spam"),
        ("e4", "queued"),
    ]
    assert client.post("/api/triage/pending").json()["triaged"] == 0
    assert [c[0] for c in pipeline.calls] == ["e1", "e2", "e3", "e4"]


def test_validation_errors_do_not_echo_input(client):
    response = client.post("/api/triage/pending", params={"limit": 0})
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert detail and set(detail[0]) == {"loc", "msg", "type"}

    response = client.post("/api/emails/e1/review", json={"body": ["x" * 50]})
    assert response.status_code == 422
    assert "xxxxx" not in response.text


# --------------------------------------------------------------------------- #
# Review and the feedback loop
# --------------------------------------------------------------------------- #


def test_approve_records_review_learns_and_leaves_the_queue(client, store, pipeline):
    client.post("/api/emails/e1/triage")
    assert _ids(client.get("/api/queue").json()) == ["e1"]

    response = client.post("/api/emails/e1/review", json={"action": "approve"})
    assert response.status_code == 200
    review = response.json()
    assert review["action"] == "approve"
    assert review["final_body"] == review["draft_body"] != ""
    assert [r.id for r in pipeline.learned] == [review["id"]]
    assert client.get("/api/queue").json() == []
    assert store.get_triage("e1").status == "approved"

    audit = client.get("/api/emails/e1/audit").json()
    approved = [e for e in audit if e["action"] == "approved"]
    assert approved and approved[0]["actor"] == "human:local"  # auth is off


def test_edit_needs_a_body_then_learns_the_edit(client, store, pipeline):
    client.post("/api/emails/e1/triage")
    for bad in ({"action": "edit"}, {"action": "edit", "body": "   "}):
        response = client.post("/api/emails/e1/review", json=bad)
        assert response.status_code == 400
    assert pipeline.learned == [] and store.get_triage("e1").status == "queued"

    response = client.post(
        "/api/emails/e1/review", json={"action": "edit", "body": "Edited reply."}
    )
    assert response.status_code == 200
    assert response.json()["final_body"] == "Edited reply."
    assert [r.action for r in pipeline.learned] == ["edit"]
    assert store.get_triage("e1").status == "edited"


def test_reject_keeps_the_reason_as_feedback_but_does_not_learn(
    client, store, pipeline
):
    client.post("/api/emails/e1/triage")
    client.post("/api/emails/e4/triage")
    response = client.post(
        "/api/emails/e1/review",
        json={"action": "reject", "reason": "  Wrong refund window  "},
    )
    assert response.status_code == 200
    assert response.json()["reason"] == "Wrong refund window"
    assert pipeline.learned == []
    assert store.get_triage("e1").status == "rejected"
    assert [r.reason for r in store.feedback_examples()] == ["Wrong refund window"]
    assert _ids(client.get("/api/queue").json()) == ["e4"]


def test_review_validation(client):
    client.post("/api/emails/e3/triage")  # spam: no draft
    assert (
        client.post("/api/emails/e3/review", json={"action": "ship"}).status_code == 400
    )
    assert client.post("/api/emails/e3/review", json={}).status_code == 400
    assert (
        client.post("/api/emails/e3/review", json={"action": "approve"}).status_code
        == 400
    )
    untriaged = client.post("/api/emails/e4/review", json={"action": "approve"})
    assert untriaged.status_code == 404
    reject = client.post("/api/emails/e3/review", json={"action": "reject"})
    assert reject.status_code == 200


def test_a_failing_learn_does_not_lose_the_review(store):
    client = TestClient(create_app(store, FakePipeline(learn_fails=True), _settings()))
    client.post("/api/emails/e1/triage")
    response = client.post("/api/emails/e1/review", json={"action": "approve"})
    assert response.status_code == 200
    assert [r.action for r in store.reviews("e1")] == ["approve"]


def test_logs_never_contain_email_bodies(client, caplog):
    with caplog.at_level(logging.DEBUG):
        client.post("/api/emails/e1/triage")
        client.post(
            "/api/emails/e1/review", json={"action": "edit", "body": "New text"}
        )
        client.get("/api/emails/e1")
    assert SECRET_BODY not in caplog.text
    assert "New text" not in caplog.text


# --------------------------------------------------------------------------- #
# Stats and sources
# --------------------------------------------------------------------------- #


def test_stats_without_triage(client):
    stats = client.get("/api/stats").json()
    assert stats["emails"] == 4 and stats["triaged"] == 0
    assert stats["latency_ms_mean"] is None and stats["llm_calls_mean"] is None
    assert stats["capabilities"] == {"pipeline": True, "queue": False}
    assert stats["jobs"] is None


def test_stats_averages_over_triaged_emails(store):
    pipeline = FakePipeline(
        {
            "e1": _result("e1", latency=100, llm_calls=2, tokens=(100, 50)),
            "e2": _result(
                "e2",
                status="escalated",
                route="human_review",
                latency=200,
                llm_calls=3,
                tokens=(200, 100),
            ),
            "e3": _spam("e3").model_copy(
                update={
                    "latency_ms": 600.0,
                    "llm_calls": 4,
                    "input_tokens": 300,
                    "output_tokens": 150,
                }
            ),
        }
    )
    client = TestClient(create_app(store, pipeline, _settings()))
    for email_id in ("e1", "e2", "e3"):
        client.post(f"/api/emails/{email_id}/triage")
    client.post("/api/emails/e1/review", json={"action": "approve"})

    stats = client.get("/api/stats").json()
    assert stats["emails"] == 4 and stats["triaged"] == 3
    assert stats["by_status"] == {"approved": 1, "escalated": 1, "spam": 1}
    assert stats["latency_ms_mean"] == 300.0
    assert stats["latency_ms_median"] == 200.0
    assert stats["llm_calls_mean"] == 3.0
    assert stats["tokens_mean"] == 300.0
    assert stats["by_route"] == {"billing": 1, "human_review": 1, "spam": 1}
    assert stats["by_category"] == {"refund": 2, "spam": 1}
    assert stats["reviews"] == {"approve": 1}
    # e3's steps came from the default (latency 100) before the copy; e1, e2 scale.
    assert set(stats["step_latency_ms_mean"]) == {"classify", "draft"}


def test_chunk_lookup_by_citation_id(client):
    response = client.get("/api/chunks/refund-policy%232")
    assert response.status_code == 200
    assert response.json()["title"] == "Refund policy: eligibility"


# --------------------------------------------------------------------------- #
# Auth and CORS
# --------------------------------------------------------------------------- #


def test_api_keys_guard_every_api_route_but_not_the_open_ones(store):
    client = TestClient(
        create_app(store, FakePipeline(), _settings(api_keys="key-one, key-two"))
    )
    missing = client.get("/api/emails")
    assert missing.status_code == 401
    assert missing.headers["www-authenticate"] == "Bearer"
    assert client.get("/api/emails", headers={"X-API-Key": "nope"}).status_code == 401
    assert (
        client.get("/api/stats", headers={"Authorization": "Basic key-one"}).status_code
        == 401
    )
    assert client.post("/api/emails/e1/triage").status_code == 401

    assert (
        client.get("/api/emails", headers={"X-API-Key": "key-one"}).status_code == 200
    )
    bearer = {"Authorization": "Bearer key-two"}
    assert client.get("/api/emails", headers=bearer).status_code == 200

    for path in ("/", "/static/app.js", "/static/style.css", "/healthz", "/readyz"):
        assert client.get(path).status_code == 200, path


def test_reviewer_identity_is_a_hash_of_the_key_never_the_key(store):
    key = "s3cret-reviewer-key"
    client = TestClient(create_app(store, FakePipeline(), _settings(api_keys=key)))
    headers = {"X-API-Key": key}
    client.post("/api/emails/e1/triage", headers=headers)
    client.post("/api/emails/e1/review", json={"action": "approve"}, headers=headers)

    expected = "human:" + hashlib.sha256(key.encode()).hexdigest()[:8]
    assert actor_for_key(key) == expected
    audit = client.get("/api/emails/e1/audit", headers=headers)
    assert audit.status_code == 200
    actors = {e["actor"] for e in audit.json()}
    assert expected in actors
    assert key not in audit.text


def test_cors_is_off_unless_origins_are_configured(store):
    preflight = {
        "Origin": "https://review.example",
        "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "x-api-key, content-type",
    }
    closed = TestClient(create_app(store, None, _settings()))
    response = closed.options("/api/emails", headers=preflight)
    assert "access-control-allow-origin" not in response.headers

    open_ = TestClient(
        create_app(
            store,
            None,
            _settings(cors_origins="https://review.example", api_keys="k"),
        )
    )
    response = open_.options("/api/emails", headers=preflight)
    assert response.status_code == 200  # preflight is not blocked by auth
    assert response.headers["access-control-allow-origin"] == "https://review.example"
    assert "x-api-key" in response.headers["access-control-allow-headers"].lower()
    other = open_.options(
        "/api/emails", headers={**preflight, "Origin": "https://evil.example"}
    )
    assert "access-control-allow-origin" not in other.headers


# --------------------------------------------------------------------------- #
# Durable queue, dead letters, worker lifecycle
# --------------------------------------------------------------------------- #


@pytest.fixture
def queue(tmp_path) -> JobQueue:
    return JobQueue(tmp_path / "q.db", max_attempts=2)


def test_triage_is_enqueued_when_a_queue_exists(store, pipeline, queue):
    client = TestClient(create_app(store, pipeline, _settings(), queue=queue))
    response = client.post("/api/emails/e1/triage")
    assert response.status_code == 202
    job = response.json()
    assert job["email_id"] == "e1" and job["status"] == "pending"
    assert pipeline.calls == []  # the worker does the work

    again = client.post("/api/emails/e1/triage").json()
    assert again["id"] == job["id"]  # idempotent while untriaged
    assert client.get(f"/api/jobs/{job['id']}").json()["status"] == "pending"
    assert client.get("/api/jobs/stats").json()["pending"] == 1
    assert client.get("/api/jobs/999").status_code == 404
    assert client.get("/api/stats").json()["jobs"]["pending"] == 1

    audit = client.get("/api/emails/e1/audit").json()
    requested = [e for e in audit if e["action"] == "triage_requested"]
    assert requested[0]["detail"]["mode"] == "queued"
    assert requested[0]["actor"] == "human:local"


def test_wait_runs_inline_even_with_a_queue(store, pipeline, queue):
    client = TestClient(create_app(store, pipeline, _settings(), queue=queue))
    response = client.post("/api/emails/e1/triage", params={"wait": "true"})
    assert response.status_code == 200 and response.json()["status"] == "queued"
    assert pipeline.calls == [("e1", [])]
    assert queue.stats()["pending"] == 0


def test_retriage_of_a_triaged_email_forces_a_fresh_job(store, queue):
    store.save_triage(_result("e1"))
    client = TestClient(create_app(store, None, _settings(), queue=queue))
    first = client.post("/api/emails/e1/triage").json()
    second = client.post("/api/emails/e1/triage").json()
    assert first["id"] != second["id"]


def test_pending_enqueues_every_new_email(store, pipeline, queue):
    store.save_triage(_result("e2"))
    client = TestClient(create_app(store, pipeline, _settings(), queue=queue))
    response = client.post("/api/triage/pending", params={"limit": 1})
    assert response.status_code == 202
    body = response.json()
    assert body["queued"] == 3 and body["triaged"] == 0  # limit is inline-only
    assert [r["id"] for r in body["results"]] == ["e1", "e3", "e4"]
    assert all(r["job_id"] and r["status"] == "pending" for r in body["results"])
    assert pipeline.calls == []
    assert queue.stats()["pending"] == 3


def test_a_full_queue_answers_429_with_retry_after(store, tmp_path):
    small = JobQueue(tmp_path / "small.db", max_pending=1)
    client = TestClient(create_app(store, None, _settings(), queue=small))
    assert client.post("/api/emails/e1/triage").status_code == 202
    full = client.post("/api/emails/e2/triage")
    assert full.status_code == 429
    assert int(full.headers["retry-after"]) > 0
    pending = client.post("/api/triage/pending")
    assert pending.status_code == 429 and "retry-after" in pending.headers


def test_dead_letters_can_be_listed_and_requeued(store, queue):
    client = TestClient(create_app(store, None, _settings(), queue=queue))
    job_id = client.post("/api/emails/e1/triage").json()["id"]
    claimed = queue.claim("test")
    assert claimed is not None and claimed.id == job_id

    assert client.post(f"/api/dead-letters/{job_id}/requeue").status_code == 409
    queue.fail(job_id, "RuntimeError: provider timeout", permanent=True)

    dead = client.get("/api/dead-letters").json()
    assert [j["id"] for j in dead] == [job_id]
    assert dead[0]["last_error"] == "RuntimeError: provider timeout"

    requeued = client.post(f"/api/dead-letters/{job_id}/requeue")
    assert requeued.status_code == 200 and requeued.json()["status"] == "pending"
    assert client.get("/api/dead-letters").json() == []
    assert client.post(f"/api/dead-letters/{job_id}/requeue").status_code == 409
    assert client.post("/api/dead-letters/999/requeue").status_code == 404
    actions = [e["action"] for e in client.get("/api/emails/e1/audit").json()]
    assert "requeue" in actions


def test_lifespan_starts_and_drains_the_worker(store, queue):
    worker = FakeWorker()
    app = create_app(store, None, _settings(), queue=queue, worker=worker)
    with TestClient(app) as client:
        assert worker.events == ["start"]
        assert client.get("/healthz").status_code == 200
    assert worker.events == ["start", "stop"]


def test_queued_triage_end_to_end_with_a_real_worker(store, queue):
    pipeline = FakePipeline(store=store)
    worker = Worker(
        queue, triage_handler(store, pipeline), concurrency=1, poll_interval=0.01
    )
    app = create_app(store, pipeline, _settings(), queue=queue, worker=worker)
    with TestClient(app) as client:
        job_id = client.post("/api/emails/e2/triage").json()["id"]
        deadline = time.monotonic() + 5
        status = "pending"
        while status != "done" and time.monotonic() < deadline:
            time.sleep(0.02)
            status = client.get(f"/api/jobs/{job_id}").json()["status"]
        assert status == "done"
        detail = client.get("/api/emails/e2").json()
        assert detail["triage"]["status"] == "queued"
    assert pipeline.calls == [("e2", ["e1"])]
