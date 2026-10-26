"""SQLite persistence: emails, triage results, the review queue, and feedback.

One small file, plain ``sqlite3``, a fresh connection per operation (safe from
FastAPI's thread pool). Reviews double as the feedback store: an *edit* or a
*reject* becomes an example the drafter sees for similar emails later.

Schema changes only ever add tables or columns (``CREATE ... IF NOT EXISTS``),
so old and new code can share a database file.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel

from inbox_triage.models import EmailMessage, TriageResult

SCHEMA = """
CREATE TABLE IF NOT EXISTS emails (
    id          TEXT PRIMARY KEY,
    thread_id   TEXT NOT NULL DEFAULT '',
    source      TEXT NOT NULL DEFAULT '',
    sender      TEXT NOT NULL DEFAULT '',
    subject     TEXT NOT NULL DEFAULT '',
    date        TEXT,
    data        TEXT NOT NULL,          -- EmailMessage JSON
    created_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS emails_thread ON emails(thread_id);

CREATE TABLE IF NOT EXISTS triage (
    email_id    TEXT PRIMARY KEY REFERENCES emails(id),
    status      TEXT NOT NULL,          -- queued | escalated | spam | error |
                                        -- approved | edited | rejected
    route       TEXT NOT NULL DEFAULT '',
    category    TEXT NOT NULL DEFAULT '',
    priority    TEXT NOT NULL DEFAULT '',
    data        TEXT NOT NULL,          -- TriageResult JSON
    updated_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS reviews (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    email_id    TEXT NOT NULL REFERENCES emails(id),
    action      TEXT NOT NULL,          -- approve | edit | reject
    category    TEXT NOT NULL DEFAULT '',
    subject     TEXT NOT NULL DEFAULT '',
    customer_text TEXT NOT NULL DEFAULT '',
    draft_body  TEXT NOT NULL DEFAULT '',
    final_body  TEXT NOT NULL DEFAULT '',
    reason      TEXT NOT NULL DEFAULT '',
    created_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS reviews_category ON reviews(category, action);

-- Append-only record of every agent decision and every human review.
-- `detail` holds labels, ids, scores and verdicts: never email text.
CREATE TABLE IF NOT EXISTS audit_log (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    ts          TEXT NOT NULL,
    email_id    TEXT NOT NULL,
    actor       TEXT NOT NULL,          -- agent name, "pipeline", "worker", "human:<id>"
    action      TEXT NOT NULL,
    detail      TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS audit_email ON audit_log(email_id, id);
"""

REVIEW_ACTIONS = ("approve", "edit", "reject")
_STATUS_AFTER = {"approve": "approved", "edit": "edited", "reject": "rejected"}


class Review(BaseModel):
    id: int
    email_id: str
    action: str
    category: str
    subject: str
    customer_text: str
    draft_body: str
    final_body: str
    reason: str
    created_at: str


class AuditEntry(BaseModel):
    id: int
    ts: str
    email_id: str
    actor: str
    action: str
    detail: dict


class EmailSummary(BaseModel):
    id: str
    thread_id: str
    sender: str
    subject: str
    date: str | None
    status: str  # "new" when not triaged yet
    route: str
    category: str
    priority: str


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class Store:
    def __init__(self, path: str | Path) -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as conn:
            if self.path != ":memory:":
                # WAL: the API and the queue workers read while one writes.
                conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript(SCHEMA)

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 30000")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    # -- emails ------------------------------------------------------------- #

    def add_emails(self, messages: list[EmailMessage], *, source: str = "") -> int:
        """Insert or replace messages; returns how many were written."""
        rows = [
            (
                m.id,
                m.thread_id,
                source,
                m.sender,
                m.subject,
                m.date.isoformat() if m.date else None,
                m.model_dump_json(),
                _now(),
            )
            for m in messages
        ]
        with self._conn() as conn:
            conn.executemany(
                "INSERT OR REPLACE INTO emails "
                "(id, thread_id, source, sender, subject, date, data, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                rows,
            )
        return len(rows)

    def get_email(self, email_id: str) -> EmailMessage | None:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT data FROM emails WHERE id = ?", (email_id,)
            ).fetchone()
        return EmailMessage.model_validate_json(row["data"]) if row else None

    def thread(self, thread_id: str) -> list[EmailMessage]:
        """Every stored message of a thread, oldest first."""
        if not thread_id:
            return []
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT data FROM emails WHERE thread_id = ? ORDER BY date, id",
                (thread_id,),
            ).fetchall()
        return [EmailMessage.model_validate_json(r["data"]) for r in rows]

    def list_emails(
        self, *, status: str | None = None, limit: int = 200, offset: int = 0
    ) -> list[EmailSummary]:
        """Newest first. ``status``: a triage status, or "new" for untriaged."""
        sql = (
            "SELECT e.id, e.thread_id, e.sender, e.subject, e.date, "
            "COALESCE(t.status, 'new') AS status, COALESCE(t.route, '') AS route, "
            "COALESCE(t.category, '') AS category, COALESCE(t.priority, '') AS priority "
            "FROM emails e LEFT JOIN triage t ON t.email_id = e.id"
        )
        params: list = []
        if status:
            sql += " WHERE COALESCE(t.status, 'new') = ?"
            params.append(status)
        sql += " ORDER BY e.date DESC, e.id DESC LIMIT ? OFFSET ?"
        params += [limit, offset]
        with self._conn() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [EmailSummary(**dict(r)) for r in rows]

    def count_emails(self) -> int:
        with self._conn() as conn:
            return conn.execute("SELECT COUNT(*) FROM emails").fetchone()[0]

    # -- triage ------------------------------------------------------------- #

    def save_triage(self, result: TriageResult) -> None:
        c = result.classification
        with self._conn() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO triage "
                "(email_id, status, route, category, priority, data, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    result.email_id,
                    result.status,
                    result.routing.route.value if result.routing else "",
                    c.category.value if c else "",
                    c.priority.value if c else "",
                    result.model_dump_json(),
                    _now(),
                ),
            )

    def get_triage(self, email_id: str) -> TriageResult | None:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT data, status FROM triage WHERE email_id = ?", (email_id,)
            ).fetchone()
        if not row:
            return None
        result = TriageResult.model_validate_json(row["data"])
        result.status = row["status"]
        return result

    def review_queue(self) -> list[EmailSummary]:
        """Triaged emails waiting for a human: queued or escalated."""
        return [
            s
            for s in self.list_emails(limit=10_000)
            if s.status in ("queued", "escalated")
        ]

    # -- reviews / feedback ------------------------------------------------- #

    def record_review(
        self,
        email_id: str,
        action: str,
        *,
        final_body: str = "",
        reason: str = "",
        actor: str = "human",
    ) -> Review:
        """Approve, edit or reject a draft. Edits and rejections become feedback."""
        if action not in REVIEW_ACTIONS:
            raise ValueError(f"action must be one of {REVIEW_ACTIONS}")
        result = self.get_triage(email_id)
        email = self.get_email(email_id)
        if result is None or email is None:
            raise KeyError(email_id)
        draft_body = result.draft.body if result.draft else ""
        if action == "approve":
            final_body = draft_body
        elif action == "edit" and not final_body.strip():
            raise ValueError("an edit needs the edited body")
        category = result.classification.category.value if result.classification else ""
        now = _now()
        with self._conn() as conn:
            cur = conn.execute(
                "INSERT INTO reviews (email_id, action, category, subject, customer_text, "
                "draft_body, final_body, reason, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    email_id,
                    action,
                    category,
                    email.subject,
                    email.clean_body or email.body,
                    draft_body,
                    final_body,
                    reason,
                    now,
                ),
            )
            review_id = cur.lastrowid
            conn.execute(
                "UPDATE triage SET status = ?, updated_at = ? WHERE email_id = ?",
                (_STATUS_AFTER[action], now, email_id),
            )
            self._audit(
                conn,
                email_id,
                actor,
                _STATUS_AFTER[action],
                {
                    "review_id": review_id,
                    "edited": action == "edit" and final_body != draft_body,
                    "has_reason": bool(reason),
                },
            )
        return Review(
            id=review_id,
            email_id=email_id,
            action=action,
            category=category,
            subject=email.subject,
            customer_text=email.clean_body or email.body,
            draft_body=draft_body,
            final_body=final_body,
            reason=reason,
            created_at=now,
        )

    def reviews(self, email_id: str | None = None) -> list[Review]:
        sql, params = "SELECT * FROM reviews", []
        if email_id:
            sql, params = sql + " WHERE email_id = ?", [email_id]
        with self._conn() as conn:
            rows = conn.execute(sql + " ORDER BY id", params).fetchall()
        return [Review(**dict(r)) for r in rows]

    def feedback_examples(
        self, category: str | None = None, limit: int = 3
    ) -> list[Review]:
        """Recent edits and rejections, same category first: few-shot examples."""
        sql = "SELECT * FROM reviews WHERE action IN ('edit', 'reject')"
        params: list = []
        if category:
            sql += " ORDER BY (category = ?) DESC, id DESC LIMIT ?"
            params = [category, limit]
        else:
            sql += " ORDER BY id DESC LIMIT ?"
            params = [limit]
        with self._conn() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [Review(**dict(r)) for r in rows]

    # -- audit log ------------------------------------------------------------ #

    @staticmethod
    def _audit(
        conn: sqlite3.Connection, email_id: str, actor: str, action: str, detail: dict
    ) -> None:
        conn.execute(
            "INSERT INTO audit_log (ts, email_id, actor, action, detail) "
            "VALUES (?, ?, ?, ?, ?)",
            (_now(), email_id, actor, action, json.dumps(detail, default=str)),
        )

    def audit(
        self, email_id: str, actor: str, action: str, detail: dict | None = None
    ) -> None:
        """Append one decision to the audit log (ids and labels only, no text)."""
        with self._conn() as conn:
            self._audit(conn, email_id, actor, action, detail or {})

    def audit_log(
        self, email_id: str | None = None, limit: int = 500
    ) -> list[AuditEntry]:
        sql, params = "SELECT * FROM audit_log", []
        if email_id:
            sql, params = sql + " WHERE email_id = ?", [email_id]
        with self._conn() as conn:
            rows = conn.execute(
                sql + " ORDER BY id LIMIT ?", [*params, limit]
            ).fetchall()
        return [
            AuditEntry(**{**dict(r), "detail": json.loads(r["detail"] or "{}")})
            for r in rows
        ]

    def stats(self) -> dict[str, int]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT status, COUNT(*) AS n FROM triage GROUP BY status"
            ).fetchall()
            total = conn.execute("SELECT COUNT(*) FROM emails").fetchone()[0]
        out = {r["status"]: r["n"] for r in rows}
        out["emails"] = total
        return out


def dumps(obj: BaseModel | dict) -> str:
    return obj.model_dump_json() if isinstance(obj, BaseModel) else json.dumps(obj)
