"""A durable work queue on SQLite: leases, retries with backoff, idempotency, DLQ.

Why SQLite and not Redis/SQS: the service already keeps its state in one
SQLite file, triage jobs are few and slow (seconds of LLM time each), and one
file means no extra infrastructure to operate. The queue gives the guarantees
that matter, all in the database:

- **Durable.** A job is a row; a restart loses nothing.
- **Idempotent.** ``enqueue_triage(email_id)`` returns the existing job for that
  email instead of adding a second one (unique ``idempotency_key``).
- **At-least-once with leases.** ``claim`` marks a job ``running`` with a lease;
  if a worker dies, the lease expires and another worker picks the job up.
  Handlers must therefore be idempotent (re-triaging an email overwrites it).
- **Retries with backoff.** A failed attempt goes back to ``pending`` after an
  exponential delay with jitter, capped at ``backoff_max_s``.
- **Dead letters.** After ``max_attempts`` (or a permanent error) the job is
  ``dead``; operators list and requeue dead letters (API, CLI).
- **Backpressure.** Intake refuses new work (``QueueFull``) past ``max_pending``.
"""

from __future__ import annotations

import asyncio
import logging
import random
import sqlite3
import time
import uuid
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager, suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

log = logging.getLogger(__name__)

JobStatus = Literal["pending", "running", "done", "failed", "dead"]

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    kind            TEXT NOT NULL,
    email_id        TEXT NOT NULL,
    idempotency_key TEXT NOT NULL UNIQUE,
    status          TEXT NOT NULL,      -- pending | running | done | dead
    attempts        INTEGER NOT NULL DEFAULT 0,
    max_attempts    INTEGER NOT NULL,
    next_run_at     REAL NOT NULL,      -- unix seconds
    lease_until     REAL NOT NULL DEFAULT 0,
    worker          TEXT NOT NULL DEFAULT '',
    last_error      TEXT NOT NULL DEFAULT '',
    created_at      TEXT NOT NULL,
    updated_at      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS jobs_ready ON jobs(status, next_run_at);
"""


class QueueFull(RuntimeError):
    """Backpressure: too many jobs are pending; retry later."""


class PermanentJobError(RuntimeError):
    """A failure no retry can fix (e.g. the email no longer exists)."""


class Job(BaseModel):
    id: int
    kind: str
    email_id: str
    idempotency_key: str
    status: JobStatus
    attempts: int
    max_attempts: int
    next_run_at: float
    lease_until: float
    worker: str
    last_error: str
    created_at: str
    updated_at: str


def _iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class JobQueue:
    def __init__(
        self,
        path: str | Path,
        *,
        max_attempts: int = 4,
        backoff_base_s: float = 2.0,
        backoff_max_s: float = 300.0,
        lease_s: float = 900.0,
        max_pending: int = 10_000,
        clock: Callable[[], float] = time.time,
        seed: int | None = None,
    ) -> None:
        self.path = str(path)
        self.max_attempts = max_attempts
        self.backoff_base_s = backoff_base_s
        self.backoff_max_s = backoff_max_s
        self.lease_s = lease_s
        self.max_pending = max_pending
        self.clock = clock
        self._rng = random.Random(seed)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript(SCHEMA)

    @classmethod
    def from_settings(cls, settings) -> JobQueue:
        return cls(
            settings.db_path,
            max_attempts=settings.job_max_attempts,
            backoff_base_s=settings.job_backoff_base_s,
            backoff_max_s=settings.job_backoff_max_s,
            lease_s=settings.job_lease_s,
            max_pending=settings.queue_max_pending,
        )

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        # isolation_level=None: we issue BEGIN IMMEDIATE ourselves for claims.
        conn = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 30000")
        try:
            yield conn
        finally:
            conn.close()

    def _job(self, row: sqlite3.Row | None) -> Job | None:
        return Job(**dict(row)) if row else None

    # -- intake -------------------------------------------------------------- #

    def enqueue_triage(self, email_id: str, *, force: bool = False) -> Job:
        """Queue triage for an email. Idempotent: an email already queued,
        running, done or dead returns that job. ``force`` adds a fresh job."""
        key = f"triage:{email_id}" + (f":{uuid.uuid4().hex[:8]}" if force else "")
        with self._conn() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                existing = conn.execute(
                    "SELECT * FROM jobs WHERE idempotency_key = ?", (key,)
                ).fetchone()
                if existing:
                    conn.execute("COMMIT")
                    return Job(**dict(existing))
                pending = conn.execute(
                    "SELECT COUNT(*) FROM jobs WHERE status IN ('pending', 'running')"
                ).fetchone()[0]
                if pending >= self.max_pending:
                    raise QueueFull(f"{pending} jobs pending (max {self.max_pending})")
                now = _iso()
                cur = conn.execute(
                    "INSERT INTO jobs (kind, email_id, idempotency_key, status, "
                    "max_attempts, next_run_at, created_at, updated_at) "
                    "VALUES ('triage', ?, ?, 'pending', ?, ?, ?, ?)",
                    (email_id, key, self.max_attempts, self.clock(), now, now),
                )
                row = conn.execute(
                    "SELECT * FROM jobs WHERE id = ?", (cur.lastrowid,)
                ).fetchone()
                conn.execute("COMMIT")
            except BaseException:
                conn.execute("ROLLBACK")
                raise
        return Job(**dict(row))

    # -- workers --------------------------------------------------------------- #

    def claim(self, worker: str) -> Job | None:
        """Atomically take the oldest ready job (or one whose lease expired)."""
        now = self.clock()
        with self._conn() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute(
                    "SELECT * FROM jobs WHERE "
                    "(status = 'pending' AND next_run_at <= ?) OR "
                    "(status = 'running' AND lease_until < ?) "
                    "ORDER BY next_run_at, id LIMIT 1",
                    (now, now),
                ).fetchone()
                if row is None:
                    conn.execute("COMMIT")
                    return None
                conn.execute(
                    "UPDATE jobs SET status = 'running', attempts = attempts + 1, "
                    "lease_until = ?, worker = ?, updated_at = ? WHERE id = ?",
                    (now + self.lease_s, worker, _iso(), row["id"]),
                )
                job = conn.execute(
                    "SELECT * FROM jobs WHERE id = ?", (row["id"],)
                ).fetchone()
                conn.execute("COMMIT")
            except BaseException:
                conn.execute("ROLLBACK")
                raise
        return Job(**dict(job))

    def complete(self, job_id: int) -> None:
        with self._conn() as conn:
            conn.execute(
                "UPDATE jobs SET status = 'done', lease_until = 0, last_error = '', "
                "updated_at = ? WHERE id = ?",
                (_iso(), job_id),
            )

    def backoff(self, attempts: int) -> float:
        """Exponential backoff with jitter: base * 2^(n-1), capped, x [0.5, 1]."""
        delay = min(self.backoff_max_s, self.backoff_base_s * 2 ** max(0, attempts - 1))
        return delay * (0.5 + 0.5 * self._rng.random())

    def fail(self, job_id: int, error: str, *, permanent: bool = False) -> Job:
        """Record a failed attempt: retry later, or dead-letter it."""
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            if row is None:
                raise KeyError(job_id)
            dead = permanent or row["attempts"] >= row["max_attempts"]
            conn.execute(
                "UPDATE jobs SET status = ?, next_run_at = ?, lease_until = 0, "
                "last_error = ?, updated_at = ? WHERE id = ?",
                (
                    "dead" if dead else "pending",
                    self.clock() + (0 if dead else self.backoff(row["attempts"])),
                    error[:500],
                    _iso(),
                    job_id,
                ),
            )
        job = self.get(job_id)
        assert job is not None
        return job

    # -- operators -------------------------------------------------------------- #

    def get(self, job_id: int) -> Job | None:
        with self._conn() as conn:
            return self._job(
                conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            )

    def for_email(self, email_id: str) -> list[Job]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM jobs WHERE email_id = ? ORDER BY id", (email_id,)
            ).fetchall()
        return [Job(**dict(r)) for r in rows]

    def stats(self) -> dict[str, int]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT status, COUNT(*) AS n FROM jobs GROUP BY status"
            ).fetchall()
        out = {s: 0 for s in ("pending", "running", "done", "dead")}
        out.update({r["status"]: r["n"] for r in rows})
        return out

    def dead_letters(self, limit: int = 100) -> list[Job]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM jobs WHERE status = 'dead' ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [Job(**dict(r)) for r in rows]

    def requeue(self, job_id: int) -> Job:
        """Give a dead job a fresh set of attempts."""
        with self._conn() as conn:
            cur = conn.execute(
                "UPDATE jobs SET status = 'pending', attempts = 0, next_run_at = ?, "
                "last_error = '', updated_at = ? WHERE id = ? AND status = 'dead'",
                (self.clock(), _iso(), job_id),
            )
            if cur.rowcount == 0:
                raise KeyError(f"no dead job {job_id}")
        job = self.get(job_id)
        assert job is not None
        return job


Handler = Callable[[Job], Awaitable[None]]


class Worker:
    """Runs queue jobs with bounded concurrency; ``stop`` drains gracefully."""

    def __init__(
        self,
        queue: JobQueue,
        handler: Handler,
        *,
        concurrency: int = 3,
        poll_interval: float = 0.5,
        name: str | None = None,
    ) -> None:
        self.queue = queue
        self.handler = handler
        self.concurrency = concurrency
        self.poll_interval = poll_interval
        self.name = name or f"worker-{uuid.uuid4().hex[:6]}"
        self._stopping = asyncio.Event()
        self._tasks: list[asyncio.Task] = []
        self.processed = 0
        self.failed = 0

    async def _run_one(self, job: Job) -> None:
        try:
            await self.handler(job)
        except PermanentJobError as exc:
            self.failed += 1
            self.queue.fail(job.id, f"permanent: {exc}", permanent=True)
            log.warning(
                "job dead-lettered", extra={"job_id": job.id, "error": str(exc)}
            )
        except Exception as exc:  # retried with backoff, then dead-lettered
            self.failed += 1
            after = self.queue.fail(job.id, f"{type(exc).__name__}: {exc}")
            log.warning(
                "job failed",
                extra={
                    "job_id": job.id,
                    "status": after.status,
                    "attempts": after.attempts,
                },
            )
        else:
            self.processed += 1
            self.queue.complete(job.id)

    async def _loop(self, slot: int) -> None:
        worker = f"{self.name}/{slot}"
        while not self._stopping.is_set():
            job = await asyncio.to_thread(self.queue.claim, worker)
            if job is None:
                with suppress(TimeoutError):
                    await asyncio.wait_for(self._stopping.wait(), self.poll_interval)
                continue
            await self._run_one(job)

    async def start(self) -> None:
        if self._tasks:
            return
        self._stopping.clear()
        self._tasks = [
            asyncio.create_task(self._loop(i), name=f"{self.name}/{i}")
            for i in range(self.concurrency)
        ]
        log.info(
            "worker started", extra={"worker": self.name, "slots": self.concurrency}
        )

    async def stop(self, timeout: float = 30.0) -> None:
        """Stop claiming; let in-flight jobs finish within ``timeout``. A job
        still running after that is cancelled; its lease expires and it is
        retried by the next worker."""
        self._stopping.set()
        if not self._tasks:
            return
        done, pending = await asyncio.wait(self._tasks, timeout=timeout)
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        self._tasks = []
        log.info(
            "worker stopped", extra={"worker": self.name, "cancelled": len(pending)}
        )

    async def run_until_empty(self) -> None:
        """Process every ready job, then return (batch mode for the CLI)."""

        async def drain(slot: int) -> None:
            worker = f"{self.name}/{slot}"
            while True:
                job = await asyncio.to_thread(self.queue.claim, worker)
                if job is None:
                    return
                await self._run_one(job)

        await asyncio.gather(*(drain(i) for i in range(self.concurrency)))


def triage_handler(store, pipeline) -> Handler:
    """The job handler: triage the email with its stored thread history."""

    async def handle(job: Job) -> None:
        email = await asyncio.to_thread(store.get_email, job.email_id)
        if email is None:
            raise PermanentJobError(f"email {job.email_id} not found")
        thread = await asyncio.to_thread(store.thread, email.thread_id)
        history = [
            m
            for m in thread
            if m.id != email.id
            and (m.date is None or email.date is None or m.date <= email.date)
        ]
        result = await pipeline.triage(email, history=history)
        if result.status == "error":
            raise RuntimeError(result.error or "triage failed")

    return handle
