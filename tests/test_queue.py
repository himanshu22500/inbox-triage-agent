"""The durable queue: idempotency, leases, backoff, dead letters, draining."""

from __future__ import annotations

import asyncio

import pytest

from inbox_triage.queue import JobQueue, PermanentJobError, QueueFull, Worker


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def queue(tmp_path, clock):
    return JobQueue(
        tmp_path / "q.db",
        max_attempts=3,
        backoff_base_s=2,
        backoff_max_s=10,
        lease_s=60,
        max_pending=5,
        clock=clock,
        seed=7,
    )


def test_enqueue_is_idempotent(queue):
    a = queue.enqueue_triage("e1")
    b = queue.enqueue_triage("e1")
    assert a.id == b.id and queue.stats()["pending"] == 1
    c = queue.enqueue_triage("e1", force=True)
    assert c.id != a.id and queue.stats()["pending"] == 2


def test_intake_backpressure(queue):
    for i in range(5):
        queue.enqueue_triage(f"e{i}")
    with pytest.raises(QueueFull):
        queue.enqueue_triage("e99")


def test_claim_order_and_lease_expiry(queue, clock):
    queue.enqueue_triage("e1")
    clock.now += 1
    queue.enqueue_triage("e2")
    job = queue.claim("w1")
    assert job.email_id == "e1" and job.status == "running" and job.attempts == 1
    assert queue.claim("w2").email_id == "e2"
    assert queue.claim("w3") is None
    clock.now += 61  # w1 died: its lease expires and the job is taken again
    again = queue.claim("w3")
    assert again.id == job.id and again.attempts == 2


def test_retry_with_backoff_then_dead_letter(queue, clock):
    job = queue.enqueue_triage("e1")
    for attempt in (1, 2):
        claimed = queue.claim("w")
        assert claimed.attempts == attempt
        after = queue.fail(job.id, "boom")
        assert after.status == "pending"
        delay = after.next_run_at - clock.now
        expected = min(10, 2 * 2 ** (attempt - 1))
        assert expected * 0.5 <= delay <= expected
        assert queue.claim("w") is None  # not ready until the backoff passes
        clock.now = after.next_run_at
    queue.claim("w")
    dead = queue.fail(job.id, "boom again")
    assert dead.status == "dead" and dead.last_error == "boom again"
    assert [j.id for j in queue.dead_letters()] == [job.id]
    revived = queue.requeue(job.id)
    assert revived.status == "pending" and revived.attempts == 0
    with pytest.raises(KeyError):
        queue.requeue(job.id)  # only dead jobs can be requeued


def test_backoff_is_reproducible_with_a_seed(tmp_path):
    a = JobQueue(tmp_path / "a.db", seed=3)
    b = JobQueue(tmp_path / "b.db", seed=3)
    assert [a.backoff(n) for n in range(1, 6)] == [b.backoff(n) for n in range(1, 6)]


async def test_worker_processes_retries_and_dead_letters(queue):
    seen: list[str] = []
    flaky = {"e2": 1}

    async def handler(job):
        seen.append(job.email_id)
        if job.email_id == "e3":
            raise PermanentJobError("gone")
        if flaky.get(job.email_id):
            flaky[job.email_id] -= 1
            raise RuntimeError("transient")

    queue.backoff_base_s = queue.backoff_max_s = 0.0001
    for e in ("e1", "e2", "e3"):
        queue.enqueue_triage(e)
    worker = Worker(queue, handler, concurrency=2)
    ticks = iter(range(10**5, 10**6))
    queue.clock = lambda: float(next(ticks))  # time moves on: backoffs pass
    await worker.run_until_empty()
    stats = queue.stats()
    assert stats["done"] == 2 and stats["dead"] == 1
    assert seen.count("e2") == 2 and seen.count("e3") == 1
    assert queue.dead_letters()[0].last_error.startswith("permanent")


async def test_stop_drains_in_flight_jobs(queue):
    started, finish = asyncio.Event(), asyncio.Event()

    async def handler(job):
        started.set()
        await finish.wait()

    queue.enqueue_triage("e1")
    worker = Worker(queue, handler, concurrency=1, poll_interval=0.01)
    await worker.start()
    await started.wait()
    stopper = asyncio.create_task(worker.stop(timeout=5))
    await asyncio.sleep(0.05)
    assert not stopper.done()  # waits for the in-flight job
    finish.set()
    await stopper
    assert queue.stats()["done"] == 1
