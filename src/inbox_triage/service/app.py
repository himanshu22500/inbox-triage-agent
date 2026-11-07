"""FastAPI service: the inbox, triage results and the human review loop.

``create_app(store, pipeline, settings, queue=..., worker=...)`` builds the app.

- **Triage** runs on the durable job queue when one is configured (the request
  returns 202 and a job), or inline on the pipeline otherwise. Without either,
  the triage endpoints answer 503; listing, review and audit still work.
- **Review**: approve, edit or reject a draft. Approved and edited replies go to
  ``pipeline.learn`` so they become retrievable examples; the store keeps edits
  and rejections as drafter feedback and records who did what in the audit log.
- **Auth**: when API keys are configured, every ``/api/*`` route needs
  ``X-API-Key: <key>`` or ``Authorization: Bearer <key>``. The UI, static files,
  ``/healthz`` and ``/readyz`` stay open.

Email bodies are never logged, and error responses never echo email text.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import logging
import statistics
from collections import Counter, defaultdict
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from functools import partial
from pathlib import Path
from typing import Any, Protocol

from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from inbox_triage.config import Settings
from inbox_triage.models import EmailMessage, KBChunk, TriageResult
from inbox_triage.queue import Job, JobQueue, QueueFull, Worker
from inbox_triage.store import REVIEW_ACTIONS, AuditEntry, EmailSummary, Review, Store

log = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).parent / "static"
LEARN_ACTIONS = ("approve", "edit")
LOCAL_ACTOR = "human:local"
DEFAULT_RETRY_AFTER_S = 30


class TriagePipeline(Protocol):
    """What the service needs from ``inbox_triage.pipeline.TriagePipeline``."""

    retriever: Any  # .get(chunk_id) -> KBChunk | None; len() = indexed chunks

    async def triage(
        self, message: EmailMessage, history: list[EmailMessage] | None = None
    ) -> TriageResult: ...

    def learn(self, review: Review) -> None: ...


# --------------------------------------------------------------------------- #
# Request / response models
# --------------------------------------------------------------------------- #


class Health(BaseModel):
    ok: bool = True


class Readiness(BaseModel):
    ready: bool
    checks: dict[str, bool]
    failing: list[str] = Field(default_factory=list)


class EmailDetail(BaseModel):
    email: EmailMessage
    thread: list[EmailMessage] = Field(
        description="The other messages of the thread, oldest first."
    )
    triage: TriageResult | None = None
    reviews: list[Review] = Field(default_factory=list)


class ReviewRequest(BaseModel):
    # Defaults (not required fields) so a bad request is a 400 with a clear
    # message instead of a 422 validation dump.
    action: str = ""
    body: str | None = None
    reason: str | None = None


class PendingItem(BaseModel):
    id: str
    status: str  # the triage status (inline) or the job status (queued)
    job_id: int | None = None


class PendingRun(BaseModel):
    triaged: int = 0  # triaged inline in this request
    queued: int = 0  # handed to the job queue
    results: list[PendingItem] = Field(default_factory=list)


class Stats(BaseModel):
    emails: int
    triaged: int
    by_status: dict[str, int] = Field(description="store.stats(), without 'emails'")
    by_route: dict[str, int]
    by_category: dict[str, int]
    reviews: dict[str, int] = Field(description="Review actions taken, by action.")
    latency_ms_mean: float | None = None
    latency_ms_median: float | None = None
    llm_calls_mean: float | None = None
    tokens_mean: float | None = None  # input + output tokens per email
    step_latency_ms_mean: dict[str, float] = Field(default_factory=dict)
    jobs: dict[str, int] | None = None  # queue.stats(); None without a queue
    capabilities: dict[str, bool] = Field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _history_before(
    thread: list[EmailMessage], email: EmailMessage
) -> list[EmailMessage]:
    """The thread's messages that came before ``email`` (thread is oldest first)."""
    for i, message in enumerate(thread):
        if message.id == email.id:
            return thread[:i]
    return [m for m in thread if m.id != email.id]


def _round(value: float | None) -> float | None:
    return None if value is None else round(value, 1)


def actor_for_key(key: str) -> str:
    """The reviewer identity recorded in the audit log: never the key itself."""
    return "human:" + hashlib.sha256(key.encode()).hexdigest()[:8]


def compute_stats(
    store: Store, *, queue: JobQueue | None = None, pipeline: object = None
) -> Stats:
    counts = store.stats()
    total = counts.pop("emails", 0)
    results = [
        r
        for s in store.list_emails(limit=1_000_000)
        if s.status != "new" and (r := store.get_triage(s.id)) is not None
    ]
    by_route = Counter(r.routing.route.value for r in results if r.routing)
    by_category = Counter(
        r.classification.category.value for r in results if r.classification
    )
    steps: dict[str, list[float]] = defaultdict(list)
    for r in results:
        for step in r.steps:
            steps[step.step].append(step.latency_ms)
    latencies = [r.latency_ms for r in results]
    jobs = None
    if queue is not None:
        try:
            jobs = queue.stats()
        except Exception as exc:
            log.warning("queue stats failed: %s", type(exc).__name__)
    return Stats(
        emails=total,
        triaged=len(results),
        by_status=counts,
        by_route=dict(by_route.most_common()),
        by_category=dict(by_category.most_common()),
        reviews=dict(Counter(review.action for review in store.reviews())),
        latency_ms_mean=_round(statistics.fmean(latencies)) if latencies else None,
        latency_ms_median=_round(statistics.median(latencies)) if latencies else None,
        llm_calls_mean=(
            _round(statistics.fmean(r.llm_calls for r in results)) if results else None
        ),
        tokens_mean=(
            _round(statistics.fmean(r.input_tokens + r.output_tokens for r in results))
            if results
            else None
        ),
        step_latency_ms_mean={
            k: round(statistics.fmean(v), 1) for k, v in steps.items()
        },
        jobs=jobs,
        capabilities={"pipeline": pipeline is not None, "queue": queue is not None},
    )


# --------------------------------------------------------------------------- #
# The app
# --------------------------------------------------------------------------- #


def create_app(
    store: Store,
    pipeline: TriagePipeline | None = None,
    settings: Settings | None = None,
    *,
    queue: JobQueue | None = None,
    worker: Worker | None = None,
) -> FastAPI:
    settings = settings if settings is not None else Settings()
    api_keys = [k.encode() for k in settings.api_key_list]

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if worker is not None:
            await worker.start()
        try:
            yield
        finally:
            if worker is not None:
                log.info("stopping job worker (draining in-flight jobs)")
                await worker.stop()

    app = FastAPI(
        title="Inbox Triage",
        summary="Triage results, cited drafts and the human review loop.",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.store = store
    app.state.pipeline = pipeline
    app.state.queue = queue
    app.state.settings = settings

    if settings.cors_origin_list:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_origin_list,
            allow_methods=["GET", "POST"],
            allow_headers=["Authorization", "X-API-Key", "Content-Type"],
        )

    @app.exception_handler(RequestValidationError)
    async def _validation_error(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        # FastAPI's default echoes the offending input back; keep only the shape.
        errors = [
            {
                "loc": list(e.get("loc", ())),
                "msg": e.get("msg", ""),
                "type": e.get("type", ""),
            }
            for e in exc.errors()
        ]
        return JSONResponse(status_code=422, content={"detail": errors})

    # -- auth --------------------------------------------------------------- #

    def authenticate(
        x_api_key: str | None = Header(None, alias="X-API-Key"),
        authorization: str | None = Header(None),
    ) -> str:
        """The caller's audit identity; 401 unless a configured key is presented."""
        if not api_keys:
            return LOCAL_ACTOR
        presented = [x_api_key or ""]
        if authorization:
            scheme, _, token = authorization.partition(" ")
            if scheme.lower() == "bearer":
                presented.append(token.strip())
        for candidate in presented:
            if not candidate:
                continue
            raw = candidate.encode()
            # Compare against every key: no early exit on the first mismatch.
            matched = False
            for key in api_keys:
                matched |= hmac.compare_digest(raw, key)
            if matched:
                return actor_for_key(candidate)
        raise HTTPException(
            401, "Missing or invalid API key.", headers={"WWW-Authenticate": "Bearer"}
        )

    api = APIRouter(prefix="/api", dependencies=[Depends(authenticate)])

    # -- shared plumbing ---------------------------------------------------- #

    # One inline triage at a time: two clicks must not triage the same email
    # twice, and the LLM provider is shared with everything else on the machine.
    triage_lock = asyncio.Lock()

    def require_pipeline() -> TriagePipeline:
        if pipeline is None:
            raise HTTPException(503, "No triage pipeline is configured.")
        return pipeline

    def require_queue() -> JobQueue:
        if queue is None:
            raise HTTPException(503, "No job queue is configured.")
        return queue

    def queue_full(exc: Exception, detail: str) -> HTTPException:
        retry_after = getattr(exc, "retry_after", None) or DEFAULT_RETRY_AFTER_S
        return HTTPException(
            429, detail, headers={"Retry-After": str(max(1, int(retry_after)))}
        )

    def audit(email_id: str, actor: str, action: str, detail: dict[str, Any]) -> None:
        """Best effort: an audit write must never fail the request it records."""
        try:
            store.audit(email_id, actor, action, detail)
        except Exception as exc:
            log.warning(
                "audit %s failed for email %s: %s", action, email_id, type(exc).__name__
            )

    async def run_triage(pipe: TriagePipeline, email: EmailMessage) -> TriageResult:
        thread = await run_in_threadpool(store.thread, email.thread_id)
        history = _history_before(thread, email)
        try:
            result = await pipe.triage(email, history=history)
        except Exception as exc:  # the pipeline should catch its own; be safe
            # Only the exception type: its message may quote the email.
            log.warning("triage failed for email %s: %s", email.id, type(exc).__name__)
            result = TriageResult(
                email_id=email.id,
                thread_id=email.thread_id,
                status="error",
                error=f"triage failed: {type(exc).__name__}",
            )
        if result.email_id != email.id or not result.thread_id:
            result = result.model_copy(
                update={
                    "email_id": email.id,
                    "thread_id": result.thread_id or email.thread_id,
                }
            )
        await run_in_threadpool(store.save_triage, result)
        log.info("triaged email %s: %s", email.id, result.status)
        return result

    # -- open routes: UI, liveness, readiness ------------------------------ #

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html", media_type="text/html")

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/healthz", response_model=Health)
    def healthz() -> Health:
        """Liveness: the process answers. Cheap; touches nothing."""
        return Health()

    @app.get("/readyz", response_model=Readiness, responses={503: {"model": Readiness}})
    def readyz() -> JSONResponse:
        """Readiness: the database answers and the pipeline has a knowledge base."""
        checks: dict[str, bool] = {}
        try:
            store.count_emails()
            checks["database"] = True
        except Exception as exc:
            log.warning("readiness: database check failed: %s", type(exc).__name__)
            checks["database"] = False
        checks["pipeline"] = pipeline is not None
        try:
            checks["knowledge_base"] = (
                pipeline is not None and len(pipeline.retriever) > 0
            )
        except Exception:
            checks["knowledge_base"] = False
        failing = [name for name, ok in checks.items() if not ok]
        body = Readiness(ready=not failing, checks=checks, failing=failing)
        return JSONResponse(
            status_code=503 if failing else 200, content=body.model_dump()
        )

    # -- emails ------------------------------------------------------------- #

    @api.get("/emails", response_model=list[EmailSummary])
    def list_emails(
        status: str | None = Query(
            None, description='A status, "new", or several joined by commas.'
        ),
        limit: int = Query(500, ge=1, le=10_000),
        offset: int = Query(0, ge=0),
    ) -> list[EmailSummary]:
        wanted = [s.strip() for s in (status or "").split(",") if s.strip()]
        if len(wanted) <= 1:
            return store.list_emails(
                status=wanted[0] if wanted else None, limit=limit, offset=offset
            )
        matching = [s for s in store.list_emails(limit=1_000_000) if s.status in wanted]
        return matching[offset : offset + limit]

    @api.get("/emails/{email_id}", response_model=EmailDetail)
    def email_detail(email_id: str) -> EmailDetail:
        email = store.get_email(email_id)
        if email is None:
            raise HTTPException(404, "Email not found.")
        thread = [m for m in store.thread(email.thread_id) if m.id != email.id]
        return EmailDetail(
            email=email,
            thread=thread,
            triage=store.get_triage(email_id),
            reviews=store.reviews(email_id),
        )

    @api.get("/emails/{email_id}/audit", response_model=list[AuditEntry])
    def email_audit(
        email_id: str, limit: int = Query(500, ge=1, le=5000)
    ) -> list[AuditEntry]:
        if store.get_email(email_id) is None:
            raise HTTPException(404, "Email not found.")
        return store.audit_log(email_id, limit=limit)

    # -- triage ------------------------------------------------------------- #

    @api.post(
        "/emails/{email_id}/triage",
        response_model=None,
        responses={
            200: {"model": TriageResult, "description": "Triaged inline."},
            202: {"model": Job, "description": "Enqueued: the body is the job."},
            429: {"description": "The job queue is full; see Retry-After."},
        },
    )
    async def triage_email(
        email_id: str,
        wait: bool = Query(False, description="Run inline even when a queue exists."),
        force: bool = Query(False, description="Re-triage even if already done."),
        actor: str = Depends(authenticate),
    ) -> TriageResult | JSONResponse:
        email = await run_in_threadpool(store.get_email, email_id)
        if email is None:
            raise HTTPException(404, "Email not found.")
        already = await run_in_threadpool(store.get_triage, email_id)
        # Asking again for a triaged email means "do it again".
        force = force or already is not None
        if queue is not None and not wait:
            try:
                job = await run_in_threadpool(
                    partial(queue.enqueue_triage, email_id, force=force)
                )
            except QueueFull as exc:
                raise queue_full(
                    exc, "The triage queue is full; try again later."
                ) from None
            audit(
                email_id,
                actor,
                "triage_requested",
                {"mode": "queued", "job_id": job.id, "force": force},
            )
            return JSONResponse(status_code=202, content=jsonable_encoder(job))
        pipe = require_pipeline()
        audit(email_id, actor, "triage_requested", {"mode": "inline", "force": force})
        async with triage_lock:
            return await run_triage(pipe, email)

    @api.post(
        "/triage/pending",
        response_model=PendingRun,
        responses={202: {"model": PendingRun, "description": "Enqueued."}},
    )
    async def triage_pending(
        limit: int = Query(10, ge=1, le=200, description="Inline mode only."),
        actor: str = Depends(authenticate),
    ) -> PendingRun | JSONResponse:
        new = await run_in_threadpool(
            partial(store.list_emails, status="new", limit=1_000_000)
        )
        new.reverse()  # oldest first, like a support queue
        if queue is not None:
            run = PendingRun()
            for summary in new:
                try:
                    job = await run_in_threadpool(queue.enqueue_triage, summary.id)
                except QueueFull as exc:
                    raise queue_full(
                        exc,
                        f"The triage queue is full after {run.queued} of {len(new)}.",
                    ) from None
                run.queued += 1
                run.results.append(
                    PendingItem(id=summary.id, status=job.status, job_id=job.id)
                )
            log.info("enqueued %d new emails for triage", run.queued)
            return JSONResponse(status_code=202, content=run.model_dump())
        pipe = require_pipeline()
        run = PendingRun()
        async with triage_lock:
            for summary in new[:limit]:
                # Re-read inside the lock: a concurrent request may have
                # triaged this email while we waited.
                if await run_in_threadpool(store.get_triage, summary.id) is not None:
                    continue
                email = await run_in_threadpool(store.get_email, summary.id)
                if email is None:
                    continue
                audit(
                    email.id,
                    actor,
                    "triage_requested",
                    {"mode": "inline", "force": False},
                )
                result = await run_triage(pipe, email)
                run.triaged += 1
                run.results.append(PendingItem(id=email.id, status=result.status))
        return run

    @api.get("/queue", response_model=list[EmailSummary])
    def review_queue() -> list[EmailSummary]:
        return store.review_queue()

    # -- jobs --------------------------------------------------------------- #

    # Declared before /jobs/{job_id} so "stats" is not read as a job id.
    @api.get("/jobs/stats", response_model=dict[str, int])
    def job_stats() -> dict[str, int]:
        return require_queue().stats()

    @api.get("/jobs/{job_id}", response_model=Job)
    def get_job(job_id: int) -> Job:
        job = require_queue().get(job_id)
        if job is None:
            raise HTTPException(404, "Job not found.")
        return job

    @api.get("/dead-letters", response_model=list[Job])
    def dead_letters(limit: int = Query(100, ge=1, le=1000)) -> list[Job]:
        return require_queue().dead_letters(limit=limit)

    @api.post("/dead-letters/{job_id}/requeue", response_model=Job)
    def requeue_dead_letter(job_id: int, actor: str = Depends(authenticate)) -> Job:
        q = require_queue()
        current = q.get(job_id)
        if current is None:
            raise HTTPException(404, "Job not found.")
        if current.status != "dead":
            raise HTTPException(409, "Only a dead job can be requeued.")
        try:
            job = q.requeue(job_id)
        except KeyError:  # requeued or finished by someone else meanwhile
            raise HTTPException(409, "Only a dead job can be requeued.") from None
        audit(job.email_id, actor, "requeue", {"job_id": job.id})
        log.info("requeued dead job %s", job.id)
        return job

    # -- review ------------------------------------------------------------- #

    @api.post("/emails/{email_id}/review", response_model=Review)
    async def review_email(
        email_id: str, req: ReviewRequest, actor: str = Depends(authenticate)
    ) -> Review:
        action = req.action.strip().lower()
        if action not in REVIEW_ACTIONS:
            raise HTTPException(
                400, f"action must be one of: {', '.join(REVIEW_ACTIONS)}"
            )
        body = req.body or ""
        if action == "edit" and not body.strip():
            raise HTTPException(400, "An edit needs the edited reply body.")
        triage = await run_in_threadpool(store.get_triage, email_id)
        if triage is None:
            raise HTTPException(404, "Email not found or not triaged yet.")
        if action == "approve" and not (triage.draft and triage.draft.body.strip()):
            raise HTTPException(400, "Nothing to approve: this email has no draft.")
        try:
            review = await run_in_threadpool(
                partial(
                    store.record_review,
                    email_id,
                    action,
                    final_body=body,
                    reason=(req.reason or "").strip(),
                    actor=actor,
                )
            )
        except KeyError:
            raise HTTPException(404, "Email not found or not triaged yet.") from None
        except ValueError:
            raise HTTPException(400, "Invalid review.") from None
        if pipeline is not None and action in LEARN_ACTIONS:
            try:
                await run_in_threadpool(pipeline.learn, review)
            except Exception as exc:  # the review is saved; learning is best effort
                log.warning(
                    "learn failed for review %s: %s", review.id, type(exc).__name__
                )
        log.info("review %s on email %s by %s", action, email_id, actor)
        return review

    # -- knowledge base + stats -------------------------------------------- #

    @api.get("/chunks/{chunk_id:path}", response_model=KBChunk)
    def get_chunk(chunk_id: str) -> KBChunk:
        """A knowledge-base chunk by citation id (for citations not in ``retrieved``)."""
        retriever = getattr(pipeline, "retriever", None)
        getter = getattr(retriever, "get", None)
        chunk = getter(chunk_id) if callable(getter) else None
        if chunk is None:
            raise HTTPException(404, "Unknown source.")
        return chunk

    @api.get("/stats", response_model=Stats)
    def stats() -> Stats:
        return compute_stats(store, queue=queue, pipeline=pipeline)

    app.include_router(api)
    return app
