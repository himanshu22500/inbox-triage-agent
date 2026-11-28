"""The triage pipeline: one email in, one ``TriageResult`` out.

    pipeline = build_pipeline(settings, store=store)
    result = await pipeline.triage(message, history)       # one email
    results = await pipeline.triage_many(messages)          # bounded fan-out
    pipeline.learn(review)                                   # reviewer feedback

Per email, ``triage`` binds a fresh ``CallMeter`` (so LLM calls and tokens are
exact even when emails run concurrently), opens the root span
``triage.email``, runs the graph, and returns the result with per-step
metrics and totals. It never raises for a failed model call: the result says
``status="error"`` and still carries the metrics. Rate limits, timeouts and
backpressure live in the provider layer (``llm.base``), not here.

Reviewer feedback closes the loop two ways: approved or edited replies become
knowledge-base chunks (``source="feedback"``) the retriever can surface for
similar emails, and edits and rejections reach the drafter as few-shot
corrections through ``Store.feedback_examples``.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Iterable, Sequence
from typing import Any

from inbox_triage.agents.pii import redact
from inbox_triage.agents.text import clean_text, one_line, truncate
from inbox_triage.config import Settings, get_settings
from inbox_triage.graph import (
    AuditHook,
    GraphDeps,
    build_graph,
    initial_state,
    to_result,
)
from inbox_triage.llm.base import CallMeter, LLMProvider, metered
from inbox_triage.models import EmailMessage, EmailThread, KBChunk, TriageResult
from inbox_triage.observability import email_span, record_result, setup_tracing
from inbox_triage.rag.base import Retriever
from inbox_triage.store import Review, Store

logger = logging.getLogger(__name__)

FEEDBACK_SOURCE = "feedback"
FEEDBACK_QUESTION_CHARS = 600
LEARNABLE_ACTIONS = ("approve", "edit")

TriageItem = EmailMessage | tuple[EmailMessage, Sequence[EmailMessage] | None]


def with_clean_body(message: EmailMessage) -> EmailMessage:
    """``message`` with ``clean_body`` filled in when it is empty."""
    if message.clean_body.strip() or not message.body.strip():
        return message
    return message.model_copy(update={"clean_body": clean_text(message.body)})


def feedback_chunk(review: Review) -> KBChunk:
    """A reviewed reply as a knowledge-base chunk, personal details redacted."""
    question = truncate(redact(review.customer_text), FEEDBACK_QUESTION_CHARS)
    subject = one_line(redact(review.subject)) or "(no subject)"
    return KBChunk(
        chunk_id=f"feedback-{review.id}#0",
        doc_id=f"feedback-{review.id}",
        title=f"Reviewed reply: {subject}",
        source=FEEDBACK_SOURCE,
        text=f"Customer: {question}\n\nApproved reply: {redact(review.final_body).strip()}",
    )


def _save(
    store: Store,
    message: EmailMessage,
    history: Sequence[EmailMessage],
    result: TriageResult,
) -> None:
    """Persist the result, and the messages if the store doesn't have them yet
    (an existing row keeps its ingestion source)."""
    missing = [m for m in [*history, message] if store.get_email(m.id) is None]
    if missing:
        store.add_emails(missing, source="pipeline")
    store.save_triage(result)


def _store_audit(store: Store | None) -> AuditHook | None:
    audit = getattr(store, "audit", None) if store is not None else None
    if not callable(audit):
        return None

    def hook(email_id: str, actor: str, action: str, detail: dict[str, Any]) -> None:
        audit(email_id, actor, action, detail)

    return hook


class TriagePipeline:
    """Runs the triage graph per email. Holds no per-email state, so
    ``triage`` is safe to call concurrently."""

    def __init__(
        self,
        provider: LLMProvider,
        retriever: Retriever | None = None,
        *,
        store: Store | None = None,
        settings: Settings | None = None,
        audit: AuditHook | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.provider = provider
        self.retriever = retriever
        self.store = store
        self.audit = audit if audit is not None else _store_audit(store)
        self.deps = GraphDeps.from_settings(
            self.settings,
            provider=provider,
            retriever=retriever,
            store=store,
            audit=self.audit,
        )
        self.graph = build_graph(self.deps)

    def _history(self, message: EmailMessage) -> list[EmailMessage]:
        """Earlier stored messages of the thread, when none were passed."""
        if self.store is None or not message.thread_id:
            return []
        earlier = []
        for m in self.store.thread(message.thread_id):
            if m.id == message.id:
                continue
            if (
                m.date is not None
                and message.date is not None
                and m.date > message.date
            ):
                continue
            earlier.append(m)
        return earlier

    async def triage(
        self, message: EmailMessage, history: Sequence[EmailMessage] | None = None
    ) -> TriageResult:
        """Triage the latest ``message`` of a thread (``history``: the earlier
        messages, oldest first; looked up in the store when ``None``)."""
        message = with_clean_body(message)
        earlier = [
            with_clean_body(m)
            for m in (self._history(message) if history is None else history)
        ]
        thread = EmailThread(
            thread_id=message.thread_id or message.id,
            subject=earlier[0].subject if earlier else message.subject,
            messages=[*earlier, message],
        )
        meter = CallMeter()
        start = time.perf_counter()
        with metered(meter), email_span(message.id, thread.thread_id) as span:
            try:
                state = await self.graph.ainvoke(
                    initial_state(message.id, thread),
                    config={"recursion_limit": self.deps.recursion_limit},
                )
                result = to_result(state)
                error_type = state.get("error_type", "")
            except Exception as exc:
                logger.warning(
                    "triage of %s failed: %s", message.id, type(exc).__name__
                )
                error_type = type(exc).__name__
                result = TriageResult(
                    email_id=message.id,
                    thread_id=thread.thread_id,
                    status="error",
                    error=f"{type(exc).__name__}: {exc}",
                )
            result.latency_ms = round((time.perf_counter() - start) * 1000, 3)
            result.llm_calls = meter.n_calls
            result.llm_cache_hits = meter.cache_hits
            result.input_tokens = meter.input_tokens
            result.output_tokens = meter.output_tokens
            record_result(span, result)
        detail: dict[str, Any] = {
            "status": result.status,
            "latency_ms": result.latency_ms,
            "llm_calls": result.llm_calls,
            "input_tokens": result.input_tokens,
            "output_tokens": result.output_tokens,
        }
        if result.status == "error":
            detail["error_type"] = error_type
        self.deps.record(message.id, "pipeline", "finalized", detail)
        if self.store is not None:
            _save(self.store, message, earlier, result)
        logger.info(
            "triaged %s: %s in %.0f ms, %d LLM calls",
            message.id,
            result.status,
            result.latency_ms,
            result.llm_calls,
        )
        return result

    async def triage_many(
        self, items: Iterable[TriageItem], concurrency: int = 3
    ) -> list[TriageResult]:
        """Triage many emails, at most ``concurrency`` at a time; results keep
        the input order. Each item is a message or ``(message, history)``."""
        gate = asyncio.Semaphore(max(1, concurrency))

        async def one(item: TriageItem) -> TriageResult:
            message, history = (item, None) if isinstance(item, EmailMessage) else item
            async with gate:
                return await self.triage(message, history)

        return list(await asyncio.gather(*(one(i) for i in items)))

    def learn(self, review: Review) -> KBChunk | None:
        """Learn from a review: an approved or edited reply is added to the
        retriever as a feedback chunk (returned). Rejections teach through the
        store's few-shot examples only, so nothing is indexed for them."""
        if (
            review.action not in LEARNABLE_ACTIONS
            or not review.final_body.strip()
            or self.retriever is None
        ):
            return None
        chunk = feedback_chunk(review)
        self.retriever.add_chunks([chunk])
        self.deps.record(
            review.email_id,
            "pipeline",
            "learned",
            {
                "review_id": review.id,
                "action": review.action,
                "chunk_id": chunk.chunk_id,
            },
        )
        return chunk


def build_pipeline(
    settings: Settings | None = None,
    *,
    store: Store | None = None,
    provider: LLMProvider | None = None,
    retriever: Retriever | None = None,
) -> TriagePipeline:
    """A pipeline from settings: the configured provider, the knowledge base at
    ``settings.kb_dir`` (unless a retriever is given), tracing, and the store's
    audit log as the audit hook when a store is given."""
    settings = settings or get_settings()
    if provider is None:
        from inbox_triage.llm import get_provider

        provider = get_provider(settings)
    if retriever is None and settings.use_retrieval:
        from inbox_triage.rag import build_retriever

        retriever = build_retriever(settings)
    setup_tracing(settings)
    return TriagePipeline(provider, retriever, store=store, settings=settings)
