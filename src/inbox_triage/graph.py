"""The triage state machine, on LangGraph.

::

    START -> classify -> route -+-> finalize                      (spam: no reply)
                                +-> retrieve -> draft -> critique
                                                  ^         |
                                                  +- revise +  (revisions left)
                                critique -> finalize          (approve)
                                critique -> escalate -> finalize   (escalate, or
                                                                   revisions used up)
    any node that fails -> finalize (status "error")

- ``use_retrieval=False`` skips ``retrieve`` (the drafter gets no sources);
  ``use_critic=False`` skips ``critique`` (the first draft goes to finalize).
- A failed draft on an escalated route (or after an earlier critiqued draft)
  goes to ``escalate``, which keeps the best critiqued draft or falls back to
  the templated holding reply. Any other failure ends as status ``"error"``.
- ``finalize`` sets the status: ``spam``, ``escalated`` (the route needs a
  human, or the critic escalated), ``queued`` (ready for approval) or ``error``.

Every node runs inside ``observability.step``, which opens span
``triage.<node>`` and records a ``StepMetric`` (latency, LLM calls and tokens
from the bound ``CallMeter``). Each decision is also passed to the optional
audit hook as ``(email_id, actor, action, detail)``; details carry ids, labels,
scores and counts only, never email text.
"""

from __future__ import annotations

import logging
import operator
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import Annotated, Any, Protocol, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from inbox_triage.agents.classifier import classify
from inbox_triage.agents.critic import critique
from inbox_triage.agents.drafter import draft
from inbox_triage.agents.escalation import (
    CRITIC_ESCALATED,
    DRAFT_FAILED,
    HOLDING_REPLY,
    PII_REPLACED,
    REVISIONS_EXHAUSTED,
    holding_reply,
    mark_escalated,
)
from inbox_triage.agents.prompts import Organisation
from inbox_triage.agents.retrieval import build_query, retrieve
from inbox_triage.agents.router import route
from inbox_triage.config import Settings
from inbox_triage.llm.base import LLMProvider
from inbox_triage.models import (
    Classification,
    CriticReport,
    CriticVerdict,
    Draft,
    EmailThread,
    RetrievedChunk,
    RoutingDecision,
    StepMetric,
    TriageResult,
)
from inbox_triage.observability import StepRecorder, step
from inbox_triage.rag.base import Retriever
from inbox_triage.store import Review, Store

logger = logging.getLogger(__name__)

AuditHook = Callable[[str, str, str, dict[str, Any]], None]

CLASSIFY, ROUTE, RETRIEVE, DRAFT, CRITIQUE, ESCALATE, FINALIZE = (
    "classify",
    "route",
    "retrieve",
    "draft",
    "critique",
    "escalate",
    "finalize",
)


class TriageState(TypedDict, total=False):
    email_id: str
    thread: EmailThread
    classification: Classification | None
    routing: RoutingDecision | None
    retrieved: list[RetrievedChunk]
    feedback: list[Review] | None
    reply: Draft | None  # the current draft (a node can't share a key's name)
    critic: CriticReport | None
    best_draft: Draft | None  # the best critiqued draft so far
    best_critic: CriticReport | None
    revisions: int  # revision number of the current draft
    critic_rounds: int
    draft_failed: bool
    escalation_reasons: list[str]
    status: str
    error: str
    error_type: str  # "<step>/<ExceptionType>", for the audit log
    steps: Annotated[list[StepMetric], operator.add]


@dataclass
class GraphDeps:
    """What the graph's nodes need: the model, the knowledge base, the store
    (for reviewer feedback), the organisation, and the graph's settings."""

    provider: LLMProvider
    retriever: Retriever | None = None
    store: Store | None = None
    org: Organisation = field(default_factory=Organisation)
    max_revisions: int = 1
    min_confidence: float = 0.4
    retrieval_k: int = 5
    feedback_limit: int = 3
    use_retrieval: bool = True
    use_critic: bool = True
    model: str | None = None  # None: the provider's own model
    audit: AuditHook | None = None

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        provider: LLMProvider,
        retriever: Retriever | None = None,
        store: Store | None = None,
        audit: AuditHook | None = None,
    ) -> GraphDeps:
        return cls(
            provider=provider,
            retriever=retriever,
            store=store,
            org=Organisation.from_settings(settings),
            max_revisions=settings.max_revisions,
            min_confidence=settings.min_confidence,
            retrieval_k=settings.retrieval_k,
            use_retrieval=settings.use_retrieval,
            use_critic=settings.use_critic,
            audit=audit,
        )

    @property
    def recursion_limit(self) -> int:
        # classify, route, retrieve, (draft, critique) per round, escalate,
        # finalize: plus headroom.
        return 2 * (self.max_revisions + 1) + 10

    def record(
        self, email_id: str, actor: str, action: str, detail: dict[str, Any]
    ) -> None:
        """Send one decision to the audit hook. A failing hook never fails triage."""
        if self.audit is None:
            return
        try:
            self.audit(email_id, actor, action, detail)
        except Exception as exc:
            logger.warning(
                "audit hook failed for %s %s/%s: %s",
                email_id,
                actor,
                action,
                type(exc).__name__,
            )


def initial_state(email_id: str, thread: EmailThread) -> TriageState:
    return TriageState(
        email_id=email_id,
        thread=thread,
        status="pending",
        revisions=0,
        critic_rounds=0,
        escalation_reasons=[],
        steps=[],
    )


def to_result(state: Mapping[str, Any]) -> TriageResult:
    """The graph's final state as a ``TriageResult`` (totals are the caller's)."""
    thread = state.get("thread")
    status = state.get("status") or "error"
    return TriageResult(
        email_id=state.get("email_id", ""),
        thread_id=thread.thread_id if thread is not None else "",
        classification=state.get("classification"),
        routing=state.get("routing"),
        retrieved=state.get("retrieved") or [],
        draft=state.get("reply"),
        critic=state.get("critic"),
        critic_rounds=state.get("critic_rounds", 0),
        status="error" if status == "pending" else status,
        error=state.get("error", ""),
        steps=state.get("steps", []),
    )


def _rank(report: CriticReport) -> int:
    """How usable a critiqued draft is: no PII first, then grounded, policy, tone."""
    return (
        8 * (not report.pii_leak)
        + 4 * report.grounded
        + 2 * report.policy_ok
        + 1 * report.tone_ok
    )


def _require(state: TriageState) -> tuple[EmailThread, Classification, RoutingDecision]:
    thread, classification, routing = (
        state.get("thread"),
        state.get("classification"),
        state.get("routing"),
    )
    if thread is None or classification is None or routing is None:
        raise RuntimeError("graph state is missing the thread, labels or route")
    return thread, classification, routing


NodeFn = Callable[[TriageState, StepRecorder], Awaitable[dict[str, Any]]]


class GraphNode(Protocol):
    """A LangGraph node: takes the state, returns a partial update."""

    def __call__(self, state: TriageState) -> Awaitable[dict[str, Any]]: ...


def _node(name: str, fn: NodeFn) -> GraphNode:
    """Run ``fn`` inside a traced step; a failure becomes ``status="error"``."""

    async def run(state: TriageState) -> dict[str, Any]:
        with step(name, state) as recorder:
            try:
                update = await fn(state, recorder)
            except Exception as exc:
                recorder.fail(exc)
                logger.warning(
                    "step %s failed for %s: %s",
                    name,
                    state.get("email_id", ""),
                    type(exc).__name__,
                )
                update = {
                    "status": "error",
                    "error": f"{name}: {type(exc).__name__}: {exc}",
                    "error_type": f"{name}/{type(exc).__name__}",
                }
        return {**update, "steps": [recorder.metric] if recorder.metric else []}

    run.__name__ = f"{name}_node"
    return run


def _failed(state: TriageState) -> bool:
    return state.get("status") == "error"


def build_graph(deps: GraphDeps) -> CompiledStateGraph:
    """Compile the triage graph for ``deps``. Safe to invoke concurrently."""

    async def classify_node(state: TriageState, rec: StepRecorder) -> dict[str, Any]:
        thread = state.get("thread")
        if thread is None:
            raise RuntimeError("graph state has no thread")
        c = await classify(deps.provider, thread, model=deps.model, org=deps.org)
        labels = {
            "category": c.category.value,
            "intent": c.intent.value,
            "priority": c.priority.value,
            "sentiment": c.sentiment.value,
            "confidence": c.confidence,
            "flags": [f.value for f in c.flags],
        }
        rec.set({f"triage.{k}": v for k, v in labels.items()})
        deps.record(state.get("email_id", ""), "classifier", "classified", labels)
        return {"classification": c}

    async def route_node(state: TriageState, rec: StepRecorder) -> dict[str, Any]:
        c = state.get("classification")
        if c is None:
            raise RuntimeError("graph state has no classification")
        decision = route(c, min_confidence=deps.min_confidence)
        rec.set({"triage.route": decision.route, "triage.escalate": decision.escalate})
        deps.record(
            state.get("email_id", ""),
            "router",
            "routed",
            {
                "route": decision.route.value,
                "escalate": decision.escalate,
                "reasons": decision.reasons,
                "draft_reply": decision.draft_reply,
            },
        )
        return {"routing": decision}

    async def retrieve_node(state: TriageState, rec: StepRecorder) -> dict[str, Any]:
        thread, c, routing = _require(state)
        chunks: list[RetrievedChunk] = []
        if deps.retriever is not None:
            chunks = retrieve(
                deps.retriever,
                build_query(thread, c),
                deps.retrieval_k,
                escalate=routing.escalate,
            )
        ids = [r.chunk.chunk_id for r in chunks]
        rec.set({"retrieval.count": len(chunks), "retrieval.chunk_ids": ids})
        deps.record(
            state.get("email_id", ""),
            "retriever",
            "retrieved",
            {
                "chunks": [
                    {"id": r.chunk.chunk_id, "score": round(r.score, 6)} for r in chunks
                ]
            },
        )
        return {"retrieved": chunks}

    async def draft_node(state: TriageState, rec: StepRecorder) -> dict[str, Any]:
        thread, c, routing = _require(state)
        update: dict[str, Any] = {}
        feedback = state.get("feedback")
        if feedback is None:
            feedback = (
                deps.store.feedback_examples(
                    c.category.value, limit=deps.feedback_limit
                )
                if deps.store is not None and deps.feedback_limit > 0
                else []
            )
            update["feedback"] = feedback
        report = state.get("critic")
        previous = state.get("reply") if state.get("critic_rounds", 0) else None
        try:
            reply = await draft(
                deps.provider,
                thread,
                c,
                routing,
                state.get("retrieved") or [],
                feedback=feedback,
                issues=report.issues
                if previous is not None and report is not None
                else [],
                previous=previous,
                model=deps.model,
                org=deps.org,
            )
        except Exception as exc:
            if not (routing.escalate or state.get("best_draft") is not None):
                raise
            # A human handles this email anyway: fall back instead of failing.
            rec.fail(exc)
            rec.set({"draft.fallback": "escalate"})
            reasons = [*state.get("escalation_reasons", []), DRAFT_FAILED]
            return {**update, "draft_failed": True, "escalation_reasons": reasons}
        cited = [ct.chunk_id for ct in reply.citations]
        rec.set(
            {
                "draft.revision": reply.revision,
                "draft.citations": len(cited),
                "draft.feedback_examples": len(feedback),
            }
        )
        deps.record(
            state.get("email_id", ""),
            "drafter",
            "drafted",
            {
                "revision": reply.revision,
                "cited": cited,
                "feedback_examples": len(feedback),
            },
        )
        return {**update, "reply": reply, "revisions": reply.revision}

    async def critique_node(state: TriageState, rec: StepRecorder) -> dict[str, Any]:
        thread, c, routing = _require(state)
        reply = state.get("reply")
        if reply is None:
            raise RuntimeError("graph state has no draft to critique")
        report = await critique(
            deps.provider,
            thread,
            c,
            routing,
            state.get("retrieved") or [],
            reply,
            model=deps.model,
            org=deps.org,
        )
        rounds = state.get("critic_rounds", 0) + 1
        update: dict[str, Any] = {"critic": report, "critic_rounds": rounds}
        best = state.get("best_critic")
        if best is None or _rank(report) >= _rank(best):
            update |= {"best_draft": reply, "best_critic": report}
        kinds = sorted({i.kind for i in report.issues})
        rec.set(
            {
                "critic.verdict": report.verdict,
                "critic.round": rounds,
                "critic.issues": len(report.issues),
                "critic.issue_kinds": kinds,
                "critic.grounded": report.grounded,
                "critic.pii_leak": report.pii_leak,
            }
        )
        deps.record(
            state.get("email_id", ""),
            "critic",
            "critiqued",
            {
                "round": rounds,
                "verdict": report.verdict.value,
                "issue_kinds": kinds,
                "grounded": report.grounded,
                "pii_leak": report.pii_leak,
                "tone_ok": report.tone_ok,
                "policy_ok": report.policy_ok,
            },
        )
        return update

    async def escalate_node(state: TriageState, rec: StepRecorder) -> dict[str, Any]:
        thread, _, routing = _require(state)
        reasons = list(state.get("escalation_reasons", []))
        report = state.get("critic")
        if not state.get("draft_failed") and report is not None:
            escalated = report.verdict is CriticVerdict.escalate
            reasons.append(CRITIC_ESCALATED if escalated else REVISIONS_EXHAUSTED)
        best, best_report = state.get("best_draft"), state.get("best_critic")
        if best is not None and best_report is not None and not best_report.pii_leak:
            reply, report, holding = best, best_report, False
        else:
            if best_report is not None and best_report.pii_leak:
                reasons.append(PII_REPLACED)
            reasons.append(HOLDING_REPLY)
            reply, holding = holding_reply(thread, routing, org=deps.org), True
        rec.set({"triage.status": "escalated", "escalation.holding_reply": holding})
        deps.record(
            state.get("email_id", ""),
            "escalation",
            "escalated",
            {"reasons": reasons, "holding_reply": holding},
        )
        return {
            "reply": reply,
            "critic": report,
            "routing": mark_escalated(routing, reasons),
            "escalation_reasons": reasons,
            "status": "escalated",
        }

    async def finalize_node(state: TriageState, rec: StepRecorder) -> dict[str, Any]:
        status = state.get("status") or "pending"
        routing = state.get("routing")
        if status not in ("error", "escalated"):
            if routing is not None and not routing.draft_reply:
                status = "spam"
            elif routing is not None and routing.escalate:
                status = "escalated"
            else:
                status = "queued"
        rec.set({"triage.status": status})
        return {"status": status}

    # -- edges ------------------------------------------------------------- #

    def after_classify(state: TriageState) -> str:
        return FINALIZE if _failed(state) else ROUTE

    def after_route(state: TriageState) -> str:
        routing = state.get("routing")
        if _failed(state) or routing is None or not routing.draft_reply:
            return FINALIZE
        return RETRIEVE if deps.use_retrieval else DRAFT

    def after_retrieve(state: TriageState) -> str:
        return FINALIZE if _failed(state) else DRAFT

    def after_draft(state: TriageState) -> str:
        if _failed(state):
            return FINALIZE
        if state.get("draft_failed"):
            return ESCALATE
        return CRITIQUE if deps.use_critic else FINALIZE

    def after_critique(state: TriageState) -> str:
        report = state.get("critic")
        if _failed(state) or report is None or report.verdict is CriticVerdict.approve:
            return FINALIZE
        if (
            report.verdict is CriticVerdict.revise
            and state.get("revisions", 0) < deps.max_revisions
        ):
            return DRAFT
        return ESCALATE

    graph = StateGraph(TriageState)
    graph.add_node(CLASSIFY, _node(CLASSIFY, classify_node))
    graph.add_node(ROUTE, _node(ROUTE, route_node))
    graph.add_node(DRAFT, _node(DRAFT, draft_node))
    graph.add_node(ESCALATE, _node(ESCALATE, escalate_node))
    graph.add_node(FINALIZE, _node(FINALIZE, finalize_node))

    graph.add_edge(START, CLASSIFY)
    graph.add_conditional_edges(CLASSIFY, after_classify, [ROUTE, FINALIZE])
    graph.add_conditional_edges(
        ROUTE, after_route, [RETRIEVE if deps.use_retrieval else DRAFT, FINALIZE]
    )
    if deps.use_retrieval:
        graph.add_node(RETRIEVE, _node(RETRIEVE, retrieve_node))
        graph.add_conditional_edges(RETRIEVE, after_retrieve, [DRAFT, FINALIZE])
    draft_targets = [ESCALATE, FINALIZE]
    if deps.use_critic:
        graph.add_node(CRITIQUE, _node(CRITIQUE, critique_node))
        graph.add_conditional_edges(
            CRITIQUE, after_critique, [DRAFT, ESCALATE, FINALIZE]
        )
        draft_targets.append(CRITIQUE)
    graph.add_conditional_edges(DRAFT, after_draft, draft_targets)
    graph.add_edge(ESCALATE, FINALIZE)
    graph.add_edge(FINALIZE, END)
    return graph.compile()
