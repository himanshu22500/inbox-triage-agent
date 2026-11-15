"""The triage graph's paths, end to end with a scripted model and a fake KB."""

from __future__ import annotations

from typing import Any

from test_agents_fakes import (
    APPROVE,
    BILLING_BODY,
    DRAFT_OK,
    ESCALATE,
    HOLDING_DRAFT,
    NO_CLAIMS_DRAFT,
    ORG,
    REVISE,
    FakeRetriever,
    classification,
    happy_replies,
    message,
    thread,
)

from inbox_triage.agents import drafter, escalation
from inbox_triage.graph import GraphDeps, build_graph, initial_state, to_result
from inbox_triage.llm.base import LLMError, metered
from inbox_triage.llm.scripted import ScriptedProvider
from inbox_triage.models import CriticVerdict, Route, TriageResult

LEGAL = classification(
    "refund", "request_refund", sentiment="angry", flags=["legal_threat"]
)


async def run(
    replies: dict[str, Any], body: str = BILLING_BODY, **deps_kw: Any
) -> tuple[TriageResult, ScriptedProvider, FakeRetriever]:
    provider = ScriptedProvider(replies)
    retriever = deps_kw.pop("retriever", FakeRetriever())
    deps = GraphDeps(provider=provider, retriever=retriever, org=ORG, **deps_kw)
    t = thread(message(body))
    with metered():
        state = await build_graph(deps).ainvoke(
            initial_state("e1", t), config={"recursion_limit": deps.recursion_limit}
        )
    return to_result(state), provider, retriever


def tasks(provider: ScriptedProvider) -> list[str]:
    return [c.task for c in provider.calls]


def steps(result: TriageResult) -> list[str]:
    return [s.step for s in result.steps]


async def test_happy_path_is_queued():
    result, provider, _ = await run(happy_replies())
    assert result.status == "queued" and result.error == ""
    assert tasks(provider) == ["classify", "draft", "critique"]
    assert steps(result) == [
        "classify",
        "route",
        "retrieve",
        "draft",
        "critique",
        "finalize",
    ]
    assert result.routing is not None and result.routing.route is Route.billing
    assert (
        result.draft is not None and result.draft.citations[0].chunk_id == "billing#0"
    )
    assert result.critic is not None and result.critic.verdict is CriticVerdict.approve
    assert result.critic_rounds == 1
    assert {r.chunk.chunk_id for r in result.retrieved} >= {"billing#0"}


async def test_spam_short_circuits():
    result, provider, retriever = await run(
        happy_replies(classify=classification("spam", "spam", priority="low"))
    )
    assert result.status == "spam"
    assert tasks(provider) == ["classify"]  # no draft, no critique
    assert retriever.queries == []
    assert result.draft is None
    assert steps(result) == ["classify", "route", "finalize"]


async def test_escalated_route_gets_a_holding_draft():
    result, provider, _ = await run(happy_replies(classify=LEGAL, draft=HOLDING_DRAFT))
    assert result.status == "escalated"
    assert result.routing is not None and result.routing.route is Route.human_review
    assert "escalation-policy#1" in {r.chunk.chunk_id for r in result.retrieved}
    assert drafter.ESCALATED_NOTE in provider.calls_for("draft")[0].prompt
    assert result.draft is not None
    assert result.draft.citations[0].chunk_id == "escalation-policy#1"


async def test_revise_then_approve():
    result, provider, _ = await run(happy_replies(critique=[REVISE, APPROVE]))
    assert result.status == "queued"
    assert tasks(provider) == ["classify", "draft", "critique", "draft", "critique"]
    second = provider.calls_for("draft")[1].prompt
    assert "acknowledge the frustration" in second and "<previous_draft>" in second
    assert result.draft is not None and result.draft.revision == 1
    assert result.critic_rounds == 2


async def test_revisions_exhausted_escalates_with_best_draft():
    result, provider, _ = await run(happy_replies(critique=REVISE), max_revisions=1)
    assert result.status == "escalated"
    assert tasks(provider).count("draft") == 2
    assert tasks(provider).count("critique") == 2
    assert result.routing is not None
    assert escalation.REVISIONS_EXHAUSTED in result.routing.reasons
    assert result.routing.route is Route.billing  # the router's decision is kept
    assert result.draft is not None and result.draft.revision == 1
    assert steps(result)[-2:] == ["escalate", "finalize"]


async def test_zero_revisions_escalates_after_one_critique():
    result, provider, _ = await run(happy_replies(critique=REVISE), max_revisions=0)
    assert result.status == "escalated"
    assert tasks(provider) == ["classify", "draft", "critique"]


async def test_critic_escalation_skips_further_revisions():
    result, provider, _ = await run(happy_replies(critique=ESCALATE), max_revisions=3)
    assert result.status == "escalated"
    assert tasks(provider).count("draft") == 1
    assert result.routing is not None
    assert escalation.CRITIC_ESCALATED in result.routing.reasons


async def test_drafting_failure_on_escalated_route_uses_holding_reply():
    result, provider, _ = await run(
        happy_replies(classify=LEGAL, draft=LLMError("model unavailable"))
    )
    assert result.status == "escalated" and result.error == ""
    assert "critique" not in tasks(provider)
    assert result.draft is not None
    assert result.draft.body.startswith("Hi Ann,")
    assert result.draft.body.endswith("The Acme Support Team")
    assert result.routing is not None
    assert escalation.DRAFT_FAILED in result.routing.reasons
    assert escalation.HOLDING_REPLY in result.routing.reasons


async def test_drafting_failure_on_a_normal_route_is_an_error():
    result, _, _ = await run(happy_replies(draft=LLMError("model unavailable")))
    assert result.status == "error"
    assert result.error.startswith("draft: LLMError")


async def test_classify_failure_is_an_error():
    result, provider, retriever = await run(
        happy_replies(classify=LLMError("model unavailable"))
    )
    assert result.status == "error"
    assert result.error.startswith("classify: LLMError")
    assert result.classification is None
    assert steps(result) == ["classify", "finalize"]
    assert retriever.queries == [] and tasks(provider) == ["classify"]


async def test_leaking_drafts_are_replaced_by_the_holding_reply():
    leaky = {
        **DRAFT_OK,
        "body": DRAFT_OK["body"] + "\nWe sent one to 12 Birch Lane last week.",
    }
    result, _, _ = await run(happy_replies(draft=leaky))  # the LLM critic approves
    assert result.status == "escalated"
    assert result.draft is not None and "Birch" not in result.draft.body
    assert result.routing is not None
    assert escalation.PII_REPLACED in result.routing.reasons


async def test_low_confidence_goes_to_a_human():
    result, _, _ = await run(
        happy_replies(classify=classification(confidence=0.1), draft=HOLDING_DRAFT),
        min_confidence=0.4,
    )
    assert result.routing is not None and result.routing.route is Route.human_review
    assert result.status == "escalated"


async def test_without_retrieval_the_drafter_gets_no_sources():
    result, provider, retriever = await run(
        happy_replies(draft=NO_CLAIMS_DRAFT), use_retrieval=False
    )
    assert result.status == "queued"
    assert retriever.queries == [] and result.retrieved == []
    assert "retrieve" not in steps(result)
    prompt = provider.calls_for("draft")[0].prompt
    assert "(no sources were found)" in prompt and drafter.NO_SOURCES_NOTE in prompt


async def test_without_critic_the_draft_goes_straight_to_finalize():
    result, provider, _ = await run(happy_replies(), use_critic=False)
    assert result.status == "queued"
    assert tasks(provider) == ["classify", "draft"]
    assert result.critic is None and result.critic_rounds == 0
    assert "critique" not in steps(result)

    escalated, _, _ = await run(
        happy_replies(classify=LEGAL, draft=HOLDING_DRAFT), use_critic=False
    )
    assert escalated.status == "escalated"


async def test_a_failing_audit_hook_never_fails_triage():
    def broken(*_: Any) -> None:
        raise RuntimeError("disk full")

    result, _, _ = await run(happy_replies(), audit=broken)
    assert result.status == "queued"
