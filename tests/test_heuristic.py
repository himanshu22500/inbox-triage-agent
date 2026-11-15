"""The deterministic zero-LLM baseline: obvious emails, valid cited drafts."""

from __future__ import annotations

import pytest
from test_agents_fakes import KB, ORG, message, thread

from inbox_triage.agents import classifier, critic, drafter
from inbox_triage.agents.router import route
from inbox_triage.llm.base import LLMError, metered
from inbox_triage.llm.heuristic import HeuristicProvider, first_sentence
from inbox_triage.models import (
    Category,
    Classification,
    CriticVerdict,
    Draft,
    Flag,
    Intent,
    Priority,
    RetrievedChunk,
    Sentiment,
)

RETRIEVED = [RetrievedChunk(chunk=c, score=1.0) for c in KB]


async def _classify(body: str, subject: str = "Help") -> Classification:
    return await classifier.classify(
        HeuristicProvider(), thread(message(body, subject=subject))
    )


@pytest.mark.parametrize(
    ("subject", "body", "category", "intent"),
    [
        (
            "Charged twice",
            "Hi, I was charged twice for my subscription this month.",
            Category.billing,
            Intent.dispute_charge,
        ),
        (
            "Thermostat offline",
            "My thermostat shows error E2 and won't connect to the Wi-Fi.",
            Category.technical_support,
            Intent.troubleshoot_device,
        ),
        (
            "Delete my data",
            "Under GDPR, please delete my account and all my personal data.",
            Category.privacy_request,
            Intent.data_deletion_request,
        ),
        (
            "You won!",
            "Congratulations, you have won a gift card! Click here to claim. Unsubscribe",
            Category.spam,
            Intent.spam,
        ),
        (
            "Where is my parcel",
            "My package never arrived. Order HL-104233.",
            Category.shipping,
            Intent.report_lost_package,
        ),
        (
            "Locked out",
            "I'm locked out of my account and my authenticator app is gone.",
            Category.account_access,
            Intent.unlock_account,
        ),
        (
            "Bulk order",
            "We'd like a quote for 60 units for our apartment buildings.",
            Category.sales_partnership,
            Intent.bulk_order,
        ),
    ],
)
async def test_obvious_emails(subject, body, category, intent):
    c = await _classify(body, subject)
    assert (c.category, c.intent) == (category, intent)
    assert c.confidence == 0.6


async def test_flags_priority_and_sentiment():
    c = await _classify(
        "The unit is SMOKING and smells of burning! I want a refund of $899 or I "
        "will call my lawyer."
    )
    assert {Flag.safety_issue, Flag.legal_threat} <= set(c.flags)
    assert c.priority is Priority.urgent
    assert c.sentiment is Sentiment.angry

    calm = await _classify("I love the app, does it work with a heat pump?")
    assert calm.category is Category.product_question
    assert calm.priority is Priority.low and calm.sentiment is Sentiment.positive
    assert calm.flags == []


async def test_high_value_dispute():
    c = await _classify("I was charged $1,250.00 that I didn't authorize.")
    assert c.category is Category.billing and Flag.high_value_dispute in c.flags


async def test_draft_validates_and_cites():
    t = thread(message("I was charged twice for my subscription."))
    c = await _classify("I was charged twice for my subscription.")
    routing = route(c, min_confidence=0.4)
    with metered() as meter:
        d = await drafter.draft(HeuristicProvider(), t, c, routing, RETRIEVED, org=ORG)
    assert isinstance(d, Draft) and d.citations
    assert all(f"[{ct.chunk_id}]" in d.body for ct in d.citations)
    assert d.body.startswith("Hi Ann,")
    assert d.body.endswith("The Acme Support Team")
    assert d.subject == "Re: Charged twice this month"
    assert critic.deterministic_checks(t, routing, RETRIEVED, d) == []
    # Rule-based, so nothing is counted as an LLM call.
    assert meter.n_calls == 0 and meter.input_tokens == 0


async def test_escalated_draft_cites_the_escalation_policy():
    t = thread(message("I'm calling my lawyer about this refund."))
    c = await _classify("I'm calling my lawyer about this refund.")
    routing = route(c, min_confidence=0.4)
    assert routing.escalate
    d = await drafter.draft(HeuristicProvider(), t, c, routing, RETRIEVED)
    assert "escalation-policy#1" in [ct.chunk_id for ct in d.citations]
    assert "specialist" in d.body


async def test_draft_without_sources_makes_no_claims():
    t = thread(message("Question"))
    c = await _classify("Question")
    d = await drafter.draft(HeuristicProvider(), t, c, route(c, min_confidence=0.4), [])
    assert d.citations == [] and not critic.makes_policy_claims(d.body)


async def test_critique_approves_only_cited_drafts():
    t = thread(message("I was charged twice."))
    c = await _classify("I was charged twice.")
    routing = route(c, min_confidence=0.4)
    cited = await drafter.draft(HeuristicProvider(), t, c, routing, RETRIEVED)
    report = await critic.critique(HeuristicProvider(), t, c, routing, RETRIEVED, cited)
    assert report.verdict is CriticVerdict.approve

    uncited = Draft(subject="Re: x", body="Hi Ann,\n\nWe'll look into it.")
    report = await critic.critique(
        HeuristicProvider(), t, c, routing, RETRIEVED, uncited
    )
    assert report.verdict is CriticVerdict.revise and not report.grounded


async def test_unknown_tasks_and_schemas_raise():
    provider = HeuristicProvider()
    with pytest.raises(LLMError, match="no rule"):
        await provider.complete(task="judge", system="", prompt="", schema={})
    with pytest.raises(LLMError, match="answers 'classify'"):
        await provider.complete(
            task="classify", system="", prompt="", schema={"title": "Draft"}
        )


def test_first_sentence_skips_headings_and_bullets():
    text = "## Refunds\n\n- Devices get a full refund within 30 days. Then more."
    assert first_sentence(text) == "Devices get a full refund within 30 days."
    assert first_sentence("## Only a heading") == ""
