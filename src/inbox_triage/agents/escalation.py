"""Escalation: the templated holding reply and the bookkeeping for handing an
email to a human.

``holding_reply`` needs no LLM: it is the fallback when drafting fails on an
email a human must handle anyway, or when every draft failed the PII check. It
acknowledges, sets expectations, admits nothing, and gives the safety steps
when there may be a hazard.
"""

from __future__ import annotations

from collections.abc import Iterable

from inbox_triage.agents.prompts import Organisation
from inbox_triage.agents.text import first_name, reply_subject
from inbox_triage.models import Draft, EmailThread, Flag, Route, RoutingDecision
from inbox_triage.routing import FLAG_REASONS

SAFETY_REASON = FLAG_REASONS[Flag.safety_issue]

DRAFT_FAILED = "drafting failed"
CRITIC_ESCALATED = "critic: cannot be fixed by rewording"
REVISIONS_EXHAUSTED = "critic: issues remain after the last revision"
HOLDING_REPLY = "holding reply used"
PII_REPLACED = "holding reply replaced a draft that failed the PII check"


def holding_reply(
    thread: EmailThread, routing: RoutingDecision, *, org: Organisation | None = None
) -> Draft:
    org = org or Organisation()
    name = first_name(thread.latest.sender) or "there"
    paragraphs = [f"Hi {name},"]
    if SAFETY_REASON in routing.reasons:
        paragraphs += [
            "Thank you for letting us know. For your safety, please switch off your "
            "heating and cooling system at the breaker, stop using the device and "
            "don't try to repair it yourself.",
            "We have passed your message to our safety team, who will contact you as "
            "soon as possible.",
        ]
    elif routing.route is Route.privacy:
        paragraphs += [
            "Thank you for your request. We have passed it to our privacy team.",
            "To protect your account, we verify your identity before acting on any "
            "data request: please make sure the request comes from the email address "
            "on your account. The team will follow up with the next steps.",
        ]
    else:
        paragraphs += [
            "Thank you for getting in touch, and we're sorry for the trouble. We have "
            "received your message and passed it to a specialist on our team, who "
            "will review it and reply to you personally.",
        ]
    paragraphs.append(f"Kind regards,\n{org.sign_off}")
    return Draft(
        subject=reply_subject(thread.latest.subject or thread.subject),
        body="\n\n".join(paragraphs),
        citations=[],
    )


def mark_escalated(routing: RoutingDecision, reasons: Iterable[str]) -> RoutingDecision:
    """``routing`` with the escalation reasons appended (deduplicated).

    The route itself is left as the router decided: routing accuracy measures
    the router, and the result's ``status == "escalated"`` records the handoff.
    """
    merged = list(routing.reasons)
    for reason in reasons:
        if reason and reason not in merged:
            merged.append(reason)
    return routing.model_copy(update={"reasons": merged})
