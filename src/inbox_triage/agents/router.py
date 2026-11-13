"""The router: the rule table in ``routing.route_policy`` plus a confidence guard.

No LLM call. A classification the classifier itself isn't sure about goes to a
human instead of being acted on (spam included: an unsure "spam" is not
silently dropped).
"""

from __future__ import annotations

from inbox_triage.models import Classification, Route, RoutingDecision
from inbox_triage.routing import route_policy

LOW_CONFIDENCE = "low classifier confidence"


def route(classification: Classification, *, min_confidence: float) -> RoutingDecision:
    decision = route_policy(
        classification.category,
        classification.sentiment,
        classification.priority,
        classification.flags,
    )
    if classification.confidence >= min_confidence:
        return decision
    reasons = [LOW_CONFIDENCE]
    if decision.escalate:
        reasons += decision.reasons
    return RoutingDecision(
        route=Route.human_review, escalate=True, reasons=reasons, draft_reply=True
    )
