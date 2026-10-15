"""The routing policy: classifier labels and flags -> a queue.

A rule table rather than another LLM call: it is auditable, free, and has no
variance. The eval set's gold routes are written by the same table
(``scripts/check_labels.py`` verifies that), so routing accuracy measures how
well the classifier recovers the labels the policy depends on.

Rules, in order:

1. ``spam`` goes to the spam queue and gets no reply.
2. A human must handle it (``human_review``) when any flag is raised (legal
   threat, safety issue, wants a human, high-value dispute, chargeback threat),
   or the customer is angry *and* the matter is urgent.
3. Otherwise the category picks the team queue.
"""

from __future__ import annotations

from collections.abc import Iterable

from inbox_triage.models import (
    Category,
    Flag,
    Priority,
    Route,
    RoutingDecision,
    Sentiment,
)

CATEGORY_ROUTES: dict[Category, Route] = {
    Category.billing: Route.billing,
    Category.refund: Route.billing,
    Category.shipping: Route.logistics,
    Category.technical_support: Route.support,
    Category.account_access: Route.support,
    Category.complaint: Route.support,
    Category.product_question: Route.sales,
    Category.sales_partnership: Route.sales,
    Category.privacy_request: Route.privacy,
    Category.spam: Route.spam,
}

FLAG_REASONS: dict[Flag, str] = {
    Flag.legal_threat: "legal threat",
    Flag.safety_issue: "possible safety hazard",
    Flag.wants_human: "customer asked for a person",
    Flag.high_value_dispute: "disputed amount over $500",
    Flag.chargeback_threat: "chargeback threatened",
}


def route_policy(
    category: Category | str,
    sentiment: Sentiment | str,
    priority: Priority | str,
    flags: Iterable[Flag | str] = (),
) -> RoutingDecision:
    """Apply the routing rules. Accepts enum members or their string values."""
    category = Category(category)
    sentiment = Sentiment(sentiment)
    priority = Priority(priority)
    raised = [Flag(f) for f in flags]

    if category is Category.spam:
        return RoutingDecision(
            route=Route.spam, escalate=False, reasons=["spam"], draft_reply=False
        )

    reasons = [FLAG_REASONS[f] for f in Flag if f in raised]
    if sentiment is Sentiment.angry and priority is Priority.urgent:
        reasons.append("angry and urgent")
    if reasons:
        return RoutingDecision(route=Route.human_review, escalate=True, reasons=reasons)

    route = CATEGORY_ROUTES[category]
    return RoutingDecision(
        route=route, escalate=False, reasons=[f"category {category}"]
    )
