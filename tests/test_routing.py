from inbox_triage.models import Category, Flag, Priority, Route, Sentiment
from inbox_triage.routing import CATEGORY_ROUTES, route_policy


def test_every_category_has_a_route():
    assert set(CATEGORY_ROUTES) == set(Category)


def test_spam_gets_no_reply():
    d = route_policy("spam", "neutral", "low")
    assert d.route is Route.spam and not d.draft_reply and not d.escalate


def test_category_picks_team_queue():
    assert route_policy("refund", "negative", "normal").route is Route.billing
    assert route_policy("shipping", "neutral", "high").route is Route.logistics
    assert route_policy("account_access", "neutral", "high").route is Route.support
    assert route_policy("product_question", "positive", "low").route is Route.sales
    assert route_policy("privacy_request", "neutral", "normal").route is Route.privacy


def test_any_flag_escalates_with_reasons():
    d = route_policy(
        Category.billing, Sentiment.negative, Priority.high, [Flag.chargeback_threat]
    )
    assert d.route is Route.human_review and d.escalate
    assert d.reasons == ["chargeback threatened"]


def test_angry_and_urgent_escalates_but_angry_alone_does_not():
    assert route_policy("complaint", "angry", "urgent").route is Route.human_review
    assert route_policy("complaint", "angry", "high").route is Route.support


def test_spam_wins_over_flags():
    assert route_policy("spam", "angry", "urgent", ["legal_threat"]).route is Route.spam
