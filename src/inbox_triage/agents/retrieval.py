"""The retrieval agent: build a search query from the triage labels and the
email, then fetch knowledge-base passages.

The query is the classifier's summary, the subject and the cleaned latest
message, plus a few expansion terms for the category, intent and flags (they
pull in the policy vocabulary customers rarely use). Escalated emails also get
the escalation policy, so the holding reply can cite who follows up and when.
"""

from __future__ import annotations

from collections.abc import Sequence

from inbox_triage.agents.text import message_text, one_line, truncate
from inbox_triage.models import (
    Category,
    Classification,
    EmailThread,
    Flag,
    Intent,
    RetrievedChunk,
)
from inbox_triage.rag.base import Retriever

ESCALATION_DOC_ID = "escalation-policy"
ESCALATION_QUERY = (
    "escalation policy holding reply specialist follow up legal safety manager "
    "dispute chargeback"
)
QUERY_CHARS = 1200

CATEGORY_TERMS: dict[Category, str] = {
    Category.billing: "billing subscription charge payment invoice",
    Category.refund: "refund policy return window",
    Category.shipping: "shipping delivery tracking carrier",
    Category.technical_support: "troubleshooting error code restart device",
    Category.account_access: "account security password reset locked login",
    Category.product_question: "product compatibility price features",
    Category.privacy_request: "privacy data request identity verification",
    Category.complaint: "complaint feedback apology",
    Category.sales_partnership: "business bulk orders partners press",
    Category.spam: "",
}

INTENT_TERMS: dict[Intent, str] = {
    Intent.dispute_charge: "duplicate unexpected charge investigated refunded",
    Intent.update_payment_method: "update payment method card",
    Intent.cancel_subscription: "cancel subscription renewal",
    Intent.change_plan: "change plan monthly annual",
    Intent.request_refund: "refund eligibility days original payment method",
    Intent.return_item: "return exchange RMA label",
    Intent.track_order: "order status tracking link dispatch",
    Intent.report_lost_package: "lost package carrier trace replacement",
    Intent.report_damaged_item: "damaged on arrival photos replacement",
    Intent.change_address: "change delivery address before shipping",
    Intent.troubleshoot_device: "troubleshooting restart reset error",
    Intent.setup_help: "setup installation wiring compatibility",
    Intent.app_issue: "app known issue update version",
    Intent.reset_password: "password reset link",
    Intent.unlock_account: "locked account two-factor verification",
    Intent.compatibility_question: "compatibility works with system",
    Intent.pricing_question: "price plans cost",
    Intent.data_access_request: "data access export request",
    Intent.data_deletion_request: "data deletion account removal",
    Intent.bulk_order: "bulk order discount quote",
    Intent.partnership_inquiry: "partner programme installer reseller",
    Intent.press_inquiry: "press media contact",
}

FLAG_TERMS: dict[Flag, str] = {
    Flag.legal_threat: "legal team escalation",
    Flag.safety_issue: "safety overheating breaker safety team",
    Flag.wants_human: "specialist escalation",
    Flag.high_value_dispute: "manager approval over $500",
    Flag.chargeback_threat: "chargeback dispute",
}


def build_query(thread: EmailThread, classification: Classification) -> str:
    latest = thread.latest
    expansion = [
        CATEGORY_TERMS.get(classification.category, ""),
        INTENT_TERMS.get(classification.intent, ""),
        *(FLAG_TERMS.get(f, "") for f in classification.flags),
    ]
    parts = [
        classification.summary,
        one_line(latest.subject or thread.subject),
        truncate(message_text(latest), QUERY_CHARS),
        " ".join(t for t in expansion if t),
    ]
    return "\n".join(p for p in parts if p.strip())


def _is_escalation(chunk: RetrievedChunk) -> bool:
    c = chunk.chunk
    return c.doc_id == ESCALATION_DOC_ID or c.chunk_id.startswith(
        ESCALATION_DOC_ID + "#"
    )


def dedupe(chunks: Sequence[RetrievedChunk]) -> list[RetrievedChunk]:
    seen: set[str] = set()
    out: list[RetrievedChunk] = []
    for c in chunks:
        if c.chunk.chunk_id not in seen:
            seen.add(c.chunk.chunk_id)
            out.append(c)
    return out


def retrieve(
    retriever: Retriever, query: str, k: int, *, escalate: bool = False
) -> list[RetrievedChunk]:
    """Top ``k`` passages for ``query``; with ``escalate``, plus the best
    escalation-policy passage when the main query missed it."""
    results = dedupe(retriever.search(query, k=k))
    if escalate and not any(_is_escalation(r) for r in results):
        extra = next(
            (
                r
                for r in retriever.search(ESCALATION_QUERY, k=max(k, 5))
                if _is_escalation(r)
            ),
            None,
        )
        if extra is not None:
            results = dedupe([*results, extra])
    return results
