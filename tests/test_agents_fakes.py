"""Shared fakes for the agent, graph, pipeline and observability tests.

No tests live here: other test modules import these helpers. Everything is
in memory: a word-overlap retriever, a tiny knowledge base, canned replies for
``ScriptedProvider``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any

from inbox_triage.agents.prompts import Organisation
from inbox_triage.models import EmailMessage, EmailThread, KBChunk, RetrievedChunk

ORG = Organisation(name="Acme Climate", signoff="The Acme Support Team")
SUPPORT = "Acme Support <support@acme.example>"
CUSTOMER = "Ann Example <ann@example.com>"

KB = [
    KBChunk(
        chunk_id="refund-policy#0",
        doc_id="refund-policy",
        title="Refund policy › Devices",
        source="policy",
        text="## Devices\n\nDevices get a full refund within 30 days of delivery, "
        "once the return is received. Refunds reach the original payment method "
        "in 5-10 business days.",
    ),
    KBChunk(
        chunk_id="billing#0",
        doc_id="billing",
        title="Billing › Duplicate charges",
        source="policy",
        text="## Duplicate charges\n\nDuplicate or unexpected charges are "
        "investigated within 3 business days and refunded if confirmed.",
    ),
    KBChunk(
        chunk_id="escalation-policy#1",
        doc_id="escalation-policy",
        title="Escalation policy › Who handles it",
        source="policy",
        text="## Who handles each escalation\n\nLegal threats go to the legal team "
        "(legal@acme.example); a specialist replies within 1 business day.",
    ),
    KBChunk(
        chunk_id="safety#0",
        doc_id="safety",
        title="Safety",
        source="policy",
        text="## Safety\n\nIf the device overheats or smells of burning, switch off "
        "the system at the breaker and stop using it.",
    ),
    KBChunk(
        chunk_id="resolved-007#0",
        doc_id="resolved-007",
        title="Resolved: lost package",
        source="resolved_thread",
        text="Customer: my package never arrived.\n\nAgent reply: We opened a "
        "carrier trace and shipped a replacement to 12 Birch Lane.",
    ),
]

_WORD = re.compile(r"\w+")


class FakeRetriever:
    """Ranks chunks by word overlap with the query; records every query."""

    def __init__(self, chunks: Iterable[KBChunk] = KB) -> None:
        self.chunks = list(chunks)
        self.queries: list[str] = []

    def search(self, query: str, k: int = 5) -> list[RetrievedChunk]:
        self.queries.append(query)
        words = set(_WORD.findall(query.lower()))
        scored = sorted(
            (
                (len(words & set(_WORD.findall(f"{c.title} {c.text}".lower()))), -i, c)
                for i, c in enumerate(self.chunks)
            ),
            key=lambda t: (t[0], t[1]),
            reverse=True,
        )
        return [
            RetrievedChunk(chunk=c, score=float(score), bm25_rank=rank)
            for rank, (score, _, c) in enumerate(scored[:k], 1)
        ]

    def add_chunks(self, chunks: list[KBChunk]) -> None:
        self.chunks.extend(chunks)


def message(
    body: str,
    *,
    id: str = "e1",
    subject: str = "Charged twice this month",
    sender: str = CUSTOMER,
    thread_id: str = "t1",
    clean: bool = True,
) -> EmailMessage:
    return EmailMessage(
        id=id,
        thread_id=thread_id,
        sender=sender,
        to=SUPPORT,
        subject=subject,
        body=body,
        clean_body=body if clean else "",
    )


def thread(*messages: EmailMessage) -> EmailThread:
    return EmailThread(
        thread_id=messages[-1].thread_id or messages[-1].id,
        subject=messages[0].subject,
        messages=list(messages),
    )


BILLING_BODY = "Hi, I was charged twice for my subscription this month. Please fix it."


def classification(
    category: str = "billing",
    intent: str = "dispute_charge",
    *,
    priority: str = "high",
    sentiment: str = "negative",
    flags: Iterable[str] = (),
    confidence: float = 0.9,
    summary: str = "Wants a duplicate charge investigated.",
) -> dict[str, Any]:
    return {
        "category": category,
        "intent": intent,
        "priority": priority,
        "sentiment": sentiment,
        "flags": list(flags),
        "summary": summary,
        "confidence": confidence,
    }


SIGN_OFF = "Kind regards,\nThe Acme Support Team"

DRAFT_OK: dict[str, Any] = {
    "subject": "Re: Charged twice this month",
    "body": "Hi Ann,\n\nSorry about the double charge. Duplicate charges are "
    "investigated within 3 business days and refunded if confirmed [billing#0].\n\n"
    + SIGN_OFF,
    "citations": [
        {
            "chunk_id": "billing#0",
            "quote": "Duplicate or unexpected charges are investigated within 3 "
            "business days",
        }
    ],
}

HOLDING_DRAFT: dict[str, Any] = {
    "subject": "Re: Charged twice this month",
    "body": "Hi Ann,\n\nThank you for your message. A specialist will reply within "
    "1 business day [escalation-policy#1].\n\n" + SIGN_OFF,
    "citations": [
        {
            "chunk_id": "escalation-policy#1",
            "quote": "a specialist replies within 1 business day",
        }
    ],
}

NO_CLAIMS_DRAFT: dict[str, Any] = {
    "subject": "Re: Charged twice this month",
    "body": "Hi Ann,\n\nThanks for reaching out. A specialist will look into this "
    "and follow up with you.\n\n" + SIGN_OFF,
    "citations": [],
}


def report(verdict: str = "approve", *, issues: Iterable[tuple[str, str]] = ()) -> dict:
    ok = verdict == "approve"
    return {
        "verdict": verdict,
        "grounded": ok,
        "pii_leak": False,
        "tone_ok": True,
        "policy_ok": True,
        "issues": [{"kind": k, "detail": d} for k, d in issues],
    }


APPROVE = report("approve")
REVISE = report("revise", issues=[("tone", "too curt; acknowledge the frustration")])
ESCALATE = report("escalate", issues=[("groundedness", "sources don't cover this")])


def happy_replies(**overrides: Any) -> dict[str, Any]:
    replies: dict[str, Any] = {
        "classify": classification(),
        "draft": DRAFT_OK,
        "critique": APPROVE,
    }
    replies.update(overrides)
    return replies
