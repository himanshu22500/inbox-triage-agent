"""Typed contracts shared by every stage: emails, labels, retrieval, drafts.

Every agent returns one of these Pydantic models, so a malformed LLM reply fails
validation at the boundary instead of flowing downstream. The label vocabularies
(``Category``, ``Intent``...) are also the eval set's label space.
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, Field

# --------------------------------------------------------------------------- #
# Label vocabularies
# --------------------------------------------------------------------------- #


class Category(StrEnum):
    billing = "billing"
    refund = "refund"
    shipping = "shipping"
    technical_support = "technical_support"
    account_access = "account_access"
    product_question = "product_question"
    privacy_request = "privacy_request"
    complaint = "complaint"
    sales_partnership = "sales_partnership"
    spam = "spam"


class Intent(StrEnum):
    # billing
    dispute_charge = "dispute_charge"
    update_payment_method = "update_payment_method"
    cancel_subscription = "cancel_subscription"
    change_plan = "change_plan"
    # refund
    request_refund = "request_refund"
    return_item = "return_item"
    # shipping
    track_order = "track_order"
    report_lost_package = "report_lost_package"
    report_damaged_item = "report_damaged_item"
    change_address = "change_address"
    # technical_support
    troubleshoot_device = "troubleshoot_device"
    setup_help = "setup_help"
    app_issue = "app_issue"
    # account_access
    reset_password = "reset_password"
    unlock_account = "unlock_account"
    # product_question
    product_info = "product_info"
    compatibility_question = "compatibility_question"
    pricing_question = "pricing_question"
    # privacy_request
    data_access_request = "data_access_request"
    data_deletion_request = "data_deletion_request"
    # complaint
    complaint = "complaint"
    # sales_partnership
    bulk_order = "bulk_order"
    partnership_inquiry = "partnership_inquiry"
    press_inquiry = "press_inquiry"
    # spam
    spam = "spam"


# Which intents belong to which category (used by prompts, the heuristic
# baseline and the dataset checker).
INTENTS_BY_CATEGORY: dict[Category, tuple[Intent, ...]] = {
    Category.billing: (
        Intent.dispute_charge,
        Intent.update_payment_method,
        Intent.cancel_subscription,
        Intent.change_plan,
    ),
    Category.refund: (Intent.request_refund, Intent.return_item),
    Category.shipping: (
        Intent.track_order,
        Intent.report_lost_package,
        Intent.report_damaged_item,
        Intent.change_address,
    ),
    Category.technical_support: (
        Intent.troubleshoot_device,
        Intent.setup_help,
        Intent.app_issue,
    ),
    Category.account_access: (Intent.reset_password, Intent.unlock_account),
    Category.product_question: (
        Intent.product_info,
        Intent.compatibility_question,
        Intent.pricing_question,
    ),
    Category.privacy_request: (
        Intent.data_access_request,
        Intent.data_deletion_request,
    ),
    Category.complaint: (Intent.complaint,),
    Category.sales_partnership: (
        Intent.bulk_order,
        Intent.partnership_inquiry,
        Intent.press_inquiry,
    ),
    Category.spam: (Intent.spam,),
}


class Priority(StrEnum):
    low = "low"
    normal = "normal"
    high = "high"
    urgent = "urgent"


class Sentiment(StrEnum):
    positive = "positive"
    neutral = "neutral"
    negative = "negative"
    angry = "angry"


class Flag(StrEnum):
    """Signals that force a human into the loop (see ``routing.route_policy``)."""

    legal_threat = "legal_threat"  # lawyer, lawsuit, regulator, small claims
    safety_issue = "safety_issue"  # overheating, smoke, fire, sparks, shock
    wants_human = "wants_human"  # explicitly asks for a manager / a person
    high_value_dispute = "high_value_dispute"  # disputed amount over $500
    chargeback_threat = "chargeback_threat"  # will dispute with bank / card issuer


class Route(StrEnum):
    billing = "billing"
    logistics = "logistics"
    support = "support"
    sales = "sales"
    privacy = "privacy"
    human_review = "human_review"
    spam = "spam"


# --------------------------------------------------------------------------- #
# Email and threads
# --------------------------------------------------------------------------- #


class EmailMessage(BaseModel):
    """One message, normalised from .eml / mbox / IMAP / the eval set."""

    id: str  # stable id (eval id, or a hash of Message-ID)
    message_id: str = ""  # RFC 5322 Message-ID, with angle brackets
    in_reply_to: str = ""
    references: list[str] = Field(default_factory=list)
    thread_id: str = ""
    sender: str = ""  # "Name <addr>" as written
    to: str = ""
    subject: str = ""
    date: datetime | None = None
    body: str = ""  # raw text body (quoted history and signature included)
    clean_body: str = ""  # latest message only: quotes and signature stripped


class EmailThread(BaseModel):
    """A conversation, oldest message first. The last message is the one to triage."""

    thread_id: str
    subject: str = ""
    messages: list[EmailMessage]

    @property
    def latest(self) -> EmailMessage:
        return self.messages[-1]


# --------------------------------------------------------------------------- #
# Agent outputs
# --------------------------------------------------------------------------- #


class Classification(BaseModel):
    intent: Intent
    category: Category
    priority: Priority
    sentiment: Sentiment
    flags: list[Flag] = Field(default_factory=list)
    summary: str = Field(description="One sentence: what the customer wants.")
    confidence: float = Field(ge=0.0, le=1.0, default=0.8)


class RoutingDecision(BaseModel):
    route: Route
    escalate: bool  # True when a human must handle it (route == human_review)
    reasons: list[str] = Field(default_factory=list)
    draft_reply: bool = True  # spam gets no draft


class KBChunk(BaseModel):
    """A retrievable passage of the knowledge base."""

    chunk_id: str  # stable citation id, e.g. "refund-policy#2"
    doc_id: str  # e.g. "refund-policy" or "resolved-017"
    title: str
    source: str  # "policy" | "faq" | "resolved_thread" | "feedback"
    text: str


class RetrievedChunk(BaseModel):
    chunk: KBChunk
    score: float  # fused score (higher is better)
    bm25_rank: int | None = None  # 1-based rank in each list, None if absent
    dense_rank: int | None = None


class Citation(BaseModel):
    chunk_id: str
    quote: str = Field(description="Short span from the chunk that supports a claim.")


class Draft(BaseModel):
    subject: str
    body: str
    citations: list[Citation] = Field(default_factory=list)
    revision: int = 0  # 0 = first draft, 1 = after one critic round...


class CriticIssue(BaseModel):
    kind: str  # "groundedness" | "pii" | "tone" | "policy" | "citation"
    detail: str


class CriticVerdict(StrEnum):
    approve = "approve"  # ready for the approval queue
    revise = "revise"  # send back to the drafter with the issues
    escalate = "escalate"  # a human must take over


class CriticReport(BaseModel):
    verdict: CriticVerdict
    grounded: bool
    pii_leak: bool
    tone_ok: bool
    policy_ok: bool
    issues: list[CriticIssue] = Field(default_factory=list)


class StepMetric(BaseModel):
    """One agent step, as recorded by the tracer."""

    step: str
    latency_ms: float
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0


class TriageResult(BaseModel):
    email_id: str
    thread_id: str = ""
    classification: Classification | None = None
    routing: RoutingDecision | None = None
    retrieved: list[RetrievedChunk] = Field(default_factory=list)
    draft: Draft | None = None
    critic: CriticReport | None = None
    critic_rounds: int = 0
    status: str = "pending"  # "queued" | "escalated" | "spam" | "error"
    error: str = ""
    steps: list[StepMetric] = Field(default_factory=list)
    latency_ms: float = 0.0
    llm_calls: int = 0
    llm_cache_hits: int = 0  # of llm_calls, answered from the response cache
    input_tokens: int = 0
    output_tokens: int = 0
