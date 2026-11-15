"""A deterministic zero-LLM baseline provider.

``HeuristicProvider`` answers the agents' structured calls with keyword rules
and templates instead of a model. It is a **baseline**, not a product: the eval
compares the LLM pipeline against it (how much do the model calls buy?), and it
lets the whole service run with no model, no key and no network.

It dispatches on ``task``:

- ``classify``: regex rules over the text inside ``<email>`` pick the category
  and intent, priority, sentiment and flags per the labelling guide;
  confidence is always 0.6.
- ``draft``: a templated reply that quotes the first sentence of the top one or
  two ``<source>`` blocks, each with its ``[chunk_id]`` marker and a matching
  citation.
- ``critique``: approve when the draft cites at least one source, else revise.

Any other task raises ``LLMError``. Every reply validates against the schema
the agent asked for. Calls report zero tokens.
"""

from __future__ import annotations

import html
import re
from collections.abc import Sequence
from typing import Any

from inbox_triage.llm.base import LLMError, LLMProvider, LLMResponse, Usage
from inbox_triage.models import (
    INTENTS_BY_CATEGORY,
    Category,
    Flag,
    Intent,
    Priority,
    Sentiment,
)

CONFIDENCE = 0.6
_F = re.I

# (pattern, weight) per category; the highest total wins, ties go to the
# earlier category in this table.
CATEGORY_RULES: list[tuple[Category, list[tuple[re.Pattern[str], int]]]] = [
    (
        Category.spam,
        [
            (re.compile(r"\bunsubscribe\b", _F), 2),
            (
                re.compile(
                    r"\b(seo|backlinks?|guest posts?|rank (your|on) (site|google))\b",
                    _F,
                ),
                3,
            ),
            (re.compile(r"\b(crypto|bitcoin|forex|investment opportunity)\b", _F), 3),
            (
                re.compile(
                    r"\b(you('ve| have)? won|winner|lottery|prize|gift card)\b", _F
                ),
                3,
            ),
            (re.compile(r"\bclick (here|the link|below)\b", _F), 2),
            (re.compile(r"\b(limited[- ]time offer|act now|exclusive deal)\b", _F), 2),
            (re.compile(r"\b(wire transfer|inheritance|beneficiary)\b", _F), 3),
        ],
    ),
    (
        Category.privacy_request,
        [
            (re.compile(r"\b(gdpr|ccpa)\b", _F), 4),
            (
                re.compile(
                    r"\b(delete|erase|remove) (my|all (of )?my) (data|account|personal)",
                    _F,
                ),
                4,
            ),
            (
                re.compile(
                    r"\b(copy|export) of (all )?my (personal )?(data|information)\b", _F
                ),
                4,
            ),
            (
                re.compile(
                    r"\b(personal (data|information)|right to be forgotten)\b", _F
                ),
                2,
            ),
        ],
    ),
    (
        Category.account_access,
        [
            (re.compile(r"\b(password|passcode)\b", _F), 3),
            (
                re.compile(
                    r"\b(can'?t|cannot|unable to) (log ?in|sign ?in|access my account)\b",
                    _F,
                ),
                3,
            ),
            (re.compile(r"\b(locked out|account (is )?locked)\b", _F), 3),
            (re.compile(r"\b(2fa|two[- ]factor|authenticator)\b", _F), 3),
        ],
    ),
    (
        Category.refund,
        [
            (re.compile(r"\brefund(ed)?\b", _F), 3),
            (re.compile(r"\bmoney back\b", _F), 3),
            (
                re.compile(
                    r"\b(return (it|this|them|the)|send (it|them) back|exchange)\b", _F
                ),
                2,
            ),
            (re.compile(r"\brma\b", _F), 2),
        ],
    ),
    (
        Category.billing,
        [
            (re.compile(r"\bcharged?\b", _F), 2),
            (
                re.compile(
                    r"\b(charged twice|double[- ]charged|duplicate charge)\b", _F
                ),
                3,
            ),
            (re.compile(r"\b(invoice|billing|billed|subscription|renewal)\b", _F), 2),
            (re.compile(r"\bpayment (method|card|failed)\b", _F), 3),
            (re.compile(r"\bcancel\w*\b", _F), 1),
            (re.compile(r"\b(annual|monthly|yearly) plan\b", _F), 2),
        ],
    ),
    (
        Category.shipping,
        [
            (re.compile(r"\b(tracking|track my)\b", _F), 3),
            (
                re.compile(
                    r"\b(package|parcel|delivery|delivered|shipment|shipped|shipping|courier)\b",
                    _F,
                ),
                2,
            ),
            (
                re.compile(
                    r"\b(never arrived|hasn'?t arrived|not (yet )?arrived|didn'?t arrive)\b",
                    _F,
                ),
                3,
            ),
            (re.compile(r"\bwhere is my order\b", _F), 3),
            (re.compile(r"\b(delivery|shipping) address\b", _F), 3),
            (re.compile(r"\barrived (damaged|broken|cracked|smashed)\b", _F), 3),
        ],
    ),
    (
        Category.technical_support,
        [
            (re.compile(r"\b(error( code)?|e\d{1,2})\b", _F), 3),
            (
                re.compile(
                    r"\b(offline|won'?t connect|not connecting|disconnect\w*|wi-?fi)\b",
                    _F,
                ),
                2,
            ),
            (
                re.compile(
                    r"\b(not working|stopped working|doesn'?t work|won'?t (turn on|heat|cool)|blank screen|unresponsive)\b",
                    _F,
                ),
                3,
            ),
            (
                re.compile(
                    r"\b(install(ation|ing)?|set ?up|setting up|wiring|c-wire|wires?)\b",
                    _F,
                ),
                2,
            ),
            (re.compile(r"\b(app|firmware)\b", _F), 1),
            (
                re.compile(
                    r"\b(alexa|google home|apple home|matter|bluetooth|pair(ing)?)\b",
                    _F,
                ),
                2,
            ),
            (
                re.compile(
                    r"\b(overheat\w*|smok(e|ing)|spark\w*|burning|melt\w*)\b", _F
                ),
                3,
            ),
            (re.compile(r"\b(crash(es|ing)?|login loop)\b", _F), 2),
        ],
    ),
    (
        Category.product_question,
        [
            (re.compile(r"\b(compatible|compatibility|work with|works with)\b", _F), 3),
            (re.compile(r"\b(how much|price|pricing|cost)\b", _F), 2),
            (
                re.compile(
                    r"\b(difference between|before (i|we) buy|thinking (of|about) (buying|getting)|planning to buy)\b",
                    _F,
                ),
                3,
            ),
            (re.compile(r"\b(heat pump|boiler|baseboard|furnace)\b", _F), 1),
        ],
    ),
    (
        Category.sales_partnership,
        [
            (
                re.compile(
                    r"\b(bulk|wholesale|\d{2,} units|volume (order|pricing|discount))\b",
                    _F,
                ),
                4,
            ),
            (
                re.compile(
                    r"\b(reseller|partnership|partner program\w*|installer program\w*|distribut\w+)\b",
                    _F,
                ),
                3,
            ),
            (
                re.compile(
                    r"\b(journalist|reporter|press|media|article|interview|podcast)\b",
                    _F,
                ),
                3,
            ),
        ],
    ),
    (
        Category.complaint,
        [
            (
                re.compile(
                    r"\b(disappointed|terrible|awful|worst|unacceptable|complain(t)?|poor (service|quality)|feedback)\b",
                    _F,
                ),
                2,
            ),
        ],
    ),
]

# (pattern, intent) per category: the first match wins, else the default.
INTENT_RULES: dict[Category, tuple[list[tuple[re.Pattern[str], Intent]], Intent]] = {
    Category.billing: (
        [
            (
                re.compile(
                    r"\b(charged (twice|again|after)|double[- ]?charged|duplicate|unrecogni[sz]ed|didn'?t authori[sz]e|don'?t recogni[sz]e|after (i )?cancel)",
                    _F,
                ),
                Intent.dispute_charge,
            ),
            (
                re.compile(
                    r"\b((update|change|new|expired|replace) (my )?(card|payment)|payment method)\b",
                    _F,
                ),
                Intent.update_payment_method,
            ),
            (
                re.compile(
                    r"\b((switch|change|upgrade|downgrade|move) (to|from) (the )?(annual|monthly|yearly)|(annual|monthly|yearly) plan)\b",
                    _F,
                ),
                Intent.change_plan,
            ),
            (re.compile(r"\bcancel\w*\b", _F), Intent.cancel_subscription),
        ],
        Intent.dispute_charge,
    ),
    Category.refund: (
        [(re.compile(r"\b(refund|money back)\b", _F), Intent.request_refund)],
        Intent.return_item,
    ),
    Category.shipping: (
        [
            (
                re.compile(r"\b(damaged|broken|cracked|smashed|crushed|dented)\b", _F),
                Intent.report_damaged_item,
            ),
            (
                re.compile(
                    r"\b(never arrived|hasn'?t arrived|not (yet )?arrived|didn'?t arrive|lost|missing|stuck)\b",
                    _F,
                ),
                Intent.report_lost_package,
            ),
            (re.compile(r"\baddress\b", _F), Intent.change_address),
        ],
        Intent.track_order,
    ),
    Category.technical_support: (
        [
            (
                re.compile(
                    r"\b(app (keeps )?(crash|freez)\w*|login loop|app won'?t (open|load)|in the app|app update)\b",
                    _F,
                ),
                Intent.app_issue,
            ),
            (
                re.compile(
                    r"\b(install\w*|set ?up|setting up|wiring|c-wire|wires|pair(ing)?)\b",
                    _F,
                ),
                Intent.setup_help,
            ),
        ],
        Intent.troubleshoot_device,
    ),
    Category.account_access: (
        [
            (
                re.compile(
                    r"\b(locked|2fa|two[- ]factor|authenticator|new phone|lost my phone)\b",
                    _F,
                ),
                Intent.unlock_account,
            )
        ],
        Intent.reset_password,
    ),
    Category.product_question: (
        [
            (
                re.compile(
                    r"\b(compatib\w*|work with|works with|heat pump|boiler|baseboard|furnace|wiring)\b",
                    _F,
                ),
                Intent.compatibility_question,
            ),
            (
                re.compile(
                    r"\b(price|pricing|cost|how much|discount|cheaper)\b|\$", _F
                ),
                Intent.pricing_question,
            ),
        ],
        Intent.product_info,
    ),
    Category.privacy_request: (
        [
            (
                re.compile(
                    r"\b(delete|deletion|erase|remov\w*|forgotten|close my account)\b",
                    _F,
                ),
                Intent.data_deletion_request,
            )
        ],
        Intent.data_access_request,
    ),
    Category.sales_partnership: (
        [
            (
                re.compile(
                    r"\b(journalist|reporter|press|media|article|interview|podcast|magazine)\b",
                    _F,
                ),
                Intent.press_inquiry,
            ),
            (
                re.compile(r"\b(bulk|wholesale|units|volume|quote for)\b", _F),
                Intent.bulk_order,
            ),
        ],
        Intent.partnership_inquiry,
    ),
    Category.complaint: ([], Intent.complaint),
    Category.spam: ([], Intent.spam),
}

FLAG_RULES: list[tuple[Flag, re.Pattern[str]]] = [
    (
        Flag.legal_threat,
        re.compile(
            r"\b(lawyer|attorney|lawsuit|sue|suing|small claims|legal action|regulator|consumer protection|attorney general|ombudsman)\b",
            _F,
        ),
    ),
    (
        Flag.safety_issue,
        re.compile(
            r"\b(overheat\w*|burning smell|smell(s|ed)? (of |like )?burning|melt(ed|ing)?|spark(s|ing|ed)?|smok(e|ing|ed)|fire|electric(al)? shock|shocked me|scorch\w*)\b",
            _F,
        ),
    ),
    (
        Flag.wants_human,
        re.compile(
            r"\b(manager|supervisor|real person|real human|an actual (person|human)|speak to (someone|a person)|talk to (someone|a person))\b",
            _F,
        ),
    ),
    (
        Flag.chargeback_threat,
        re.compile(
            r"\b(chargeback|charge back|(dispute|report) (it|this|the charge|the transaction) with (my|the) (bank|card)|(call|contact|calling|contacting) my (bank|credit card company|card issuer)|card issuer|credit card company)\b",
            _F,
        ),
    ),
]
_AMOUNT = re.compile(r"\$\s?(\d{1,3}(?:,\d{3})+|\d+)(?:\.\d{1,2})?")
_URGENT = re.compile(
    r"\b(hacked|compromised|someone (else )?(logged|is logged) in|unauthori[sz]ed (login|access)|court date|legal deadline)\b",
    _F,
)
_NO_HEAT = re.compile(
    r"\b(no heat(ing)?|not heating|house is freezing|no (cooling|ac|a/c))\b", _F
)
_VULNERABLE = re.compile(
    r"\b(baby|newborn|infant|elderly|pregnant|medical|below zero|below freezing|heat ?wave|freezing outside)\b",
    _F,
)
_HIGH = re.compile(
    r"\b((completely|totally) (dead|down)|not working at all|stopped working|again|second time|third time|still (not|haven'?t|no)|already (contacted|emailed|wrote)|follow(ing)? up|no response|by (monday|tuesday|wednesday|thursday|friday|saturday|sunday|tomorrow)|asap)\b",
    _F,
)
_ANGRY = re.compile(
    r"!{3,}|\b(ridiculous|unacceptable|furious|outrage\w*|disgust\w*|incompetent|pathetic|scam(mers)?|rip[- ]?off|useless|or else|last chance|final warning)\b",
    _F,
)
_NEGATIVE = re.compile(
    r"\b(disappoint\w*|frustrat\w*|annoy\w*|upset|worried|concerned|unhappy|not happy|fed up|unfortunately|sadly|stressed|inconvenien\w*)\b",
    _F,
)
_POSITIVE = re.compile(
    r"\b(love|great|awesome|fantastic|excellent|amazing|really appreciate|happy with|impressed)\b",
    _F,
)
_ACRONYMS = {
    "GDPR",
    "CCPA",
    "HVAC",
    "UPS",
    "USPS",
    "RMA",
    "ETA",
    "USB",
    "LED",
    "SMS",
    "FAQ",
    "PIN",
    "API",
    "USA",
    "CEO",
    "AC",
}

SUMMARIES: dict[Intent, str] = {
    Intent.dispute_charge: "Disputes a charge they believe is wrong.",
    Intent.update_payment_method: "Wants to update their payment method.",
    Intent.cancel_subscription: "Wants to cancel their subscription.",
    Intent.change_plan: "Wants to change their subscription plan.",
    Intent.request_refund: "Wants a refund.",
    Intent.return_item: "Wants to return or exchange an item.",
    Intent.track_order: "Asks about the status of an order.",
    Intent.report_lost_package: "Reports a package that has not arrived.",
    Intent.report_damaged_item: "Reports an item that arrived damaged.",
    Intent.change_address: "Wants to change a delivery address.",
    Intent.troubleshoot_device: "Needs help with a device that is not working.",
    Intent.setup_help: "Needs help setting up or installing a device.",
    Intent.app_issue: "Reports a problem with the app.",
    Intent.reset_password: "Cannot log in and needs a password reset.",
    Intent.unlock_account: "Is locked out of their account.",
    Intent.product_info: "Asks how a product works.",
    Intent.compatibility_question: "Asks whether a product is compatible with their system.",
    Intent.pricing_question: "Asks about prices.",
    Intent.data_access_request: "Asks for a copy of their personal data.",
    Intent.data_deletion_request: "Asks for their account and data to be deleted.",
    Intent.complaint: "Complains about their experience.",
    Intent.bulk_order: "Asks about a bulk order.",
    Intent.partnership_inquiry: "Asks about a partnership.",
    Intent.press_inquiry: "A press or media inquiry.",
    Intent.spam: "Unsolicited message, not a support request.",
}

_EMAIL_BLOCK = re.compile(r"<email>\n(.*?)\n</email>", re.S)
_SOURCE_BLOCK = re.compile(
    r'<source id="([^"]*)" title="([^"]*)"[^>]*>\n(.*?)\n</source>', re.S
)
_DRAFT_BLOCK = re.compile(r"<draft>\n(.*?)\n</draft>", re.S)
_CITATIONS_BLOCK = re.compile(r"<citations>\n(.*?)\n</citations>", re.S)
ESCALATION_PREFIX = "escalation-policy"


def _last(pattern: re.Pattern[str], text: str) -> str:
    found = pattern.findall(text)
    return found[-1] if found else ""


def _line_value(prompt: str, label: str) -> str:
    m = re.search(rf"^- {re.escape(label)}:\s*(.*)$", prompt, re.M)
    return m.group(1).strip() if m else ""


# --------------------------------------------------------------------------- #
# classify
# --------------------------------------------------------------------------- #


def _category(text: str) -> Category:
    best, best_score = Category.product_question, 0
    for category, rules in CATEGORY_RULES:
        score = sum(weight for pattern, weight in rules if pattern.search(text))
        if score > best_score:
            best, best_score = category, score
    return best


def _intent(category: Category, text: str) -> Intent:
    rules, default = INTENT_RULES[category]
    for pattern, intent in rules:
        if pattern.search(text):
            return intent
    return default


def _flags(category: Category, text: str) -> list[Flag]:
    if category is Category.spam:
        return []
    flags = [flag for flag, pattern in FLAG_RULES if pattern.search(text)]
    if category in (Category.billing, Category.refund):
        amounts = [float(m.group(1).replace(",", "")) for m in _AMOUNT.finditer(text)]
        if any(a > 500 for a in amounts):
            flags.append(Flag.high_value_dispute)
    return [f for f in Flag if f in flags]  # canonical order


def _sentiment(text: str, flags: Sequence[Flag]) -> Sentiment:
    shouting = [w for w in re.findall(r"\b[A-Z]{3,}\b", text) if w not in _ACRONYMS]
    if (
        _ANGRY.search(text)
        or len(shouting) >= 3
        or Flag.legal_threat in flags
        or Flag.chargeback_threat in flags
    ):
        return Sentiment.angry
    if _NEGATIVE.search(text):
        return Sentiment.negative
    if _POSITIVE.search(text):
        return Sentiment.positive
    return Sentiment.neutral


def _priority(
    category: Category, intent: Intent, text: str, flags: Sequence[Flag]
) -> Priority:
    if category is Category.spam:
        return Priority.low
    if (
        Flag.safety_issue in flags
        or _URGENT.search(text)
        or (_NO_HEAT.search(text) and _VULNERABLE.search(text))
    ):
        return Priority.urgent
    if intent is Intent.dispute_charge or _HIGH.search(text) or _NO_HEAT.search(text):
        return Priority.high
    if category in (
        Category.product_question,
        Category.sales_partnership,
        Category.complaint,
    ):
        return Priority.low
    return Priority.normal


def heuristic_classification(email_text: str) -> dict[str, Any]:
    category = _category(email_text)
    intent = _intent(category, email_text)
    if intent not in INTENTS_BY_CATEGORY[category]:  # defensive: tables disagree
        intent = INTENTS_BY_CATEGORY[category][0]
    flags = _flags(category, email_text)
    return {
        "category": category.value,
        "intent": intent.value,
        "priority": _priority(category, intent, email_text, flags).value,
        "sentiment": _sentiment(email_text, flags).value,
        "flags": [f.value for f in flags],
        "summary": SUMMARIES[intent],
        "confidence": CONFIDENCE,
    }


# --------------------------------------------------------------------------- #
# draft
# --------------------------------------------------------------------------- #


def first_sentence(text: str, *, limit: int = 280) -> str:
    """The first real sentence of a passage (headings and list markers skipped)."""
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        line = re.sub(r"^([-*+]|\d+[.)])\s+", "", line)
        for sentence in re.split(r"(?<=[.!?])\s+", line):
            sentence = sentence.strip()
            if len(sentence.split()) >= 4:
                return (
                    sentence
                    if len(sentence) <= limit
                    else sentence[:limit].rsplit(" ", 1)[0]
                )
    return ""


def heuristic_draft(prompt: str) -> dict[str, Any]:
    sources = [
        (html.unescape(cid), html.unescape(text))
        for cid, _title, text in _SOURCE_BLOCK.findall(prompt)
    ]
    escalated = _line_value(prompt, "Route").endswith("yes")
    chosen = sources[:2]
    if escalated:
        policy = next((s for s in sources if s[0].startswith(ESCALATION_PREFIX)), None)
        if policy is not None and policy not in chosen:
            chosen = [*chosen[:1], policy]
    name = _line_value(prompt, "Customer first name")
    if not name or name.startswith("unknown"):
        name = "there"
    signoff = _line_value(prompt, "Sign off as") or "The Support Team"
    subject = _line_value(prompt, "Reply subject") or "Re: your support request"

    paragraphs = [f"Hi {name},", "Thank you for getting in touch."]
    citations = []
    for chunk_id, text in chosen:
        sentence = first_sentence(text)
        if sentence:
            paragraphs.append(f"{sentence} [{chunk_id}]")
            citations.append({"chunk_id": chunk_id, "quote": sentence})
    if escalated or not citations:
        paragraphs.append(
            "A specialist will review your message and follow up with you."
        )
    paragraphs.append(f"Kind regards,\n{signoff}")
    return {"subject": subject, "body": "\n\n".join(paragraphs), "citations": citations}


# --------------------------------------------------------------------------- #
# critique
# --------------------------------------------------------------------------- #


def heuristic_critique(prompt: str) -> dict[str, Any]:
    listed = _last(_CITATIONS_BLOCK, prompt)
    cited = [line for line in listed.splitlines() if line.startswith("- [")]
    if not cited:
        cited = re.findall(r"\[[^\]\s]+#\d+\]", _last(_DRAFT_BLOCK, prompt))
    ok = bool(cited)
    return {
        "verdict": "approve" if ok else "revise",
        "grounded": ok,
        "pii_leak": False,
        "tone_ok": True,
        "policy_ok": True,
        "issues": []
        if ok
        else [{"kind": "groundedness", "detail": "the draft cites no source"}],
    }


class HeuristicProvider(LLMProvider):
    """Deterministic zero-LLM baseline (see the module docstring)."""

    name = "heuristic"
    is_llm = False  # rule-based: not counted as LLM calls
    EXPECTED_SCHEMAS = {
        "classify": "Classification",
        "draft": "Draft",
        "critique": "CriticReport",
    }

    def __init__(self, *, model: str = "heuristic", max_concurrency: int = 64) -> None:
        super().__init__(model=model, max_concurrency=max_concurrency)

    async def _complete(
        self, *, task: str, system: str, prompt: str, schema: dict | None, model: str
    ) -> LLMResponse:
        expected = self.EXPECTED_SCHEMAS.get(task)
        if expected is None:
            raise LLMError(f"the heuristic baseline has no rule for task {task!r}")
        if schema is not None and schema.get("title") not in (None, expected):
            raise LLMError(
                f"the heuristic baseline answers {task!r} with {expected}, "
                f"not {schema.get('title')}"
            )
        data: dict[str, Any]
        if task == "classify":
            data = heuristic_classification(_last(_EMAIL_BLOCK, prompt) or prompt)
        elif task == "draft":
            data = heuristic_draft(prompt)
        else:
            data = heuristic_critique(prompt)
        return LLMResponse(
            text="",
            data=data if schema is not None else None,
            usage=Usage(),
            model=model,
        )
