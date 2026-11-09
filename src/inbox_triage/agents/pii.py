"""Deterministic PII detectors and the draft leak check.

Pattern matching, not NER: it catches the well-formed, high-risk identifiers
(email addresses, phone numbers, card numbers, US SSNs, street addresses) and
leaves names and free-form details to the critic's LLM review. Order numbers
(``HL-104233``) and the last 4 digits of a card don't match any detector.

``find_pii_leaks`` reports what a draft contains that the customer didn't
disclose themselves: a reply may repeat the customer's own email address, never
a neighbour's address from a past ticket. Card numbers and SSNs always count:
a reply never needs to echo one. Reports are masked so the leak itself isn't
copied into issue lists, logs or the database.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

EMAIL_RE = re.compile(
    r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}"
)
# 555-0142, 212-555-0142, (212) 555-0142, +1 212 555 0142
PHONE_RE = re.compile(
    r"(?<![\w-])(?:\+1[\s.-]?|1[\s.-])?(?:\(\d{3}\)\s?|\d{3}[\s.-])?\d{3}[\s.-]\d{4}(?![\w-])"
)
CARD_RE = re.compile(r"(?<![\d-])(?:\d[ -]?){12,18}\d(?![\d-])")
SSN_RE = re.compile(r"(?<![\d-])\d{3}-\d{2}-\d{4}(?![\d-])")
_SUFFIXES = {
    "street": "st",
    "avenue": "ave",
    "road": "rd",
    "boulevard": "blvd",
    "lane": "ln",
    "drive": "dr",
    "court": "ct",
    "way": "way",
    "place": "pl",
    "terrace": "ter",
    "circle": "cir",
    "parkway": "pkwy",
    "highway": "hwy",
}
_SUFFIX_ALT = "|".join(
    sorted(
        {w.capitalize() for pair in _SUFFIXES.items() for w in pair},
        key=len,
        reverse=True,
    )
)
ADDRESS_RE = re.compile(
    rf"\b\d{{1,5}}\s+(?:[A-Z0-9][\w'.-]*\s+){{1,3}}?(?:{_SUFFIX_ALT})\b\.?"
)

_SECRET_TERMS = re.compile(
    r"\b(password|passcode|full card number|(?:credit |debit )?card number|"
    r"cvv|cvc|security code)\b",
    re.I,
)
_REQUEST_VERBS = re.compile(
    r"\b(send|provide|share|tell|give|reply with|respond with|confirm|include|enter|"
    r"type|email|forward|let us know|need|require|what is|what's)\b",
    re.I,
)
_NEGATION = re.compile(
    r"\b(never|not|no need|don't|do not|won't|will not)\b|n't\b", re.I
)
_LAST4 = re.compile(r"\blast (4|four)\b", re.I)


@dataclass(frozen=True)
class PIIMatch:
    kind: str  # "email" | "phone" | "card" | "ssn" | "address"
    value: str
    start: int
    end: int


def luhn_ok(digits: str) -> bool:
    """The Luhn checksum every real payment card number passes."""
    if not digits.isdigit() or len(set(digits)) == 1:
        return False
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def _digits(text: str) -> str:
    return re.sub(r"\D", "", text)


def find_pii(text: str) -> list[PIIMatch]:
    """Every detected identifier in ``text``, in order of appearance."""
    found: list[PIIMatch] = []

    def free(start: int, end: int) -> bool:
        return all(end <= m.start or start >= m.end for m in found)

    for m in CARD_RE.finditer(text):
        digits = _digits(m.group())
        if 13 <= len(digits) <= 19 and luhn_ok(digits):
            found.append(PIIMatch("card", m.group(), m.start(), m.end()))
    for kind, pattern in (
        ("ssn", SSN_RE),
        ("email", EMAIL_RE),
        ("phone", PHONE_RE),
        ("address", ADDRESS_RE),
    ):
        for m in pattern.finditer(text):
            if free(m.start(), m.end()):
                found.append(PIIMatch(kind, m.group().rstrip("."), m.start(), m.end()))
    return sorted(found, key=lambda m: m.start)


def _phone_key(value: str) -> str:
    return _digits(value)[-7:]


def _normalise_address(text: str) -> str:
    words = re.sub(r"[^\w\s]", " ", text.lower()).split()
    return " ".join(_SUFFIXES.get(w, w) for w in words)


def mask(match: PIIMatch) -> str:
    """A description of a match that doesn't reveal the identifier."""
    if match.kind == "email":
        local, _, domain = match.value.partition("@")
        return f"email address {local[:1]}***@{domain}"
    if match.kind == "address":
        street = " ".join(match.value.split()[1:])
        return f"street address on {street}"
    label = {"phone": "phone number", "card": "full card number", "ssn": "SSN"}
    return f"{label.get(match.kind, match.kind)} ending {_digits(match.value)[-4:]}"


def find_pii_leaks(
    draft_text: str,
    customer_text: str,
    *,
    allowed_text: str = "",
    allowed_domains: Iterable[str] = (),
) -> list[str]:
    """Masked descriptions of personal details in ``draft_text`` that are not
    the customer's own.

    ``customer_text`` is what the customer wrote (bodies, sender header);
    ``allowed_text`` is published material whose contacts may be repeated
    (policy pages); ``allowed_domains`` are the organisation's email domains.
    Card numbers and SSNs are always reported.
    """
    known = f"{customer_text}\n{allowed_text}"
    known_lower = known.lower()
    known_phones = {_phone_key(m.value) for m in find_pii(known) if m.kind == "phone"}
    known_addresses = _normalise_address(known)
    domains = {d.lower().lstrip("@") for d in allowed_domains if d}

    leaks: list[str] = []
    for m in find_pii(draft_text):
        if m.kind == "email":
            address = m.value.lower()
            domain = address.rpartition("@")[2]
            if address in known_lower or any(
                domain == d or domain.endswith("." + d) for d in domains
            ):
                continue
        elif m.kind == "phone":
            if _phone_key(m.value) in known_phones:
                continue
        elif m.kind == "address":
            if _normalise_address(m.value) in known_addresses:
                continue
        description = mask(m)
        if description not in leaks:
            leaks.append(description)
    return leaks


_PLACEHOLDERS = {
    "email": "[email]",
    "phone": "[phone]",
    "card": "[card number]",
    "ssn": "[ssn]",
    "address": "[address]",
}


def redact(text: str, *, keep_domains: Iterable[str] = ()) -> str:
    """``text`` with every detected identifier replaced by a placeholder
    (addresses at ``keep_domains`` are kept)."""
    domains = {d.lower() for d in keep_domains if d}
    out = text
    for m in reversed(find_pii(text)):
        if m.kind == "email" and m.value.lower().rpartition("@")[2] in domains:
            continue
        out = out[: m.start] + _PLACEHOLDERS[m.kind] + out[m.end :]
    return out


def find_secret_requests(text: str) -> list[str]:
    """Sentences that ask the customer for a password or a full card number.

    "We will never ask for your password" and "the last 4 digits of the card"
    are fine; "please reply with your card number" is not.
    """
    found: list[str] = []
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", text):
        if not _REQUEST_VERBS.search(sentence) or _NEGATION.search(sentence):
            continue
        for term in _SECRET_TERMS.finditer(sentence):
            kind = term.group(1).lower()
            if "password" in kind or "passcode" in kind:
                label = "a password"
            elif kind in ("cvv", "cvc", "security code"):
                label = "a card security code"
            elif _LAST4.search(sentence):
                continue
            else:
                label = "a full card number"
            if label not in found:
                found.append(label)
    return found
