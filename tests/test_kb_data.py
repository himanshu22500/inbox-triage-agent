"""The knowledge base the retriever searches: shape, coverage and privacy checks.

These read the files under ``data/kb/`` directly, so a malformed policy doc or
resolved thread fails here instead of silently degrading retrieval.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import pytest

from inbox_triage.models import Category

ROOT = Path(__file__).resolve().parents[1]
KB = ROOT / "data" / "kb"
POLICIES = KB / "policies"
THREADS = KB / "resolved_threads.jsonl"
PROFILE = KB / "kb.json"

DOC_IDS = (
    "refund-policy",
    "returns-and-exchanges",
    "shipping-policy",
    "warranty-and-safety",
    "subscription-billing",
    "pricing-and-plans",
    "device-troubleshooting",
    "setup-and-installation",
    "app-and-integrations",
    "account-security",
    "privacy-and-data-requests",
    "escalation-policy",
    "communication-guidelines",
    "business-and-partnerships",
    "support-faq",
)

SIGNOFF = "The Hearthly Support Team"
ALLOWED_EMAIL_DOMAINS = (
    "hearthly.example",
    "example.com",
    "example.org",
    "example.net",
)
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@([A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+)")
# Anything shaped like a North American phone number: 555-0123, 212-555-0123,
# (212) 555 0123, +1 212.555.0123, or a bare 10/11-digit run.
PHONE_RE = re.compile(
    r"(?<![\w-])(?:\+?1[\s.-]?)?(?:\(?\d{3}\)?[\s.-]?)?\d{3}[\s.-]\d{4}(?![\w-])"
    r"|(?<![\w-])\d{10,11}(?![\w-])"
)
FICTIONAL_PHONE_RE = re.compile(r"555[\s.-]?01\d\d$")

# A few load-bearing facts per doc, so an edit can't silently drop them.
KEY_FACTS = {
    "refund-policy": ["30 days of delivery", "5–10 business days", "$8.95", "$500"],
    "shipping-policy": ["7 days past", "14 days", "2 hours", "$6.95", "$19.95"],
    "warranty-and-safety": ["2-year", "3 years", "breaker", "4 hours"],
    "subscription-billing": ["3 times over 7 days", "3 business days", "14 days"],
    "pricing-and-plans": ["$129", "$199", "$39", "$69", "$25", "$5.99", "$59"],
    "device-troubleshooting": ["10 seconds", "20 seconds", "E1", "E6", "2 and 4am"],
    "account-security": ["1 hour", "5 failed", "30 minutes", "last 4 digits"],
    "privacy-and-data-requests": ["30 days", "7 years", "privacy@hearthly.example"],
    "escalation-policy": ["1 business day", "4 hours", "$500", "chargeback"],
    "communication-guidelines": [SIGNOFF, "first name", "full card number"],
    "business-and-partnerships": ["10%", "15%", "2 business days"],
    "support-faq": ["8am–8pm ET", "10am–4pm ET", "HL-104233", "RMA-55012"],
}


def _doc(doc_id: str) -> str:
    return (POLICIES / f"{doc_id}.md").read_text(encoding="utf-8")


def _threads() -> list[dict]:
    lines = THREADS.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def _kb_files() -> list[Path]:
    return sorted(p for p in KB.rglob("*") if p.is_file())


# --------------------------------------------------------------------------- #
# Policy docs
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("doc_id", DOC_IDS)
def test_policy_doc_exists_with_title_sections_and_length(doc_id):
    path = POLICIES / f"{doc_id}.md"
    assert path.is_file(), f"missing {path}"
    text = _doc(doc_id)
    lines = text.splitlines()
    assert lines[0].startswith("# ") and len(lines[0]) > 2
    sections = [ln for ln in lines if ln.startswith("## ")]
    assert len(sections) >= 3, f"{doc_id}: {len(sections)} sections"
    assert 150 <= len(text.split()) <= 800, f"{doc_id}: {len(text.split())} words"


@pytest.mark.parametrize("doc_id", DOC_IDS)
def test_every_section_has_body_text(doc_id):
    # The chunker splits on "## ", so an empty section would be an empty chunk.
    for part in _doc(doc_id).split("\n## ")[1:]:
        heading, _, body = part.partition("\n")
        assert len(body.split()) >= 20, f"{doc_id}: thin section {heading!r}"


def test_no_extra_policy_docs():
    found = {p.stem for p in POLICIES.glob("*.md")}
    assert found == set(DOC_IDS)


@pytest.mark.parametrize(("doc_id", "facts"), sorted(KEY_FACTS.items()))
def test_key_facts_are_stated(doc_id, facts):
    text = _doc(doc_id)
    missing = [f for f in facts if f not in text]
    assert not missing, f"{doc_id} lost: {missing}"


# --------------------------------------------------------------------------- #
# Resolved threads
# --------------------------------------------------------------------------- #


def test_resolved_threads_parse_with_unique_ids():
    threads = _threads()
    assert len(threads) == 30
    ids = [t["id"] for t in threads]
    assert len(set(ids)) == 30
    assert all(re.fullmatch(r"resolved-\d{3}", i) for i in ids)
    keys = {
        "id",
        "category",
        "subject",
        "customer_message",
        "agent_reply",
        "resolution",
        "policy_refs",
    }
    for t in threads:
        assert set(t) == keys, t["id"]
        for k in keys - {"policy_refs"}:
            assert isinstance(t[k], str) and t[k].strip(), (t["id"], k)


def test_thread_categories_are_valid_and_spread():
    threads = _threads()
    cats = Counter(Category(t["category"]) for t in threads)  # raises if invalid
    assert Category.spam not in cats
    assert set(cats) == set(Category) - {Category.spam}
    assert min(cats.values()) >= 3


def test_thread_policy_refs_point_at_known_docs():
    for t in _threads():
        refs = t["policy_refs"]
        assert refs and isinstance(refs, list), t["id"]
        assert set(refs) <= set(DOC_IDS), (t["id"], refs)


def test_thread_replies_greet_by_name_and_sign_off():
    for t in _threads():
        reply = t["agent_reply"]
        assert re.match(r"Hi [A-Z][\w'-]+,", reply), t["id"]
        assert reply.rstrip().endswith(SIGNOFF), t["id"]


# --------------------------------------------------------------------------- #
# Profile
# --------------------------------------------------------------------------- #


def test_kb_profile():
    profile = json.loads(PROFILE.read_text(encoding="utf-8"))
    assert profile["company_name"] == "Hearthly"
    assert profile["support_signoff"] == SIGNOFF
    assert profile["support_email"] == "support@hearthly.example"
    assert profile["fictional"] is True
    assert isinstance(profile["description"], str) and profile["description"]


# --------------------------------------------------------------------------- #
# Privacy: only reserved domains and fictional phone numbers anywhere
# --------------------------------------------------------------------------- #


def _allowed_domain(domain: str) -> bool:
    domain = domain.lower()
    return any(domain == d or domain.endswith("." + d) for d in ALLOWED_EMAIL_DOMAINS)


def test_no_email_addresses_outside_reserved_domains():
    bad = []
    for path in _kb_files():
        for m in EMAIL_RE.finditer(path.read_text(encoding="utf-8")):
            if not _allowed_domain(m.group(1)):
                bad.append((path.name, m.group(0)))
    assert not bad


def test_no_phone_numbers_except_fictional_555_01xx():
    bad = []
    for path in _kb_files():
        for m in PHONE_RE.finditer(path.read_text(encoding="utf-8")):
            if not FICTIONAL_PHONE_RE.search(m.group(0)):
                bad.append((path.name, m.group(0)))
    assert not bad


def test_privacy_patterns_catch_what_they_should():
    assert not _allowed_domain("gmail.com")
    assert _allowed_domain("mail.example.com")
    assert PHONE_RE.search("call 212-555-0187") and PHONE_RE.search("(415) 867 5309")
    assert FICTIONAL_PHONE_RE.search("555-0142")
    assert not FICTIONAL_PHONE_RE.search("867-5309")
    # Order and RMA numbers are not phone numbers.
    assert not PHONE_RE.search("order HL-104233, return RMA-55012")
