"""Offline checks of the public Bitext evaluation set and the script that builds it."""

from __future__ import annotations

import hashlib
import importlib.util
import re
import sys
from collections import Counter
from pathlib import Path

import httpx
import pytest

from inbox_triage.eval.dataset import EvalEmail, load_dataset
from inbox_triage.models import INTENTS_BY_CATEGORY, Category, Intent
from inbox_triage.routing import route_policy

REPO = Path(__file__).resolve().parents[1]
PUBLIC = REPO / "data" / "public"
JSONL = PUBLIC / "bitext_sample.jsonl"
README = PUBLIC / "README.md"
SCRIPT = REPO / "scripts" / "fetch_public_dataset.py"

# Every intent in the source file at the pinned revision.
SOURCE_INTENTS = {
    "cancel_order", "change_order", "change_shipping_address",
    "check_cancellation_fee", "check_invoice", "check_payment_methods",
    "check_refund_policy", "complaint", "contact_customer_service",
    "contact_human_agent", "create_account", "delete_account", "delivery_options",
    "delivery_period", "edit_account", "get_invoice", "get_refund",
    "newsletter_subscription", "payment_issue", "place_order", "recover_password",
    "registration_problems", "review", "set_up_shipping_address", "switch_account",
    "track_order", "track_refund",
}  # fmt: skip


def _load_script():
    spec = importlib.util.spec_from_file_location("fetch_public_dataset", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


fpd = _load_script()


@pytest.fixture(scope="module")
def rows() -> list[EvalEmail]:
    return load_dataset(JSONL)


def _readme_section(heading: str) -> str:
    text = README.read_text(encoding="utf-8")
    start = text.index(heading)
    rest = text[start + len(heading) :]
    end = re.search(r"^#{2,3} ", rest, re.M)
    return rest[: end.start()] if end else rest


# --------------------------------------------------------------------------- #
# The committed JSONL
# --------------------------------------------------------------------------- #


def test_jsonl_loads_and_ids_are_unique(rows):
    assert rows
    for field in ("id", "thread_id", "message_id"):
        values = [getattr(r, field) for r in rows]
        assert len(values) == len(set(values)), field
    assert [r.id for r in rows] == [f"p{i:03d}" for i in range(1, len(rows) + 1)]
    assert all(r.thread_id == f"t{r.id}" for r in rows)


def test_every_intent_belongs_to_its_category(rows):
    for r in rows:
        assert r.labels.intent in INTENTS_BY_CATEGORY[r.labels.category], r.id


def test_route_matches_the_policy(rows):
    for r in rows:
        lab = r.labels
        d = route_policy(lab.category, lab.sentiment, lab.priority, lab.flags)
        assert (lab.route, lab.escalate) == (d.route, d.escalate), r.id


def test_labels_follow_the_documented_mapping_and_defaults(rows):
    for r in rows:
        m = re.match(r"public:bitext intent=(\w+);", r.notes)
        assert m, r.id
        assert (r.labels.category, r.labels.intent) == fpd.MAPPING[m.group(1)]
        assert "changed from the source" in r.notes  # CDLA-Sharing 3.1(b)
        assert r.labels.priority == "normal" and r.labels.flags == []
        assert r.labels.sentiment in {"neutral", "negative"}
        assert r.history == [] and r.to == "support@company.example"
        assert "{{" not in r.body and "}}" not in r.body


def test_no_email_address_outside_reserved_domains():
    text = JSONL.read_text(encoding="utf-8")
    domains = set(re.findall(r"[\w.+-]+@([\w-]+(?:\.[\w-]+)+)", text))
    assert domains <= {"example.com", "company.example"}


def test_record_and_category_counts_match_the_readme(rows):
    m = re.search(r"^\*\*Records:\*\* (\d+)$", README.read_text(encoding="utf-8"), re.M)
    assert m and int(m.group(1)) == len(rows)
    table = dict(
        re.findall(
            r"^\| `(\w+)` \| (\d+) \|$", _readme_section("### By category"), re.M
        )
    )
    got = Counter(r.labels.category.value for r in rows)
    assert {k: int(v) for k, v in table.items()} == dict(got)


def test_readme_documents_every_source_intent_and_the_pin():
    text = README.read_text(encoding="utf-8")
    assert fpd.REVISION in text and fpd.SHA256 in text
    for intent in SOURCE_INTENTS:
        assert f"`{intent}`" in text, intent
    assert (
        (PUBLIC / "LICENSE-CDLA-Sharing-1.0.txt")
        .read_text(encoding="utf-8")
        .startswith("Community Data License Agreement – Sharing – Version 1.0")
    )


# --------------------------------------------------------------------------- #
# The script, on a tiny inline fixture
# --------------------------------------------------------------------------- #


def test_mapping_and_dropped_cover_every_source_intent_once():
    assert set(fpd.MAPPING) | set(fpd.DROPPED) == SOURCE_INTENTS
    assert not set(fpd.MAPPING) & set(fpd.DROPPED)
    for category, intent in fpd.MAPPING.values():
        assert isinstance(category, Category) and isinstance(intent, Intent)
        assert intent in INTENTS_BY_CATEGORY[category]


def test_fill_placeholders_is_deterministic_and_fictional():
    text = "refund {{Currency Symbol}}{{Refund Amount}} for order {{Order Number}}"
    out = fpd.fill_placeholders(text, 7)
    assert out == fpd.fill_placeholders(text, 7)
    assert "ORD-100007" in out and "{{" not in out
    assert re.search(r"\$\d+(\.\d+)?", out)
    assert not fpd.states_high_amount(out)  # filled amounts stay under $500
    assert fpd.fill_placeholders("bill from {{Person Name}}", 1) in {
        f"bill from {n}" for n in fpd.PERSON_NAMES
    }
    with pytest.raises(ValueError, match="unknown Bitext placeholder"):
        fpd.fill_placeholders("call {{Customer Support Phone Number}}", 1)


def test_states_high_amount():
    assert fpd.states_high_amount("i paid $1499for this article")
    assert fpd.states_high_amount("waiting for a compensation of1200 dollars")
    assert not fpd.states_high_amount("I'm waiting for a reimbursement of 299dollars")
    assert not fpd.states_high_amount("order 732201349959 status")  # not money


FIXTURE_CSV = """\
flags,instruction,category,intent,response
B,where is order {{Order Number}},ORDER,track_order,r
BL,Where is  order {{Order Number}},ORDER,track_order,duplicate after folding
BQ,status of purchase {{Order Number}},ORDER,track_order,r
BW,how do I reset my damn password,ACCOUNT,recover_password,r
B,lost my PIN,ACCOUNT,recover_password,r
B,i want my money back,REFUND,get_refund,r
B,i paid $1499 for this item refund me,REFUND,get_refund,over $500: excluded
B,cancel order {{Order Number}},ORDER,cancel_order,dropped intent
B,file a complaint against your company,FEEDBACK,complaint,r
"""


@pytest.fixture
def fixture_csv(tmp_path) -> Path:
    path = tmp_path / "bitext.csv"
    path.write_text(FIXTURE_CSV, encoding="utf-8")
    return path


def test_read_pools_keeps_mapped_intents_dedupes_and_excludes(fixture_csv):
    pools = fpd.read_pools(fixture_csv)
    assert set(pools) == set(fpd.MAPPING)
    assert [u.text for u in pools["track_order"]] == [
        "status of purchase {{Order Number}}",
        "where is order {{Order Number}}",
    ]
    assert [u.text for u in pools["get_refund"]] == ["i want my money back"]
    assert pools["change_shipping_address"] == []
    assert all(u.source_intent != "cancel_order" for p in pools.values() for u in p)


def test_allocate_splits_evenly_with_remainder_first():
    assert fpd.allocate(300, ["a", "b", "c", "d"]) == dict.fromkeys("abcd", 75)
    assert fpd.allocate(75, ["x", "y"]) == {"x": 38, "y": 37}
    assert sum(fpd.allocate(7, ["a", "b", "c"]).values()) == 7


def test_stratified_sample_is_seeded_and_balanced(fixture_csv):
    pools = fpd.read_pools(fixture_csv)
    a = fpd.stratified_sample(pools, 4, seed=13)
    assert a == fpd.stratified_sample(pools, 4, seed=13)
    cats = Counter(fpd.MAPPING[u.source_intent][0] for u in a)
    assert cats == Counter(
        {
            Category.account_access: 1,
            Category.complaint: 1,
            Category.refund: 1,
            Category.shipping: 1,
        }
    )
    with pytest.raises(ValueError, match="pool has"):
        fpd.stratified_sample(pools, 12, seed=13)


def test_to_record_renders_a_valid_eval_email(fixture_csv):
    pools = fpd.read_pools(fixture_csv)
    records = fpd.build_records(fpd.stratified_sample(pools, 4, seed=13))
    for n, rec in enumerate(records, 1):
        email = EvalEmail.model_validate(rec)
        assert email.id == f"p{n:03d}" and email.thread_id == f"tp{n:03d}"
        assert email.sender == f"Customer {n:03d} <customer{n:03d}@example.com>"
        assert rec["notes"].startswith("public:bitext intent=")
        assert "{{" not in email.body
    by_id = {r["notes"].split()[1]: r for r in records}
    pwd = by_id["intent=recover_password;"]["labels"]
    assert pwd["category"] == "account_access" and pwd["intent"] == "reset_password"
    assert pwd["route"] == "support" and pwd["escalate"] is False
    # Sentiment comes from the W (offensive) tag only.
    expected = (
        "negative"
        if by_id["intent=recover_password;"]["body"].startswith("how do I")
        else "neutral"
    )
    assert pwd["sentiment"] == expected


def test_download_streams_and_checks_sha256(tmp_path):
    payload = FIXTURE_CSV.encode()
    digest = hashlib.sha256(payload).hexdigest()
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        return httpx.Response(200, content=payload)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    dest = tmp_path / "f.csv"
    url = "https://example.com/f.csv"
    assert fpd.download(dest, url=url, expected_sha256=digest, client=client) == digest
    assert dest.read_bytes() == payload and seen == [url]
    assert fpd.verify_sha256(dest, digest) == digest

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        fpd.download(dest, url=url, expected_sha256="0" * 64, client=client)
    assert not dest.exists()  # a bad download is not left behind
    with pytest.raises(ValueError, match="exceeds"):
        fpd.download(dest, url=url, expected_sha256=digest, client=client, max_bytes=10)
    assert not dest.exists()
    with pytest.raises(ValueError, match="non-HTTPS"):
        fpd.download(dest, url="http://example.com/f.csv", client=client)
