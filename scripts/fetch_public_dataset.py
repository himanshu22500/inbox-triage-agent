"""Build the public evaluation set: a labelled sample of the Bitext dataset.

Downloads one pinned file of the Bitext customer-support dataset (CDLA-Sharing-1.0)
from Hugging Face, checks its SHA-256, keeps only the source intents that map
cleanly onto our ``Category`` / ``Intent`` labels, draws a seeded sample that is
stratified by our category, and renders each utterance as an email-like
``EvalEmail`` record in ``data/public/bitext_sample.jsonl``.

Only category, intent and route are gold on this set. Priority, sentiment and
flags are filled by the documented rule in ``derive_labels`` because the source
does not label them; see ``data/public/README.md``.

    uv run python scripts/fetch_public_dataset.py            # --n 300 --seed 13
    uv run python scripts/fetch_public_dataset.py --csv path/to/local-copy.csv
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import sys
import tempfile
from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import NamedTuple

import httpx

from inbox_triage.eval.dataset import EvalEmail
from inbox_triage.models import INTENTS_BY_CATEGORY, Category, Intent
from inbox_triage.routing import route_policy

# --------------------------------------------------------------------------- #
# Source (pinned)
# --------------------------------------------------------------------------- #

SOURCE_REPO = "bitext/Bitext-customer-support-llm-chatbot-training-dataset"
SOURCE_PAGE = f"https://huggingface.co/datasets/{SOURCE_REPO}"
REVISION = "430d1a89bd93bd1fa23c16f29dd53e73f0087443"
FILENAME = "Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv"
SOURCE_URL = f"{SOURCE_PAGE}/resolve/{REVISION}/{FILENAME}"
SHA256 = "6f81102b0100b97b8468eb04368033a23206bf1fde9d53500d5806ec1001a434"
SIZE_BYTES = 19_202_474
MAX_BYTES = 30_000_000  # refuse anything far larger than the pinned file

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = REPO_ROOT / "data" / "public" / "bitext_sample.jsonl"

# --------------------------------------------------------------------------- #
# Label mapping: source intent -> (our category, our intent)
# --------------------------------------------------------------------------- #

# Kept: every utterance of the source intent fits exactly one of our pairs.
MAPPING: dict[str, tuple[Category, Intent]] = {
    "recover_password": (Category.account_access, Intent.reset_password),
    "track_order": (Category.shipping, Intent.track_order),
    "change_shipping_address": (Category.shipping, Intent.change_address),
    "get_refund": (Category.refund, Intent.request_refund),
    "track_refund": (Category.refund, Intent.request_refund),
    "complaint": (Category.complaint, Intent.complaint),
}

# Dropped: no single clean pair in our taxonomy. The reason is shown in the README.
DROPPED: dict[str, str] = {
    "cancel_order": "no order-cancellation intent; not a subscription cancellation",
    "change_order": "no order-modification intent",
    "place_order": "buying a few items is neither a product question nor a bulk order",
    "delivery_period": "mixes the ETA of an existing order (track_order) with generic delivery-time questions (product_info)",
    "delivery_options": "pre-sales delivery questions sit between shipping and product_question",
    "set_up_shipping_address": "adds an address to the profile; also reports form errors (shipping vs technical_support)",
    "check_refund_policy": "policy question sits between refund and product_question",
    "check_invoice": "billing, but no invoice intent in our taxonomy",
    "get_invoice": "billing, but no invoice intent in our taxonomy",
    "check_payment_methods": "accepted-payment questions sit between billing and product_question",
    "payment_issue": "a failed payment vs a wrong charge (dispute_charge vs update_payment_method) is unknown",
    "check_cancellation_fee": "fee question sits between billing/cancel_subscription and product_question/pricing_question",
    "create_account": "no sign-up intent",
    "edit_account": "no profile-edit intent",
    "delete_account": "mixes cancelling a plan tier (billing/cancel_subscription) with deleting the account (privacy_request/data_deletion_request)",
    "switch_account": "mixes moving to another plan tier (billing/change_plan) with switching between profiles",
    "registration_problems": "a sign-up error sits between account_access and technical_support/app_issue",
    "contact_customer_service": "asks for a channel, not about a problem; no matching intent",
    "contact_human_agent": "wanting a person is our wants_human flag, not a category; no underlying request",
    "review": "asks how to leave a review: complaint (feedback) vs product_question",
    "newsletter_subscription": "no newsletter intent; not a paid subscription",
}

# Rows that state an amount over $500 would carry our `high_value_dispute` flag,
# which the source does not label, so they are left out (4 rows at the pinned
# revision, all in get_refund / track_refund).
_AMOUNT = re.compile(r"\$\s*(\d[\d,]*(?:\.\d+)?)|(\d[\d,]*(?:\.\d+)?)\s*dollars?", re.I)
HIGH_VALUE_LIMIT = 500.0

# --------------------------------------------------------------------------- #
# Placeholders: Bitext slot -> deterministic fictional value (by record number)
# --------------------------------------------------------------------------- #

_PLACEHOLDER = re.compile(r"\{\{\s*([^{}]+?)\s*\}\}")
REFUND_AMOUNTS = (
    "25",
    "39.99",
    "49",
    "59.99",
    "75",
    "89.50",
    "120",
    "149",
    "199",
    "249",
)
ACCOUNT_TYPES = ("Standard", "Premium", "Pro")
PERSON_NAMES = ("Jane Doe", "John Roe", "Joe Bloggs")  # stock placeholder names
CITIES = ("Springfield", "Riverton", "Lakeside")
COUNTRIES = ("Canada", "Mexico", "Ireland")


def placeholder_value(name: str, n: int) -> str:
    """The fictional value for Bitext slot ``name`` in record number ``n`` (1-based)."""
    pick = {
        "Order Number": f"ORD-{100000 + n}",
        "Invoice Number": f"INV-{200000 + n}",
        "Refund Amount": REFUND_AMOUNTS[n % len(REFUND_AMOUNTS)],
        "Currency Symbol": "$",
        "Account Type": ACCOUNT_TYPES[n % len(ACCOUNT_TYPES)],
        "Account Category": ACCOUNT_TYPES[n % len(ACCOUNT_TYPES)],
        "Person Name": PERSON_NAMES[n % len(PERSON_NAMES)],
        "Delivery City": CITIES[n % len(CITIES)],
        "Delivery Country": COUNTRIES[n % len(COUNTRIES)],
    }
    if name not in pick:
        raise ValueError(f"unknown Bitext placeholder {{{{{name}}}}}: add a value")
    return pick[name]


def fill_placeholders(text: str, n: int) -> str:
    """Replace every ``{{Slot}}`` with its fictional value; unknown slots raise."""
    return _PLACEHOLDER.sub(lambda m: placeholder_value(m.group(1), n), text)


def states_high_amount(text: str) -> bool:
    for m in _AMOUNT.finditer(text):
        raw = (m.group(1) or m.group(2) or "").replace(",", "")
        try:
            if float(raw) > HIGH_VALUE_LIMIT:
                return True
        except ValueError:
            continue
    return False


# --------------------------------------------------------------------------- #
# Download + checksum
# --------------------------------------------------------------------------- #


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verify_sha256(path: Path, expected: str = SHA256) -> str:
    got = sha256_file(path)
    if got != expected:
        raise ValueError(f"SHA-256 mismatch for {path}: got {got}, expected {expected}")
    return got


def download(
    dest: Path,
    *,
    url: str = SOURCE_URL,
    expected_sha256: str = SHA256,
    client: httpx.Client | None = None,
    max_bytes: int = MAX_BYTES,
) -> str:
    """Stream ``url`` to ``dest`` over HTTPS, hashing as it goes; returns the hash."""
    if not url.startswith("https://"):
        raise ValueError(f"refusing a non-HTTPS URL: {url}")
    own = client is None
    client = client or httpx.Client(follow_redirects=True, timeout=60.0)
    h, size = hashlib.sha256(), 0
    try:
        with client.stream("GET", url) as resp, dest.open("wb") as out:
            resp.raise_for_status()
            for chunk in resp.iter_bytes():
                size += len(chunk)
                if size > max_bytes:
                    raise ValueError(f"download exceeds {max_bytes} bytes; refusing")
                h.update(chunk)
                out.write(chunk)
        got = h.hexdigest()
        if got != expected_sha256:
            raise ValueError(f"SHA-256 mismatch: got {got}, expected {expected_sha256}")
    except BaseException:
        dest.unlink(missing_ok=True)  # never leave a partial or wrong file behind
        raise
    finally:
        if own:
            client.close()
    return got


# --------------------------------------------------------------------------- #
# Pools, stratified sample, records
# --------------------------------------------------------------------------- #


class Utterance(NamedTuple):
    source_intent: str
    text: str
    tags: str  # Bitext language-generation tags, e.g. "BQZ" (W = offensive)


def read_pools(csv_path: Path) -> dict[str, list[Utterance]]:
    """Kept-intent utterances, de-duplicated and sorted, read row by row."""
    pools: dict[str, dict[str, Utterance]] = {k: {} for k in MAPPING}
    with csv_path.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            intent = row["intent"].strip()
            if intent not in MAPPING:
                continue
            text = row["instruction"].strip()
            if not text or states_high_amount(text):
                continue
            key = " ".join(text.lower().split())
            pools[intent].setdefault(key, Utterance(intent, text, row["flags"].strip()))
    return {k: sorted(v.values()) for k, v in pools.items()}


def allocate(n: int, keys: list[str]) -> dict[str, int]:
    """Split ``n`` evenly over ``keys`` (in order); the remainder goes to the first."""
    base, extra = divmod(n, len(keys))
    return {k: base + (1 if i < extra else 0) for i, k in enumerate(keys)}


def stratified_sample(
    pools: dict[str, list[Utterance]], n: int, seed: int
) -> list[Utterance]:
    """Equal share per category, then equal share per source intent within it."""
    by_category: dict[str, list[str]] = {}
    for source, (category, _) in MAPPING.items():
        if pools.get(source):
            by_category.setdefault(category.value, []).append(source)
    rng = random.Random(seed)
    picked: list[Utterance] = []
    for category, quota in allocate(n, sorted(by_category)).items():
        for source, k in allocate(quota, sorted(by_category[category])).items():
            pool = pools[source]
            if k > len(pool):
                raise ValueError(f"{source}: need {k} utterances, pool has {len(pool)}")
            picked.extend(rng.sample(pool, k))
    rng.shuffle(picked)
    return picked


BASE_DATE = datetime(2026, 1, 5, 9, 0, tzinfo=UTC)
# Label-neutral subjects: a subject derived from the gold intent would hand the
# classifier the answer, so the subject carries no label information.
SUBJECTS = (
    "Support request",
    "Question",
    "Need some help",
    "Customer inquiry",
    "Help please",
    "Quick question",
)


def derive_labels(category: Category, intent: Intent, tags: str) -> dict:
    """Gold category/intent/route, plus non-gold defaults for the rest.

    Rule (documented in data/public/README.md): priority ``normal``; sentiment
    ``negative`` when Bitext tags the utterance W (offensive language), else
    ``neutral``; no flags. With no flags and no ``urgent`` priority, the route is
    the category's team queue.
    """
    if intent not in INTENTS_BY_CATEGORY[category]:
        raise ValueError(f"{intent} does not belong to {category}")
    priority = "normal"
    sentiment = "negative" if "W" in tags else "neutral"
    flags: list[str] = []
    decision = route_policy(category, sentiment, priority, flags)
    return {
        "category": category.value,
        "intent": intent.value,
        "priority": priority,
        "sentiment": sentiment,
        "flags": flags,
        "route": decision.route.value,
        "escalate": decision.escalate,
        # Not gold: the knowledge base is not written for these messages, so
        # retrieval and drafting are not scored on this set.
        "answerable": False,
    }


def to_record(n: int, utt: Utterance) -> dict:
    """Render utterance number ``n`` (1-based) as an ``EvalEmail`` JSON record."""
    category, intent = MAPPING[utt.source_intent]
    rid = f"p{n:03d}"
    record = {
        "id": rid,
        "thread_id": f"t{rid}",
        "message_id": f"<{rid}.bitext@example.com>",
        "in_reply_to": "",
        "from": f"Customer {n:03d} <customer{n:03d}@example.com>",
        "to": "support@company.example",
        "subject": SUBJECTS[(n - 1) % len(SUBJECTS)],
        "date": (BASE_DATE + timedelta(hours=n - 1)).isoformat(),
        "body": fill_placeholders(utt.text, n),
        "history": [],
        "labels": derive_labels(category, intent, utt.tags),
        "gold_doc_ids": [],
        "notes": (
            f"public:bitext intent={utt.source_intent}; changed from the source: "
            "placeholders filled, email fields added (CDLA-Sharing-1.0, see "
            "data/public/README.md)"
        ),
    }
    EvalEmail.model_validate(record)  # fail here, not in the eval run
    return record


def build_records(sample: list[Utterance]) -> list[dict]:
    return [to_record(i, u) for i, u in enumerate(sample, 1)]


def write_jsonl(records: list[dict], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--n", type=int, default=300, help="records to sample")
    p.add_argument("--seed", type=int, default=13, help="random.Random seed")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="use a local copy of the pinned file instead of downloading it",
    )
    args = p.parse_args(argv)

    with tempfile.TemporaryDirectory(prefix="bitext-") as tmp:
        if args.csv:
            csv_path = args.csv
            digest = verify_sha256(csv_path)
        else:
            csv_path = Path(tmp) / FILENAME
            print(f"downloading {SOURCE_URL}", file=sys.stderr)
            digest = download(csv_path)
        pools = read_pools(csv_path)
    # The temporary download is gone here; only the small sample is kept.

    sample = stratified_sample(pools, args.n, args.seed)
    records = build_records(sample)
    write_jsonl(records, args.out)

    print(f"revision {REVISION}\nsha256   {digest}")
    print(f"pools    { {k: len(v) for k, v in sorted(pools.items())} }")
    by_cat = Counter(r["labels"]["category"] for r in records)
    by_src = Counter(u.source_intent for u in sample)
    print(f"wrote {len(records)} records to {args.out}")
    for k, v in sorted(by_cat.items()):
        print(f"  category {k:<16} {v}")
    for k, v in sorted(by_src.items()):
        print(f"  source   {k:<24} {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
