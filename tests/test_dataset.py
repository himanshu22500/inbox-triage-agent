"""The labelled eval set and the sample mailbox built from it (all offline)."""

from __future__ import annotations

import importlib.util
import json
import mailbox
from collections import Counter
from pathlib import Path

import pytest

from inbox_triage.eval.dataset import load_dataset

ROOT = Path(__file__).resolve().parent.parent
EVAL_PATH = ROOT / "data" / "eval" / "emails.jsonl"
MBOX_PATH = ROOT / "data" / "samples" / "inbox.mbox"

# The first release of the set: e001..e120. Later passes append records.
BASE_TOTAL = 120
BASE_COUNTS = {
    "billing": 13,
    "refund": 13,
    "shipping": 14,
    "technical_support": 16,
    "account_access": 10,
    "product_question": 12,
    "privacy_request": 8,
    "complaint": 11,
    "sales_partnership": 9,
    "spam": 14,
}


def _load_script(name: str):
    path = ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_script_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def check_labels():
    return _load_script("check_labels")


def test_eval_set_passes_the_checker(check_labels):
    assert check_labels.check(EVAL_PATH) == []


def test_ids_are_unique_and_sequential():
    rows = load_dataset(EVAL_PATH)
    assert len(rows) >= BASE_TOTAL
    ids = [r.id for r in rows]
    assert len(set(ids)) == len(ids)
    assert ids == [f"e{n:03d}" for n in range(1, len(rows) + 1)]


def test_first_release_category_counts():
    rows = load_dataset(EVAL_PATH)[:BASE_TOTAL]
    assert Counter(str(r.labels.category) for r in rows) == BASE_COUNTS


def test_checker_pins_counts_when_asked(check_labels, tmp_path):
    first = tmp_path / "first.jsonl"
    lines = EVAL_PATH.read_text(encoding="utf-8").splitlines()[:BASE_TOTAL]
    first.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert (
        check_labels.check(
            first, expected_total=BASE_TOTAL, expected_counts=BASE_COUNTS
        )
        == []
    )
    problems = check_labels.check(first, expected_total=121)
    assert problems == ["expected 121 records, found 120"]


def test_checker_reports_broken_records(check_labels, tmp_path):
    rows = [
        json.loads(line) for line in EVAL_PATH.read_text(encoding="utf-8").splitlines()
    ]
    bad = rows[0]
    bad["labels"]["route"] = "spam"  # disagrees with route_policy
    bad["labels"]["intent"] = "track_order"  # not an intent of its category
    bad["gold_doc_ids"] = ["no-such-doc"]
    bad["body"] += "\nCall me on (000) 000-0000 or write to someone@realmail.test"
    path = tmp_path / "broken.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    problems = check_labels.check(path)
    joined = "\n".join(problems)
    assert all(p.startswith(f"{bad['id']}: ") for p in problems)
    for needle in (
        "route_policy",
        "does not belong",
        "unknown gold_doc_ids",
        "555-01xx",
        "reserved domain",
    ):
        assert needle in joined, needle


def test_threads_point_at_their_history():
    for row in load_dataset(EVAL_PATH):
        thread = row.to_thread()
        assert thread.latest.message_id == row.message_id
        if row.history:
            assert row.in_reply_to == row.history[-1].message_id
            assert thread.latest.references == [h.message_id for h in row.history]


def test_sample_mailbox_parses():
    assert MBOX_PATH.exists(), "run: uv run python scripts/make_samples.py"
    box = mailbox.mbox(MBOX_PATH, create=False)
    try:
        messages = list(box)
    finally:
        box.close()
    assert len(messages) >= 20
    ids = {m["Message-ID"] for m in messages}
    for row in load_dataset(EVAL_PATH)[:20]:
        assert row.message_id in ids
        assert {h.message_id for h in row.history} <= ids
    replies = [m for m in messages if m["In-Reply-To"]]
    assert replies and all(m["References"] for m in replies)
