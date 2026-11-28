"""Validate the labelled eval set (``data/eval/emails.jsonl``).

Checks every record against the label guide's hard rules and the privacy rules
for synthetic data, then prints the label distribution:

    uv run python scripts/check_labels.py [path]

Exit code 1 (with a list of problems) if anything is wrong. Tests import
``check`` from this file, so it stays free of side effects at import time.
"""

from __future__ import annotations

import re
import sys
from collections import Counter
from collections.abc import Iterable, Mapping
from pathlib import Path

from inbox_triage.eval.dataset import EvalEmail, load_dataset
from inbox_triage.models import INTENTS_BY_CATEGORY, Category, Flag, Route
from inbox_triage.routing import route_policy

DEFAULT_PATH = Path(__file__).resolve().parent.parent / "data" / "eval" / "emails.jsonl"

# The knowledge-base documents (data/kb/) a gold reply may cite.
KB_DOC_IDS = frozenset(
    {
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
    }
)

# Reserved domains only (RFC 2606 / RFC 6761); subdomains are allowed.
ALLOWED_DOMAINS = ("example.com", "example.org", "example.net", "hearthly.example")

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@([A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+)")
URL_RE = re.compile(r"https?://([A-Za-z0-9.-]+)")
# North American numbers with or without an area code: (612) 555-0143,
# 612-555-0143, +1 612 555 0143, 555-0143.
PHONE_RE = re.compile(
    r"(?<![\w-])(?:\+?1[\s.-]?)?(?:\(\d{3}\)\s?|\d{3}[\s.-])?\d{3}[\s.-]\d{4}(?![\w-])"
)
ID_RE = re.compile(r"e\d{3,}")


def _domain_ok(domain: str) -> bool:
    domain = domain.lower().rstrip(".")
    return any(domain == d or domain.endswith("." + d) for d in ALLOWED_DOMAINS)


def _phone_ok(match: str) -> bool:
    digits = re.sub(r"\D", "", match)
    return digits[-7:].startswith("55501")  # 555-0100 .. 555-0199


def _texts(row: EvalEmail) -> Iterable[tuple[str, str]]:
    """Every free-text field that could carry an address or a phone number."""
    yield "from", row.sender
    yield "to", row.to
    yield "subject", row.subject
    yield "body", row.body
    for i, h in enumerate(row.history):
        yield f"history[{i}].from", h.sender
        yield f"history[{i}].body", h.body


def _check_privacy(row: EvalEmail) -> list[str]:
    out: list[str] = []
    for field, text in _texts(row):
        for m in EMAIL_RE.finditer(text):
            if not _domain_ok(m.group(1)):
                out.append(
                    f"{field}: address {m.group(0)!r} is not on a reserved domain"
                )
        for m in URL_RE.finditer(text):
            if not _domain_ok(m.group(1)):
                out.append(f"{field}: URL host {m.group(1)!r} is not a reserved domain")
        for m in PHONE_RE.finditer(text):
            if not _phone_ok(m.group(0)):
                out.append(f"{field}: phone {m.group(0)!r} is not a 555-01xx number")
    return out


def _check_record(row: EvalEmail) -> list[str]:
    out: list[str] = []
    lab = row.labels

    if lab.intent not in INTENTS_BY_CATEGORY[lab.category]:
        out.append(f"intent {lab.intent} does not belong to category {lab.category}")

    decision = route_policy(lab.category, lab.sentiment, lab.priority, lab.flags)
    if lab.route is not decision.route:
        out.append(f"route {lab.route} != route_policy -> {decision.route}")
    if lab.escalate != decision.escalate:
        out.append(f"escalate {lab.escalate} != route_policy -> {decision.escalate}")
    if len(set(lab.flags)) != len(lab.flags):
        out.append("duplicate flags")

    docs = row.gold_doc_ids
    unknown = sorted(set(docs) - KB_DOC_IDS)
    if unknown:
        out.append(f"unknown gold_doc_ids {unknown}")
    if len(set(docs)) != len(docs):
        out.append("duplicate gold_doc_ids")
    if lab.category is Category.spam:
        if docs:
            out.append("spam must have gold_doc_ids []")
        if lab.answerable:
            out.append("spam must have answerable false")
        if lab.priority != "low":
            out.append("spam must have priority low")
    else:
        # Up to 3 topical documents, plus escalation-policy on escalated mail.
        cap = 4 if lab.route is Route.human_review else 3
        if not 1 <= len(docs) <= cap:
            out.append(f"non-spam needs 1-{cap} gold_doc_ids, has {len(docs)}")
        if lab.route is Route.human_review and "escalation-policy" not in docs:
            out.append("human_review record must cite escalation-policy")

    if row.history:
        if row.in_reply_to != row.history[-1].message_id:
            out.append("in_reply_to must equal the last history message_id")
        # Gmail writes "Re: ", Outlook "RE: ".
        if not row.subject.lower().startswith("re: "):
            out.append("a reply's subject must start with 'Re: ' or 'RE: '")
        dates = [h.date for h in row.history] + [row.date]
        if dates != sorted(dates) or len(set(dates)) != len(dates):
            out.append("history dates must be strictly increasing and before the email")
    elif row.in_reply_to:
        out.append("in_reply_to set but history is empty")

    if not row.notes.strip():
        out.append("notes (label rationale) is empty")

    out.extend(_check_privacy(row))
    return out


def check(
    path: str | Path = DEFAULT_PATH,
    *,
    expected_total: int | None = None,
    expected_counts: Mapping[str, int] | None = None,
) -> list[str]:
    """Return a list of problems (empty when the file is valid).

    ``expected_total`` and ``expected_counts`` (category -> count) are optional
    so the set can grow; pass them to pin a specific release of the file.
    """
    try:
        rows = load_dataset(path)
    except Exception as exc:  # schema errors point at the bad line
        return [f"cannot load {path}: {exc}"]

    problems: list[str] = []
    if not rows:
        return [f"{path}: no records"]

    for n, row in enumerate(rows, 1):
        if row.id != f"e{n:03d}":
            problems.append(
                f"line {n}: id {row.id!r}, expected 'e{n:03d}' (sequential)"
            )

    for what, values in (
        ("id", [r.id for r in rows]),
        ("thread_id", [r.thread_id for r in rows]),
        (
            "message_id",
            [r.message_id for r in rows]
            + [h.message_id for r in rows for h in r.history],
        ),
    ):
        dups = sorted(v for v, c in Counter(values).items() if c > 1)
        if dups:
            problems.append(f"duplicate {what}s: {dups[:10]}")

    for row in rows:
        problems.extend(f"{row.id}: {p}" for p in _check_record(row))

    if expected_total is not None and len(rows) != expected_total:
        problems.append(f"expected {expected_total} records, found {len(rows)}")
    if expected_counts is not None:
        got = Counter(str(r.labels.category) for r in rows)
        for cat in sorted(set(expected_counts) | set(got)):
            if got.get(cat, 0) != expected_counts.get(cat, 0):
                problems.append(
                    f"category {cat}: expected {expected_counts.get(cat, 0)}, found {got.get(cat, 0)}"
                )
    return problems


def _table(
    title: str, counts: Counter, order: Iterable[str], total: int | None = None
) -> str:
    total = total or sum(counts.values())
    lines = [f"| {title} | n | % |", "|---|---:|---:|"]
    for key in order:
        if counts.get(key):
            lines.append(f"| {key} | {counts[key]} | {100 * counts[key] / total:.0f} |")
    return "\n".join(lines)


def distribution(rows: list[EvalEmail]) -> str:
    """Markdown tables of the label distribution (pasted into data/README.md)."""
    lab = [r.labels for r in rows]
    flag_counts: Counter = Counter(str(f) for x in lab for f in x.flags)
    flag_counts["(none)"] = sum(1 for x in lab if not x.flags)
    non_spam = [x for x in lab if x.category is not Category.spam]
    sections = [
        f"{len(rows)} emails, {sum(1 for r in rows if r.history)} replies in a thread, "
        f"{sum(x.escalate for x in lab)} escalated to human_review, "
        f"{sum(not x.answerable for x in non_spam)} of {len(non_spam)} non-spam not answerable from the KB.",
        _table(
            "category",
            Counter(str(x.category) for x in lab),
            [c.value for c in Category],
        ),
        _table("route", Counter(str(x.route) for x in lab), [r.value for r in Route]),
        _table(
            "priority",
            Counter(str(x.priority) for x in lab),
            ["urgent", "high", "normal", "low"],
        ),
        _table(
            "sentiment",
            Counter(str(x.sentiment) for x in lab),
            ["positive", "neutral", "negative", "angry"],
        ),
        _table(
            "flag", flag_counts, [f.value for f in Flag] + ["(none)"], total=len(rows)
        ),
        _table(
            "answerable",
            Counter(str(x.answerable).lower() for x in lab),
            ["true", "false"],
        ),
    ]
    return "\n\n".join(sections)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    path = Path(args[0]) if args else DEFAULT_PATH
    problems = check(path)
    if problems:
        print(f"{len(problems)} problem(s) in {path}:")
        for p in problems:
            print(f"  - {p}")
        return 1
    print(distribution(load_dataset(path)))
    print(f"\nOK: {path} passed all checks.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
