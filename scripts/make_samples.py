"""Build the sample mailbox from the labelled eval set.

    uv run python scripts/make_samples.py

Writes, deterministically:

- ``data/samples/inbox.mbox``: the first 20 eval emails, each preceded by the
  earlier messages of its thread as separate entries, with ``Message-ID``,
  ``In-Reply-To``, ``References``, ``Date``, ``From``, ``To`` and ``Subject``
  set the way a mail client would.
- ``data/samples/eml/``: three single messages (a thread reply, a plain email,
  one with a signature) for the ``.eml`` ingest path.

Bodies are copied verbatim from ``data/eval/emails.jsonl``.
"""

from __future__ import annotations

import mailbox
import sys
from email.message import EmailMessage
from email.utils import format_datetime, parseaddr
from pathlib import Path

from inbox_triage.eval.dataset import EvalEmail, load_dataset

ROOT = Path(__file__).resolve().parent.parent
EVAL_PATH = ROOT / "data" / "eval" / "emails.jsonl"
OUT_DIR = ROOT / "data" / "samples"
MBOX_PATH = OUT_DIR / "inbox.mbox"
EML_DIR = OUT_DIR / "eml"
SUPPORT = "support@hearthly.example"
MBOX_COUNT = 20
# Stable picks from the first records of the set (appending records won't move them).
EML_PICKS = {"e004": "thread-reply", "e009": "plain", "e003": "signature"}


def _message(
    *,
    message_id: str,
    sender: str,
    to: str,
    subject: str,
    date,
    body: str,
    parents: list[str],
) -> EmailMessage:
    msg = EmailMessage()
    msg["Message-ID"] = message_id
    if parents:
        msg["In-Reply-To"] = parents[-1]
        msg["References"] = " ".join(parents)
    msg["Date"] = format_datetime(date)
    msg["From"] = sender
    msg["To"] = to
    msg["Subject"] = subject
    # 8bit keeps the bodies readable in the file (no quoted-printable soft breaks).
    msg.set_content(body, cte="7bit" if body.isascii() else "8bit")
    return msg


def thread_messages(row: EvalEmail) -> list[EmailMessage]:
    """The thread as separate messages, oldest first; the eval email is last."""
    base = row.subject.removeprefix("Re: ")
    out: list[EmailMessage] = []
    ids: list[str] = []
    for i, h in enumerate(row.history):
        from_support = parseaddr(h.sender)[1] == SUPPORT
        out.append(
            _message(
                message_id=h.message_id,
                sender=h.sender,
                to=row.sender if from_support else SUPPORT,
                subject=base if i == 0 else f"Re: {base}",
                date=h.date,
                body=h.body,
                parents=list(ids),
            )
        )
        ids.append(h.message_id)
    out.append(latest_message(row))
    return out


def latest_message(row: EvalEmail) -> EmailMessage:
    return _message(
        message_id=row.message_id,
        sender=row.sender,
        to=row.to,
        subject=row.subject,
        date=row.date,
        body=row.body,
        parents=[h.message_id for h in row.history],
    )


def write_mbox(rows: list[EvalEmail], path: Path) -> int:
    path.unlink(missing_ok=True)
    box = mailbox.mbox(path, create=True)
    n = 0
    try:
        for row in rows:
            for msg in thread_messages(row):
                entry = mailbox.mboxMessage(msg)
                when = msg["Date"].datetime.utctimetuple()
                entry.set_from(parseaddr(msg["From"])[1], when)
                box.add(entry)
                n += 1
        box.flush()
    finally:
        box.close()
    return n


def write_eml(rows: list[EvalEmail], out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.eml"):
        old.unlink()
    by_id = {r.id: r for r in rows}
    written = []
    for eid, kind in EML_PICKS.items():
        target = out_dir / f"{eid}-{kind}.eml"
        target.write_bytes(latest_message(by_id[eid]).as_bytes())
        written.append(target)
    return written


def main() -> int:
    rows = load_dataset(EVAL_PATH)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    n = write_mbox(rows[:MBOX_COUNT], MBOX_PATH)
    emls = write_eml(rows, EML_DIR)
    print(
        f"wrote {MBOX_PATH.relative_to(ROOT)}: {n} messages from {MBOX_COUNT} eval emails"
    )
    for p in emls:
        print(f"wrote {p.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
