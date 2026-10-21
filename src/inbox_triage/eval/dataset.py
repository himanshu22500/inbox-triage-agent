"""The labelled eval set: ``data/eval/emails.jsonl``, one email per line.

Each record is the latest message of a conversation, its earlier messages
(``history``, oldest first), gold labels, and the knowledge-base documents a
correct reply should draw on (``gold_doc_ids``). See ``data/README.md`` for
provenance and ``src/inbox_triage/label_guide.md`` for the label definitions.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel, Field

from inbox_triage.models import (
    Category,
    EmailMessage,
    EmailThread,
    Flag,
    Intent,
    Priority,
    Route,
    Sentiment,
)


class GoldLabels(BaseModel):
    category: Category
    intent: Intent
    priority: Priority
    sentiment: Sentiment
    flags: list[Flag] = Field(default_factory=list)
    route: Route
    escalate: bool
    answerable: bool = True  # the knowledge base holds what a reply needs


class HistoryMessage(BaseModel):
    message_id: str
    sender: str = Field(alias="from")
    date: datetime
    body: str

    model_config = {"populate_by_name": True}


class EvalEmail(BaseModel):
    id: str
    thread_id: str
    message_id: str
    in_reply_to: str = ""
    sender: str = Field(alias="from")
    to: str = "support@hearthly.example"
    subject: str
    date: datetime
    body: str
    history: list[HistoryMessage] = Field(default_factory=list)
    labels: GoldLabels
    gold_doc_ids: list[str] = Field(default_factory=list)
    notes: str = ""

    model_config = {"populate_by_name": True}

    def to_message(self) -> EmailMessage:
        refs = [h.message_id for h in self.history]
        return EmailMessage(
            id=self.id,
            message_id=self.message_id,
            in_reply_to=self.in_reply_to,
            references=refs,
            thread_id=self.thread_id,
            sender=self.sender,
            to=self.to,
            subject=self.subject,
            date=self.date,
            body=self.body,
        )

    def history_messages(self) -> list[EmailMessage]:
        out: list[EmailMessage] = []
        for i, h in enumerate(self.history):
            out.append(
                EmailMessage(
                    id=f"{self.id}-h{i}",
                    message_id=h.message_id,
                    in_reply_to=self.history[i - 1].message_id if i else "",
                    references=[x.message_id for x in self.history[:i]],
                    thread_id=self.thread_id,
                    sender=h.sender,
                    to="",
                    subject=self.subject,
                    date=h.date,
                    body=h.body,
                )
            )
        return out

    def to_thread(self) -> EmailThread:
        return EmailThread(
            thread_id=self.thread_id,
            subject=self.subject,
            messages=[*self.history_messages(), self.to_message()],
        )


def load_dataset(path: str | Path, *, limit: int | None = None) -> list[EvalEmail]:
    rows: list[EvalEmail] = []
    with Path(path).open(encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(EvalEmail.model_validate(json.loads(line)))
            except Exception as exc:  # point at the bad line
                raise ValueError(f"{path}:{n}: {exc}") from exc
    return rows[:limit] if limit else rows
