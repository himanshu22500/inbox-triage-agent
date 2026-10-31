"""Reconstruct conversations from a flat list of messages.

Linking follows the JWZ threading idea, reduced to what triage needs:

1. **Headers first.** Every Message-ID, In-Reply-To and References id is a node
   in a union-find; a message is unioned with every id it references. Ids that
   no loaded message carries (a parent that was never fetched) stay in the
   structure as phantom nodes, so two replies to the same missing root still
   land in one thread.
2. **Subject fallback.** A message with *no* reference headers (some clients and
   web forms drop them) joins an earlier thread when it has the same normalised
   subject, was sent within 14 days of a message in it, and its sender already
   took part in that message (as sender or recipient). Requiring the *sender*
   to be a participant, not just any shared address, stops two customers who
   both wrote "Order not received" to the same support inbox from merging.

Thread ids are ``"t-" + sha1(root id)[:10]`` where the root id is the first
References entry of the earliest message (the conversation's root even when the
root itself was not loaded), else its In-Reply-To, else its own Message-ID. So
ids are stable across runs, independent of input order, and unchanged when the
root message turns up in a later fetch.
"""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from email.utils import getaddresses

from inbox_triage.models import EmailMessage, EmailThread

__all__ = ["SUBJECT_WINDOW", "build_threads", "normalize_subject"]

SUBJECT_WINDOW = timedelta(days=14)
_EARLIEST = datetime.min.replace(tzinfo=UTC)

# "Re:", "RE[2]:", "Fwd:", "FW:", "AW:" (de), "SV:" (sv/da/no), "VS:" (fi),
# "WG:" (de forward), "Antw:" (nl), and leading "[tags]" such as list names.
_PREFIX_RE = re.compile(
    r"^\s*(?:(?:re|fwd?|aw|sv|vs|wg|antw)\s*(?:\[\d+\]|\(\d+\))?\s*:|\[[^\]]*\])\s*",
    re.I,
)


def _strip_prefixes(subject: str) -> str:
    previous = None
    while previous != subject:
        previous, subject = subject, _PREFIX_RE.sub("", subject, count=1)
    return subject.strip()


def normalize_subject(subject: str | None) -> str:
    """Subject without reply / forward prefixes or ``[tags]``, case-folded.

    ``"RE: Fwd: [Support] Thermostat  E4"`` -> ``"thermostat e4"``.
    """
    return " ".join(_strip_prefixes(subject or "").split()).casefold()


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


class _UnionFind:
    def __init__(self) -> None:
        self._parent: dict[str, str] = {}

    def find(self, item: str) -> str:
        parent = self._parent.setdefault(item, item)
        root = item
        while parent != root:
            root, parent = parent, self._parent[parent]
        while item != root:  # path compression
            self._parent[item], item = root, self._parent[item]
        return root

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self._parent[rb] = ra


def _node(m: EmailMessage) -> str:
    """The union-find key of a message: its Message-ID, else its stable id."""
    return m.message_id or f"id:{m.id}"


def _ts(m: EmailMessage) -> datetime:
    if m.date is None:
        return _EARLIEST
    return m.date if m.date.tzinfo else m.date.replace(tzinfo=UTC)


def _order(m: EmailMessage) -> tuple[datetime, str]:
    """Chronological, with a content-based tie-break (input order never matters)."""
    return _ts(m), _node(m)


def _addresses(*fields: str) -> set[str]:
    return {addr.casefold() for _, addr in getaddresses(list(fields)) if "@" in addr}


def _root_id(earliest: EmailMessage) -> str:
    if earliest.references:
        return earliest.references[0]
    return earliest.in_reply_to or _node(earliest)


def _join_by_subject(messages: list[EmailMessage], uf: _UnionFind) -> None:
    """Fallback for messages without reference headers (see module docstring)."""
    by_subject: dict[str, list[EmailMessage]] = defaultdict(list)
    for m in sorted(messages, key=_order):
        if m.date is not None:
            by_subject[normalize_subject(m.subject)].append(m)
    for m in sorted(messages, key=_order):
        if m.in_reply_to or m.references or m.date is None:
            continue
        subject = normalize_subject(m.subject)
        senders = _addresses(m.sender)
        if not subject or not senders:
            continue
        mine = senders | _addresses(m.to)
        own_root = uf.find(_node(m))
        best: tuple[int, datetime, str] | None = None
        for other in by_subject[subject]:
            if _order(other) >= _order(m):
                break  # only an *earlier* thread can be joined
            if _ts(m) - _ts(other) > SUBJECT_WINDOW:
                continue
            if uf.find(_node(other)) == own_root:
                continue
            theirs = _addresses(other.sender, other.to)
            if not senders & theirs:
                continue
            score = (len(mine & theirs), _ts(other), _node(other))
            if best is None or score > best:
                best = score
        if best is not None:
            uf.union(best[2], _node(m))


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #


def build_threads(messages: Sequence[EmailMessage]) -> list[EmailThread]:
    """Group messages into threads, newest activity first.

    Each thread lists its messages oldest first and every message carries the
    thread's ``thread_id``. The function is pure: inputs are not modified and
    the returned messages are copies. A message repeated with the same ``id``
    (the same Message-ID loaded twice) appears once.
    """
    unique: dict[str, EmailMessage] = {}
    for m in messages:
        unique.setdefault(m.id, m)
    items = list(unique.values())

    uf = _UnionFind()
    for m in items:
        node = _node(m)
        uf.find(node)
        for ref in [*m.references, m.in_reply_to]:
            if ref:
                uf.union(node, ref)
    _join_by_subject(items, uf)

    groups: dict[str, list[EmailMessage]] = defaultdict(list)
    for m in items:
        groups[uf.find(_node(m))].append(m)

    threads: list[EmailThread] = []
    for members in groups.values():
        ordered = sorted(members, key=_order)
        root_id = _root_id(ordered[0])
        thread_id = (
            "t-"
            + hashlib.sha1(root_id.encode(), usedforsecurity=False).hexdigest()[:10]
        )
        root = next((m for m in ordered if _node(m) == root_id), None)
        subject = root.subject if root else _strip_prefixes(ordered[0].subject)
        threads.append(
            EmailThread(
                thread_id=thread_id,
                subject=subject,
                messages=[
                    m.model_copy(update={"thread_id": thread_id}, deep=True)
                    for m in ordered
                ],
            )
        )
    threads.sort(key=lambda t: t.thread_id)
    threads.sort(key=lambda t: _ts(t.messages[-1]), reverse=True)
    return threads
