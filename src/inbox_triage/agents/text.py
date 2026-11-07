"""Text helpers shared by the agents: cleanup, names, truncation, prompt fencing.

Every piece of untrusted text (email bodies, subjects, sender names, knowledge-
base passages) goes into a prompt through ``fence`` inside a delimiting tag, so
an email can't close the tag early and smuggle text into the instruction part
of the prompt.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Sequence
from email.utils import getaddresses, parseaddr
from functools import lru_cache

from inbox_triage.models import EmailMessage, EmailThread, RetrievedChunk

# --------------------------------------------------------------------------- #
# Cleanup
# --------------------------------------------------------------------------- #

_QUOTE_HEADER = re.compile(
    r"^\s*(On\b.{0,200}\bwrote:|-{2,}\s*Original Message\s*-{2,})\s*$", re.I
)
_SIGNATURE = re.compile(r"^--\s*$")


def _fallback_clean(text: str) -> str:
    """Minimal cleanup used when ``inbox_triage.ingest.clean`` isn't available:
    drop ``>`` quoted lines and cut at a reply header or a ``--`` signature."""
    kept: list[str] = []
    for line in text.replace("\r\n", "\n").split("\n"):
        if _QUOTE_HEADER.match(line) or _SIGNATURE.match(line):
            break
        if line.lstrip().startswith(">"):
            continue
        kept.append(line)
    return "\n".join(kept).strip()


@lru_cache(maxsize=1)
def _cleaner() -> Callable[[str], str]:
    try:
        from inbox_triage.ingest.clean import clean_body
    except ImportError:
        return _fallback_clean
    return clean_body


def clean_text(text: str) -> str:
    """The latest message only: quoted history and signature stripped."""
    return _cleaner()(text or "").strip()


def message_text(message: EmailMessage) -> str:
    """A message's cleaned body (``clean_body``, else cleaned on the fly)."""
    return message.clean_body.strip() or clean_text(message.body)


def truncate(text: str, limit: int) -> str:
    """At most ``limit`` characters, cut at a word boundary."""
    text = (text or "").strip()
    if len(text) <= limit:
        return text
    head = text[:limit]
    if " " in head:
        head = head.rsplit(None, 1)[0]
    return head.rstrip() + " [...]"


def one_line(text: str) -> str:
    return " ".join((text or "").split())


# --------------------------------------------------------------------------- #
# Addresses and names
# --------------------------------------------------------------------------- #

_TITLES = {"dr", "mr", "mrs", "ms", "mx", "miss", "prof", "sir", "madam"}
_NAME_TOKEN = re.compile(r"[^\W\d_][\w'’-]*")


def address_of(header: str) -> str:
    """The bare address of a ``"Name <addr>"`` header, lower-cased."""
    return parseaddr(header or "")[1].strip().lower()


def domain_of(address: str) -> str:
    return address.rpartition("@")[2].strip().lower() if "@" in address else ""


def display_name(header: str) -> str:
    return parseaddr(header or "")[0].strip().strip('"').strip()


def first_name(header: str) -> str:
    """The sender's first name from the display name, or "" when unclear."""
    name = display_name(header)
    if "," in name:  # "Smith, Ann"
        name = name.split(",", 1)[1]
    tokens = name.split()
    while tokens and tokens[0].rstrip(".").lower() in _TITLES:
        tokens = tokens[1:]
    if not tokens or not _NAME_TOKEN.fullmatch(tokens[0]):
        return ""
    token = tokens[0]
    return token[0].upper() + token[1:] if token.islower() else token


def support_domains(thread: EmailThread) -> set[str]:
    """Domains the customer wrote to: the organisation's own addresses."""
    domains: set[str] = set()
    for message in thread.messages:
        for _, addr in getaddresses([message.to or ""]):
            if domain := domain_of(addr.lower()):
                domains.add(domain)
    return domains


def is_from_support(message: EmailMessage, domains: Iterable[str]) -> bool:
    domain = domain_of(address_of(message.sender))
    return bool(domain) and domain in set(domains)


def customer_text(thread: EmailThread) -> str:
    """Everything the customer (or the thread) already disclosed: the baseline
    for "is this personal detail the customer's own?"."""
    parts: list[str] = []
    for m in thread.messages:
        parts += [m.sender, m.to, m.subject, m.body, m.clean_body]
    return "\n".join(p for p in parts if p)


def reply_subject(subject: str) -> str:
    subject = one_line(subject)
    if not subject:
        return "Re: your support request"
    return subject if re.match(r"(?i)re\s*:", subject) else f"Re: {subject}"


# --------------------------------------------------------------------------- #
# Prompt fencing and rendering
# --------------------------------------------------------------------------- #

_FENCED_TAGS = (
    "email|history|message|sources?|draft|previous_draft|citations|feedback|"
    "example|label_guide|checks"
)
_TAG_RE = re.compile(rf"<(\s*/?\s*)({_FENCED_TAGS})\b", re.I)


def fence(text: str) -> str:
    """Neutralise our delimiter tags inside untrusted text (``</email>`` in an
    email body becomes ``&lt;/email>``), so the text can't break out of its tag."""
    return _TAG_RE.sub(lambda m: "&lt;" + m.group(1) + m.group(2), text or "")


def attr(value: str) -> str:
    """A value safe to place inside a double-quoted tag attribute."""
    return (
        one_line(value)
        .replace("&", "&amp;")
        .replace('"', "&quot;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def render_email(message: EmailMessage, *, limit: int = 6000) -> str:
    """The message to act on, inside ``<email>``: subject, sender name, body."""
    name = display_name(message.sender) or "(not given)"
    return (
        "<email>\n"
        f"Subject: {fence(one_line(message.subject))}\n"
        f"From: {fence(one_line(name))}\n\n"
        f"{fence(truncate(message_text(message), limit))}\n"
        "</email>"
    )


def render_history(
    messages: Sequence[EmailMessage], *, domains: Iterable[str] = (), limit: int = 800
) -> str:
    """Earlier messages (oldest first) inside ``<history>``, each truncated."""
    if not messages:
        return ""
    domains = set(domains)
    parts = ["<history>"]
    for i, m in enumerate(messages, 1):
        role = "support" if is_from_support(m, domains) else "customer"
        parts.append(
            f'<message index="{i}" from="{role}">\n'
            f"{fence(truncate(message_text(m), limit))}\n"
            "</message>"
        )
    parts.append("</history>")
    return "\n".join(parts)


def render_sources(retrieved: Sequence[RetrievedChunk], *, limit: int = 2000) -> str:
    """Knowledge-base passages, each as ``<source id=... title=...>``."""
    if not retrieved:
        return "<sources>\n(no sources were found)\n</sources>"
    parts = ["<sources>"]
    for r in retrieved:
        c = r.chunk
        parts.append(
            f'<source id="{attr(c.chunk_id)}" title="{attr(c.title)}" '
            f'type="{attr(c.source)}">\n{fence(truncate(c.text, limit))}\n</source>'
        )
    parts.append("</sources>")
    return "\n".join(parts)
