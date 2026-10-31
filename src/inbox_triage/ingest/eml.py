"""Parse RFC 5322 messages from .eml files, mbox archives and directories.

Mail in the wild is messy, so parsing never trusts a declared header blindly:

* headers are RFC 2047-decoded (also for messages parsed with the legacy
  ``compat32`` policy, as :mod:`mailbox` produces) and unfolded;
* the body prefers ``text/plain``, falls back to ``text/html`` (via
  :func:`~inbox_triage.ingest.clean.html_to_text`), skips attachments and
  attached messages, and decodes charsets defensively (unknown or wrong labels
  fall back to UTF-8, then Windows-1252, never raising);
* a malformed ``Date`` yields ``date=None`` instead of an exception;
* the stable ``id`` is a hash of the Message-ID, or of the content when the
  message has none, so re-ingesting the same mail gives the same ids.
"""

from __future__ import annotations

import email
import hashlib
import mailbox
import os
import re
from collections.abc import Iterable
from datetime import UTC, datetime
from email import policy
from email.header import decode_header, make_header
from email.message import Message
from email.utils import parsedate_to_datetime
from pathlib import Path

from inbox_triage.models import EmailMessage

from .clean import clean_body, html_to_text

__all__ = ["by_date", "load_mbox", "load_path", "parse_eml", "parse_message"]

_SUFFIXES = frozenset({".eml", ".mbox"})
_EARLIEST = datetime.min.replace(tzinfo=UTC)
_MSGID_RE = re.compile(r"<([^<>]+)>")

# Charset labels that mislead in real mail. ISO-8859-1 mail is nearly always
# Windows-1252 (smart quotes, the euro sign), as the WHATWG encoding spec also
# assumes; GB2312 / GBK are subsets of GB18030.
_CHARSET_ALIASES = {
    "iso-8859-1": "cp1252",
    "iso8859-1": "cp1252",
    "latin-1": "cp1252",
    "latin1": "cp1252",
    "gb2312": "gb18030",
    "gbk": "gb18030",
    "unknown-8bit": "utf-8",
    "x-unknown": "utf-8",
}


# --------------------------------------------------------------------------- #
# Headers
# --------------------------------------------------------------------------- #


def _raw_header(msg: Message, name: str) -> str | None:
    for key, value in msg.raw_items():
        if key.lower() == name.lower():
            return str(value)
    return None


def _header(msg: Message, name: str) -> str:
    """A header as decoded, unfolded text ("" when absent)."""
    try:
        value = msg.get(name)
    except Exception:  # a header the policy cannot parse: fall back to raw
        value = _raw_header(msg, name)
    if value is None:
        return ""
    text = str(value)
    if "=?" in text:  # compat32 messages hand back raw RFC 2047 encoded words
        try:
            text = str(make_header(decode_header(text)))
        except (LookupError, UnicodeError, ValueError):
            pass
    return " ".join(text.split())


def _msgids(value: str) -> list[str]:
    """Every ``<id>`` in a Message-ID-style header, de-duplicated, in order."""
    found = _MSGID_RE.findall(value)
    if not found:  # some clients drop the angle brackets
        found = [token for token in value.split() if "@" in token]
    ids: list[str] = []
    for raw in found:
        msgid = "<" + "".join(raw.split()) + ">"
        if msgid != "<>" and msgid not in ids:
            ids.append(msgid)
    return ids


def _first_msgid(value: str) -> str:
    ids = _msgids(value)
    if ids:
        return ids[0]
    token = value.strip()
    return f"<{token}>" if token and " " not in token else ""


def _parse_date(raw: str) -> datetime | None:
    if not raw:
        return None
    try:
        parsed = parsedate_to_datetime(raw)
    except (TypeError, ValueError, IndexError, OverflowError):
        return None
    if parsed.tzinfo is None:  # "-0000" means UTC with unknown local zone
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


# --------------------------------------------------------------------------- #
# Body
# --------------------------------------------------------------------------- #


def _decode_bytes(payload: bytes, charset: str) -> str:
    label = charset.strip().strip('"').lower()
    for codec in (_CHARSET_ALIASES.get(label, label), "utf-8", "cp1252"):
        try:
            return payload.decode(codec)
        except (LookupError, UnicodeDecodeError):
            continue
    return payload.decode("latin-1")  # maps every byte; never fails


def _decode_part(part: Message) -> str:
    try:
        payload = part.get_payload(decode=True)
    except Exception:  # a broken transfer encoding
        payload = None
    if not isinstance(payload, bytes):
        raw = part.get_payload()
        return raw if isinstance(raw, str) else ""
    text = _decode_bytes(payload, part.get_content_charset() or "utf-8")
    return text.lstrip("﻿")


def _is_attachment(part: Message) -> bool:
    if part.get_content_maintype() == "multipart":
        return False
    if part.get_content_disposition() == "attachment":
        return True
    try:
        return part.get_filename() is not None
    except Exception:  # an undecodable filename is still a filename
        return True


def _children(part: Message) -> list[Message]:
    payload = part.get_payload()
    return (
        [p for p in payload if isinstance(p, Message)]
        if isinstance(payload, list)
        else []
    )


def _part_text(part: Message) -> tuple[str, str] | None:
    """(text, "plain" | "html") for a body part, or None if it carries no body."""
    if _is_attachment(part):
        return None
    maintype = part.get_content_maintype()
    if maintype == "message":  # an attached message/rfc822 is an attachment
        return None
    if maintype == "multipart":
        found = [r for r in map(_part_text, _children(part)) if r and r[0].strip()]
        if not found:
            return None
        if part.get_content_subtype() == "alternative":
            # Prefer a non-empty text/plain rendering, then the HTML one.
            return next((r for r in found if r[1] == "plain"), found[0])
        # mixed / related / signed: the body may be split around inline images.
        kind = "plain" if any(k == "plain" for _, k in found) else "html"
        return "\n\n".join(t.strip("\n") for t, _ in found), kind
    ctype = part.get_content_type()
    if ctype == "text/plain":
        return _decode_part(part), "plain"
    if ctype == "text/html":
        return html_to_text(_decode_part(part)), "html"
    return None


def _body(msg: Message) -> str:
    found = _part_text(msg)
    text = found[0] if found else ""
    return text.replace("\r\n", "\n").replace("\r", "\n")


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #


def _stable_id(key: str) -> str:
    return (
        "m-"
        + hashlib.sha1(
            key.encode("utf-8", "surrogatepass"), usedforsecurity=False
        ).hexdigest()[:12]
    )


def parse_message(msg: Message) -> EmailMessage:
    """Normalise a parsed :class:`email.message.Message` into an EmailMessage.

    Works with messages from either the modern ``email.policy.default`` or the
    legacy ``compat32`` policy. ``id`` is ``"m-" + sha1(Message-ID)[:12]``; with
    no Message-ID it hashes sender, raw Date, subject and body instead.
    """
    message_id = _first_msgid(_header(msg, "Message-ID"))
    sender = _header(msg, "From")
    subject = _header(msg, "Subject")
    raw_date = _header(msg, "Date")
    body = _body(msg)
    key = message_id or "\x1f".join((sender, raw_date, subject, body))
    return EmailMessage(
        id=_stable_id(key),
        message_id=message_id,
        in_reply_to=_first_msgid(_header(msg, "In-Reply-To")),
        references=_msgids(_header(msg, "References")),
        sender=sender,
        to=_header(msg, "To"),
        subject=subject,
        date=_parse_date(raw_date),
        body=body,
        clean_body=clean_body(body),
    )


def parse_eml(data: bytes | str) -> EmailMessage:
    """Parse one RFC 5322 message (the contents of a ``.eml`` file)."""
    if isinstance(data, str):
        msg = email.message_from_string(data, policy=policy.default)
    else:
        msg = email.message_from_bytes(data, policy=policy.default)
    return parse_message(msg)


def by_date(messages: Iterable[EmailMessage]) -> list[EmailMessage]:
    """Oldest first; undated messages first, ties keep their input order."""

    def key(m: EmailMessage) -> datetime:
        if m.date is None:
            return _EARLIEST
        return m.date if m.date.tzinfo else m.date.replace(tzinfo=UTC)

    return sorted(messages, key=key)


def load_mbox(path: str | os.PathLike[str]) -> list[EmailMessage]:
    """Every message in an mbox file, sorted by date. The file is not modified.

    A non-empty file with no ``From `` separator line is read as one message.
    """
    box = mailbox.mbox(os.fspath(path), create=False)
    try:
        messages = [parse_eml(box.get_bytes(key)) for key in box.iterkeys()]
    finally:
        box.close()
    if not messages:
        data = Path(path).read_bytes()
        if data.strip():
            messages = [parse_eml(data)]
    return by_date(messages)


def _load_file(path: Path) -> list[EmailMessage]:
    suffix = path.suffix.lower()
    if suffix == ".eml":
        return [parse_eml(path.read_bytes())]
    if suffix == ".mbox":
        return load_mbox(path)
    raise ValueError(f"unsupported mail file (expected .eml or .mbox): {path.name}")


def load_path(path: str | os.PathLike[str]) -> list[EmailMessage]:
    """Load a ``.eml`` file, a ``.mbox`` file, or a directory of them.

    Directories are searched recursively (hidden files and directories are
    skipped) in a deterministic order. The result is sorted by date.
    """
    root = Path(path)
    if root.is_dir():
        files = sorted(
            f
            for f in root.rglob("*")
            if f.is_file()
            and f.suffix.lower() in _SUFFIXES
            and not any(part.startswith(".") for part in f.relative_to(root).parts)
        )
        return by_date(m for f in files for m in _load_file(f))
    if root.is_file():
        return by_date(_load_file(root))
    raise FileNotFoundError(f"no such mail file or directory: {root}")
