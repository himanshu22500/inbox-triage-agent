"""Email ingestion: .eml / mbox files, IMAP, thread reconstruction, cleanup.

* :mod:`.eml` parses RFC 5322 messages into :class:`~inbox_triage.models.EmailMessage`.
* :mod:`.imap` reads a mailbox (Gmail included) read-only.
* :mod:`.threads` groups messages into :class:`~inbox_triage.models.EmailThread`.
* :mod:`.clean` reduces a body to the latest message (no quotes or signature).
"""

from .clean import clean_body, html_to_text, strip_quoted, strip_signature
from .eml import load_mbox, load_path, parse_eml, parse_message
from .imap import ImapError, ImapSource
from .threads import build_threads, normalize_subject

__all__ = [
    "ImapError",
    "ImapSource",
    "build_threads",
    "clean_body",
    "html_to_text",
    "load_mbox",
    "load_path",
    "normalize_subject",
    "parse_eml",
    "parse_message",
    "strip_quoted",
    "strip_signature",
]
