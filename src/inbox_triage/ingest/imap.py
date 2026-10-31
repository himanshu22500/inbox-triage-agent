"""Read mail from an IMAP mailbox (Gmail included) without changing it.

The mailbox is opened with ``EXAMINE`` (``select(readonly=True)``) and bodies are
fetched with ``BODY.PEEK[]``, so nothing is marked read, moved or deleted. The
password is a :class:`~pydantic.SecretStr`, unwrapped only for ``LOGIN``, and
never logged; logs carry counts only, never addresses or message content.
"""

from __future__ import annotations

import imaplib
import logging
import ssl
from collections.abc import Callable, Iterator, Sequence
from datetime import date
from typing import TYPE_CHECKING, Any, Protocol

from pydantic import SecretStr

from inbox_triage.models import EmailMessage

from .eml import by_date, parse_eml

if TYPE_CHECKING:
    from inbox_triage.config import Settings

__all__ = ["ImapError", "ImapSource"]

log = logging.getLogger(__name__)

_MONTHS = (
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
)
_FETCH_BATCH = 50  # UIDs per FETCH command
_MAILBOX_SPECIALS = frozenset(' ()"\\{%*]')


class ImapError(RuntimeError):
    """The server refused a command (the message never contains credentials)."""


class ImapClient(Protocol):
    """The subset of :class:`imaplib.IMAP4` that :class:`ImapSource` uses."""

    def login(self, user: str, password: str) -> tuple[str, list[Any]]: ...
    def select(
        self, mailbox: str = ..., readonly: bool = ...
    ) -> tuple[str, list[Any]]: ...
    def uid(self, command: str, *args: str) -> tuple[str, list[Any]]: ...
    def logout(self) -> tuple[str, list[Any]]: ...


def _verified_ssl_client(
    host: str, port: int, *, timeout: float | None = None
) -> imaplib.IMAP4_SSL:
    """``imaplib.IMAP4_SSL`` with certificate and hostname checks switched on.

    imaplib's own default SSL context verifies neither.
    """
    context = ssl.create_default_context()
    return imaplib.IMAP4_SSL(host, port, ssl_context=context, timeout=timeout)


def _imap_date(day: date) -> str:
    """IMAP's ``01-Dec-2026`` format; English month names regardless of locale."""
    return f"{day.day:02d}-{_MONTHS[day.month - 1]}-{day.year}"


def _quote_mailbox(name: str) -> str:
    """Quote a mailbox name with spaces or specials (``[Gmail]/All Mail``)."""
    if len(name) >= 2 and name[0] == name[-1] == '"':
        return name
    if name and not (set(name) & _MAILBOX_SPECIALS):
        return name
    return '"' + name.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _chunks(items: Sequence[str], size: int) -> Iterator[Sequence[str]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def _check(response: tuple[str, list[Any]], command: str) -> list[Any]:
    status, data = response
    if status != "OK":
        detail = b" ".join(d for d in data if isinstance(d, bytes)).decode(
            "utf-8", "replace"
        )
        raise ImapError(f"IMAP {command} failed: {status} {detail}".strip())
    return data


def _literals(data: list[Any]) -> list[bytes]:
    """The message bytes in a FETCH response (``[(b'1 (UID 7 BODY[] {n}', raw), b')']``)."""
    return [
        bytes(item[1])
        for item in data
        if isinstance(item, tuple)
        and len(item) >= 2
        and isinstance(item[1], bytes | bytearray)
    ]


class ImapSource:
    """Fetch recent messages from one IMAP folder, read-only.

    Gmail works with ``host="imap.gmail.com"`` and an app password (Google
    account -> Security -> App passwords; IMAP must be enabled). OAuth2 /
    XOAUTH2 login is not implemented yet, and non-ASCII folder names (modified
    UTF-7) are not encoded.

    ``client_factory(host, port, timeout=...)`` builds the connection; the
    default is ``imaplib.IMAP4_SSL`` with a verifying SSL context. Tests pass a
    fake so nothing touches the network.
    """

    def __init__(
        self,
        host: str,
        port: int = 993,
        user: str = "",
        password: SecretStr | str = "",
        folder: str = "INBOX",
        *,
        client_factory: Callable[..., ImapClient] = _verified_ssl_client,
        timeout: float | None = 30.0,
    ) -> None:
        secret = password if isinstance(password, SecretStr) else SecretStr(password)
        missing = [
            name
            for name, empty in (
                ("host", not host),
                ("user", not user),
                ("password", len(secret) == 0),
            )
            if empty
        ]
        if missing:
            raise ValueError(f"ImapSource needs a {', '.join(missing)}")
        self.host = host
        self.port = port
        self.user = user
        self.folder = folder or "INBOX"
        self.timeout = timeout
        self._password = secret
        self._client_factory = client_factory

    def __repr__(self) -> str:  # never the user or the password
        return (
            f"ImapSource(host={self.host!r}, port={self.port}, folder={self.folder!r})"
        )

    @classmethod
    def from_settings(
        cls,
        settings: Settings | None = None,
        *,
        client_factory: Callable[..., ImapClient] = _verified_ssl_client,
    ) -> ImapSource:
        """Build from ``INBOX_TRIAGE_IMAP_*`` settings.

        Raises ``ValueError`` naming the missing variables (never any values).
        """
        if settings is None:
            from inbox_triage.config import get_settings

            settings = get_settings()
        missing = [
            var
            for var, empty in (
                ("INBOX_TRIAGE_IMAP_HOST", not settings.imap_host),
                ("INBOX_TRIAGE_IMAP_USER", not settings.imap_user),
                ("INBOX_TRIAGE_IMAP_PASSWORD", len(settings.imap_password) == 0),
            )
            if empty
        ]
        if missing:
            raise ValueError(
                "IMAP is not configured: set "
                + ", ".join(missing)
                + " (environment or .env)"
            )
        return cls(
            settings.imap_host,
            settings.imap_port,
            settings.imap_user,
            settings.imap_password,
            settings.imap_folder,
            client_factory=client_factory,
        )

    def fetch(
        self,
        limit: int = 50,
        since: date | None = None,
        unseen_only: bool = False,
    ) -> list[EmailMessage]:
        """The newest ``limit`` messages (by UID), oldest first.

        ``since`` filters by internal date (IMAP ``SINCE``, day granularity);
        ``unseen_only`` keeps unread messages. The mailbox is never modified and
        the connection is always logged out, also when a command fails.
        """
        if limit <= 0:
            return []
        client = self._client_factory(self.host, self.port, timeout=self.timeout)
        try:
            client.login(self.user, self._password.get_secret_value())
            _check(client.select(_quote_mailbox(self.folder), readonly=True), "SELECT")
            uids = self._search(client, since, unseen_only)[-limit:]
            messages: list[EmailMessage] = []
            for chunk in _chunks(uids, _FETCH_BATCH):
                data = _check(
                    client.uid("FETCH", ",".join(chunk), "(BODY.PEEK[])"), "FETCH"
                )
                messages.extend(parse_eml(raw) for raw in _literals(data))
            log.debug(
                "imap: fetched %d of %d matching messages", len(messages), len(uids)
            )
            return by_date(messages)
        finally:
            try:
                client.logout()
            except Exception as exc:  # the result (or the original error) wins
                log.debug("imap: logout failed (%s)", type(exc).__name__)

    @staticmethod
    def _search(client: ImapClient, since: date | None, unseen_only: bool) -> list[str]:
        criteria: list[str] = []
        if since is not None:
            criteria += ["SINCE", _imap_date(since)]
        if unseen_only:
            criteria.append("UNSEEN")
        data = _check(client.uid("SEARCH", *(criteria or ["ALL"])), "SEARCH")
        found = {
            int(token)
            for chunk in data
            if isinstance(chunk, bytes)
            for token in chunk.split()
        }
        return [str(uid) for uid in sorted(found)]
