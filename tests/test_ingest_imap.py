"""IMAP reading against a fake server: no network, no real mailbox, ever."""

from __future__ import annotations

import imaplib
import locale
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from pydantic import SecretStr

from inbox_triage.config import Settings
from inbox_triage.ingest import ImapSource
from inbox_triage.ingest.imap import ImapError, _verified_ssl_client

FIXTURES = Path(__file__).parent / "fixtures" / "mail"
PASSWORD = "app-password-for-tests"  # synthetic, never a real credential


def raw(name: str) -> bytes:
    return (FIXTURES / name).read_bytes()


class FakeImap:
    """Records every call; serves a dict of UID -> RFC 5322 bytes."""

    instances: list[FakeImap] = []

    def __init__(
        self,
        host: str,
        port: int,
        *,
        timeout: float | None = None,
        mailbox: dict[int, bytes] | None = None,
        fail_on: str = "",
        status: dict[str, str] | None = None,
    ) -> None:
        self.host, self.port, self.timeout = host, port, timeout
        self.mailbox = mailbox if mailbox is not None else {}
        self.fail_on = fail_on
        self.status = status or {}
        self.calls: list[tuple[Any, ...]] = []
        self.logged_out = False
        FakeImap.instances.append(self)

    def _maybe_fail(self, command: str) -> None:
        if self.fail_on == command:
            raise imaplib.IMAP4.error(f"{command} failed (simulated)")

    def login(self, user: str, password: str) -> tuple[str, list[Any]]:
        self.calls.append(("login", user, password))
        self._maybe_fail("LOGIN")
        return "OK", [b"LOGIN completed"]

    def select(
        self, mailbox: str = "INBOX", readonly: bool = False
    ) -> tuple[str, list[Any]]:
        self.calls.append(("select", mailbox, readonly))
        self._maybe_fail("SELECT")
        if self.status.get("SELECT"):
            return self.status["SELECT"], [b"[NONEXISTENT] Unknown Mailbox"]
        return "OK", [str(len(self.mailbox)).encode()]

    def uid(self, command: str, *args: str) -> tuple[str, list[Any]]:
        self.calls.append(("uid", command, *args))
        self._maybe_fail(command)
        if command == "SEARCH":
            listing = " ".join(str(u) for u in sorted(self.mailbox))
            return "OK", [listing.encode()]
        if command == "FETCH":
            data: list[Any] = []
            for uid in args[0].split(","):
                body = self.mailbox[int(uid)]
                data.append((f"1 (UID {uid} BODY[] {{{len(body)}}}".encode(), body))
                data.append(b")")
            return "OK", data
        raise AssertionError(f"unexpected UID command {command}")

    def logout(self) -> tuple[str, list[Any]]:
        self.calls.append(("logout",))
        self.logged_out = True
        return "BYE", [b"logging out"]

    # A read-only reader must never call any of these.
    def store(self, *args: Any) -> None:  # pragma: no cover - asserted absent
        raise AssertionError("STORE must never be sent")

    def expunge(self) -> None:  # pragma: no cover - asserted absent
        raise AssertionError("EXPUNGE must never be sent")


@pytest.fixture(autouse=True)
def _reset_instances():
    FakeImap.instances.clear()


def factory(**options: Any):
    def build(host: str, port: int, *, timeout: float | None = None) -> FakeImap:
        return FakeImap(host, port, timeout=timeout, **options)

    return build


MAILBOX = {
    101: raw("gmail_reply.eml"),
    102: raw("iphone_reply.eml"),
    103: raw("outlook_reply.eml"),
    104: raw("forward.eml"),
}


def source(**options: Any) -> ImapSource:
    return ImapSource(
        "imap.example.com",
        993,
        "triage@example.com",
        SecretStr(PASSWORD),
        client_factory=factory(**options),
    )


def test_fetch_reads_without_modifying_the_mailbox():
    messages = source(mailbox=dict(MAILBOX)).fetch()
    (client,) = FakeImap.instances
    assert client.calls[0] == ("login", "triage@example.com", PASSWORD)
    assert client.calls[1] == ("select", "INBOX", True)  # EXAMINE: read-only
    fetches = [c for c in client.calls if c[:2] == ("uid", "FETCH")]
    assert fetches and all(c[3] == "(BODY.PEEK[])" for c in fetches)  # never sets \Seen
    assert {c[0] for c in client.calls} == {"login", "select", "uid", "logout"}
    assert client.logged_out
    assert [m.message_id for m in messages] == [  # parsed and sorted by date
        "<CAF-reply-2@mail.example.com>",
        "<iphone-3@mail.example.com>",
        "<AM0PR01MB1234.outlook-2291@example.org>",
        "<fwd-1@hearthly.example>",
    ]
    assert messages[0].clean_body.startswith("Hi,")


def test_limit_takes_the_newest_uids():
    source(mailbox=dict(MAILBOX)).fetch(limit=2)
    (client,) = FakeImap.instances
    assert ("uid", "FETCH", "103,104", "(BODY.PEEK[])") in client.calls


def test_large_fetches_are_batched():
    mailbox = {uid: raw("forward.eml") for uid in range(1, 121)}
    assert len(source(mailbox=mailbox).fetch(limit=120)) == 120
    fetches = [c for c in FakeImap.instances[0].calls if c[:2] == ("uid", "FETCH")]
    assert [len(c[2].split(",")) for c in fetches] == [50, 50, 20]


@pytest.mark.parametrize(
    ("kwargs", "criteria"),
    [
        ({}, ("ALL",)),
        ({"since": date(2026, 12, 1)}, ("SINCE", "01-Dec-2026")),
        ({"unseen_only": True}, ("UNSEEN",)),
        (
            {"since": date(2026, 3, 9), "unseen_only": True},
            ("SINCE", "09-Mar-2026", "UNSEEN"),
        ),
    ],
)
def test_search_criteria(kwargs, criteria):
    source(mailbox=dict(MAILBOX)).fetch(**kwargs)
    assert ("uid", "SEARCH", *criteria) in FakeImap.instances[0].calls


def test_since_uses_english_month_names_in_any_locale():
    original = locale.setlocale(locale.LC_TIME)
    for name in ("de_DE.UTF-8", "fr_FR.UTF-8"):
        try:
            locale.setlocale(locale.LC_TIME, name)
            break
        except locale.Error:
            continue
    try:
        source().fetch(since=date(2026, 5, 3))
    finally:
        locale.setlocale(locale.LC_TIME, original)
    assert ("uid", "SEARCH", "SINCE", "03-May-2026") in FakeImap.instances[0].calls


@pytest.mark.parametrize("command", ["LOGIN", "SELECT", "SEARCH", "FETCH"])
def test_logout_runs_when_a_command_fails(command):
    with pytest.raises(imaplib.IMAP4.error):
        source(mailbox=dict(MAILBOX), fail_on=command).fetch()
    assert FakeImap.instances[0].logged_out


def test_refused_select_raises_imap_error_without_secrets():
    with pytest.raises(ImapError, match="SELECT failed") as info:
        source(status={"SELECT": "NO"}).fetch()
    assert PASSWORD not in str(info.value)
    assert FakeImap.instances[0].logged_out


def test_folder_with_spaces_is_quoted():
    src = ImapSource(
        "imap.gmail.com",
        user="triage@example.com",
        password=PASSWORD,
        folder="[Gmail]/All Mail",
        client_factory=factory(),
    )
    src.fetch()
    assert FakeImap.instances[0].calls[1] == ("select", '"[Gmail]/All Mail"', True)


def test_empty_mailbox_and_zero_limit():
    assert source().fetch() == []
    assert source().fetch(limit=0) == []
    assert len(FakeImap.instances) == 1  # limit=0 never connects


def test_plain_string_password_and_repr_hide_credentials():
    src = ImapSource(
        "imap.example.com",
        993,
        "triage@example.com",
        PASSWORD,
        client_factory=factory(),
    )
    src.fetch()
    assert FakeImap.instances[0].calls[0] == ("login", "triage@example.com", PASSWORD)
    assert PASSWORD not in repr(src) and "triage@example.com" not in repr(src)
    assert PASSWORD not in str(vars(src))  # stored as SecretStr


def test_constructor_requires_credentials():
    with pytest.raises(ValueError, match="user, password"):
        ImapSource("imap.example.com")


def test_from_settings_builds_a_source():
    settings = Settings(
        imap_host="imap.example.com",
        imap_port=1993,
        imap_user="triage@example.com",
        imap_password=SecretStr(PASSWORD),
        imap_folder="Support",
    )
    src = ImapSource.from_settings(
        settings, client_factory=factory(mailbox={7: raw("forward.eml")})
    )
    assert (src.host, src.port, src.folder) == ("imap.example.com", 1993, "Support")
    assert [m.message_id for m in src.fetch()] == ["<fwd-1@hearthly.example>"]
    client = FakeImap.instances[0]
    assert (client.host, client.port) == ("imap.example.com", 1993)
    assert client.calls[1] == ("select", "Support", True)


def test_from_settings_names_missing_variables_never_values():
    settings = Settings(
        imap_host="imap.example.com", imap_user="", imap_password=SecretStr("")
    )
    with pytest.raises(ValueError) as info:
        ImapSource.from_settings(settings)
    message = str(info.value)
    assert (
        "INBOX_TRIAGE_IMAP_USER" in message and "INBOX_TRIAGE_IMAP_PASSWORD" in message
    )
    assert "INBOX_TRIAGE_IMAP_HOST" not in message
    assert "imap.example.com" not in message

    only_password = Settings(
        imap_host="", imap_user="", imap_password=SecretStr(PASSWORD)
    )
    with pytest.raises(ValueError) as info:
        ImapSource.from_settings(only_password)
    assert PASSWORD not in str(info.value)
    assert "INBOX_TRIAGE_IMAP_HOST" in str(info.value)


def test_from_settings_reads_the_environment():
    # conftest blanks INBOX_TRIAGE_IMAP_* so a developer's .env never leaks in.
    with pytest.raises(ValueError, match="INBOX_TRIAGE_IMAP_HOST"):
        ImapSource.from_settings(Settings())


def test_default_client_verifies_certificates(monkeypatch):
    seen: dict[str, Any] = {}

    def fake_ssl(
        host: str, port: int, *, ssl_context: Any, timeout: float | None
    ) -> str:
        seen.update(host=host, port=port, context=ssl_context, timeout=timeout)
        return "client"

    monkeypatch.setattr(imaplib, "IMAP4_SSL", fake_ssl)
    assert _verified_ssl_client("imap.example.com", 993, timeout=5.0) == "client"
    import ssl

    assert seen["context"].verify_mode == ssl.CERT_REQUIRED
    assert seen["context"].check_hostname is True
    assert seen["timeout"] == 5.0
