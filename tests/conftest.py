"""Suite-wide guards: no test reaches a real model, mailbox or network."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _no_real_claude(monkeypatch, tmp_path_factory):
    # A `claude-code` call a test forgot to fake fails fast instead of running
    # the signed-in Claude Code CLI on the developer's machine.
    missing = tmp_path_factory.getbasetemp() / "no-claude-in-tests"
    monkeypatch.setenv("INBOX_TRIAGE_CLAUDE_BIN", str(missing))


@pytest.fixture(autouse=True)
def _no_dotenv_secrets(monkeypatch):
    # A developer's .env must not leak IMAP credentials or keys into tests.
    for var in (
        "INBOX_TRIAGE_IMAP_HOST",
        "INBOX_TRIAGE_IMAP_USER",
        "INBOX_TRIAGE_IMAP_PASSWORD",
        "INBOX_TRIAGE_ANTHROPIC_API_KEY",
        "ANTHROPIC_API_KEY",
    ):
        monkeypatch.setenv(var, "")
    monkeypatch.setenv("INBOX_TRIAGE_OTEL_EXPORTER", "none")
