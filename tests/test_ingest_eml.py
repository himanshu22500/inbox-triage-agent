"""MIME parsing and file loading (synthetic fixtures on example domains only)."""

from __future__ import annotations

import email
import email.policy
import mailbox
import shutil
from datetime import UTC, datetime
from email.message import EmailMessage as MimeMessage
from pathlib import Path

import pytest

from inbox_triage.ingest import load_mbox, load_path, parse_eml, parse_message

FIXTURES = Path(__file__).parent / "fixtures" / "mail"


def _fixture(name: str):
    return parse_eml((FIXTURES / name).read_bytes())


def _mime(body: str = "Hello", **headers: str) -> MimeMessage:
    msg = MimeMessage()
    msg["From"] = headers.pop("From", "Ann Example <ann@example.com>")
    msg["To"] = headers.pop("To", "support@hearthly.example")
    msg["Subject"] = headers.pop("Subject", "Question")
    msg["Date"] = headers.pop("Date", "Mon, 05 Jan 2026 10:00:00 +0000")
    for name, value in headers.items():
        msg[name.replace("_", "-")] = value
    msg.set_content(body)
    return msg


# --------------------------------------------------------------------------- #
# Fixtures: the common shapes of real-world mail
# --------------------------------------------------------------------------- #


def test_gmail_multipart_alternative_prefers_plain_text():
    m = _fixture("gmail_reply.eml")
    assert m.message_id == "<CAF-reply-2@mail.example.com>"
    assert m.in_reply_to == "<support-1@hearthly.example>"
    assert m.references == [
        "<thermo-0@mail.example.com>",
        "<support-1@hearthly.example>",
    ]
    assert m.sender == "Dana Reyes <dana.reyes@example.com>"
    assert m.to == "Hearthly Support <support@hearthly.example>"
    assert m.subject == "Re: Thermostat shows E4 after update"
    assert m.date == datetime(2026, 1, 6, 14, 15, tzinfo=UTC)
    assert m.date.tzinfo is UTC
    assert "> Please hold the reset button" in m.body  # body keeps history
    assert "<div" not in m.body  # the text/plain part was used
    assert m.clean_body == (
        "Hi,\n\nI tried the reset you suggested but the display still shows E4 and the\n"
        "heating won't start. Can you send a replacement unit?"
    )
    assert m.id.startswith("m-") and len(m.id) == 14


def test_outlook_quoted_printable_windows_1252():
    m = _fixture("outlook_reply.eml")
    assert "€15.00" in m.body
    assert "finance team’s reference" in m.body
    assert m.sender == '"Okafor, Chidi" <chidi.okafor@example.org>'
    assert m.clean_body == (
        "Hello,\n\nWe were charged €15.00 twice for invoice INV-2291 – please refund "
        "the duplicate. Our finance team’s reference is FIN-778."
    )


def test_html_only_message_falls_back_to_html():
    m = _fixture("html_only.eml")
    assert "<" not in m.body.replace("<orders@", "")
    assert "trackOpen" not in m.body and "color: #333" not in m.body
    assert "Ignore this title" not in m.body
    assert "> Your order HX-4821 has shipped." in m.body
    assert m.clean_body == (
        "Hello Hearthly team,\n\nMy order HX-4821 arrived with a cracked screen & a bent "
        "bracket.\nCan I get a replacement?"
    )


def test_rfc2047_headers_and_latin1_body():
    m = _fixture("latin1_french.eml")
    assert m.subject == "Réclamation : thermostat défectueux"
    assert m.sender == "René Martin <rene.martin@example.com>"
    assert m.clean_body == (
        "Bonjour,\n\nLe thermostat affiche une erreur après la mise à jour. "
        "Pouvez-vous m'aider ?"
    )
    assert m.date == datetime(2026, 1, 12, 7, 5, tzinfo=UTC)


def test_attachments_are_skipped():
    m = _fixture("with_attachment.eml")
    assert m.body.strip() == (
        "Please find the return receipt attached. When will the refund arrive?"
    )
    assert "ATTACHMENT TEXT" not in m.body
    assert "PDF" not in m.body


def test_missing_message_id_and_unparsable_date():
    m = _fixture("no_id_bad_date.eml")
    assert m.message_id == ""
    assert m.date is None
    assert m.id.startswith("m-") and len(m.id) == 14
    assert _fixture("no_id_bad_date.eml").id == m.id  # deterministic
    other = parse_eml(
        (FIXTURES / "no_id_bad_date.eml").read_bytes().replace(b"few", b"many")
    )
    assert other.id != m.id  # the content hash covers the body


def test_forward_keeps_forwarded_content():
    m = _fixture("forward.eml")
    assert "Can someone in billing pick this up?" in m.clean_body
    assert "still have no refund" in m.clean_body


def test_iphone_reply_with_folded_references():
    m = _fixture("iphone_reply.eml")
    assert len(m.references) == 4
    assert m.references[-1] == "<support-2@hearthly.example>"
    assert m.clean_body == "The replacement code didn't work either."


# --------------------------------------------------------------------------- #
# Built in code: charsets, structure, headers
# --------------------------------------------------------------------------- #


def test_id_is_sha1_of_message_id():
    import hashlib

    m = parse_message(_mime(Message_ID="<abc@example.com>"))
    assert m.id == "m-" + hashlib.sha1(b"<abc@example.com>").hexdigest()[:12]


@pytest.mark.parametrize(
    ("charset", "text"),
    [
        ("koi8-r", "Привет, где мой заказ?"),
        ("windows-1251", "Привет, где мой заказ?"),
        ("shift_jis", "注文はどこですか"),
        ("iso-2022-jp", "注文はどこですか"),
    ],
)
def test_non_utf8_charsets(charset, text):
    msg = MimeMessage()
    msg["Subject"] = "Order"
    msg.set_content(text, charset=charset)
    assert parse_message(msg).body.strip() == text


def test_unknown_charset_falls_back_to_utf8_then_cp1252():
    raw = (
        b"Subject: x\nContent-Type: text/plain; charset=x-made-up\n"
        b"Content-Transfer-Encoding: 8bit\n\nCaf\xc3\xa9 au lait\n"
    )
    assert parse_eml(raw).body.strip() == "Café au lait"
    mislabelled = raw.replace(b"x-made-up", b"us-ascii").replace(b"\xc3\xa9", b"\xe9")
    assert parse_eml(mislabelled).body.strip() == "Café au lait"


def test_8bit_latin1_body():
    raw = (
        "Subject: x\nContent-Type: text/plain; charset=iso-8859-1\n"
        "Content-Transfer-Encoding: 8bit\n\nCaf\xe9 \x80 5\n"
    ).encode("latin-1")
    assert (
        parse_eml(raw).body.strip() == "Café € 5"
    )  # labels say latin-1, bytes say cp1252


def test_empty_plain_alternative_falls_back_to_html():
    msg = _mime(" ")
    msg.add_alternative("<p>Only the <b>HTML</b> part has text.</p>", subtype="html")
    assert parse_message(msg).body == "Only the HTML part has text."


def test_split_plain_body_around_inline_image_is_joined():
    msg = MimeMessage()
    msg["Subject"] = "Photo of the damage"
    msg.make_mixed()
    first = MimeMessage()
    first.set_content("Here is the photo:")
    image = MimeMessage()
    image.set_content(
        b"\x89PNG fake",
        maintype="image",
        subtype="png",
        disposition="inline",
        filename="crack.png",
    )
    second = MimeMessage()
    second.set_content("The crack is on the left side.")
    for part in (first, image, second):
        msg.attach(part)
    body = parse_message(msg).body
    assert "Here is the photo:" in body and "The crack is on the left side." in body
    assert "PNG" not in body


def test_attached_message_is_not_used_as_body():
    inner = _mime("Inner message text", Subject="Original")
    outer = MimeMessage()
    outer["Subject"] = "Fwd: Original"
    outer.add_alternative("<p>See the attached message.</p>", subtype="html")
    outer.add_attachment(inner)
    m = parse_message(outer)
    assert m.body == "See the attached message."


def test_attachment_only_message_has_empty_body():
    msg = MimeMessage()
    msg["Subject"] = "Scan"
    msg.add_attachment(
        b"%PDF fake", maintype="application", subtype="pdf", filename="scan.pdf"
    )
    m = parse_message(msg)
    assert m.body == "" and m.clean_body == ""


def test_dates_are_converted_to_utc():
    m = parse_message(_mime(Date="Mon, 05 Jan 2026 10:00:00 +0530"))
    assert m.date == datetime(2026, 1, 5, 4, 30, tzinfo=UTC)
    naive = parse_message(_mime(Date="Mon, 05 Jan 2026 10:00:00 -0000"))
    assert naive.date == datetime(2026, 1, 5, 10, 0, tzinfo=UTC)
    impossible = parse_message(_mime(Date="Mon, 31 Feb 2026 10:00:00 +0000"))
    assert impossible.date is None


def test_reference_headers_are_normalised():
    raw = (
        b"Message-ID: no-brackets@example.com\n"
        b"In-Reply-To: <p1@example.com> (Ann's message of Monday)\n"
        b"References: <r0@example.com>\n <p1@example.com> <p1@example.com>\n"
        b"Subject: x\n\nbody\n"
    )
    m = parse_eml(raw)
    assert m.message_id == "<no-brackets@example.com>"
    assert m.in_reply_to == "<p1@example.com>"
    assert m.references == ["<r0@example.com>", "<p1@example.com>"]


def test_compat32_message_headers_are_decoded():
    raw = (FIXTURES / "latin1_french.eml").read_bytes()
    legacy = email.message_from_bytes(raw, policy=email.policy.compat32)
    m = parse_message(legacy)
    assert m.subject == "Réclamation : thermostat défectueux"
    assert m.sender == "René Martin <rene.martin@example.com>"
    assert m == parse_eml(raw)


def test_parse_eml_accepts_str():
    m = parse_eml("Subject: Hi\nMessage-ID: <s@example.com>\n\nWhere is my order?\n")
    assert m.subject == "Hi" and m.clean_body == "Where is my order?"


# --------------------------------------------------------------------------- #
# mbox and directories
# --------------------------------------------------------------------------- #

_ORDERED = [  # every dated fixture, oldest first
    "gmail_reply.eml",
    "iphone_reply.eml",
    "outlook_reply.eml",
    "html_only.eml",
    "latin1_french.eml",
    "with_attachment.eml",
    "forward.eml",
]


def _write_mbox(path: Path, names: list[str]) -> None:
    box = mailbox.mbox(path)
    try:
        for name in names:
            box.add((FIXTURES / name).read_bytes())
        box.flush()
    finally:
        box.close()


def test_mbox_round_trip(tmp_path):
    path = tmp_path / "archive.mbox"
    _write_mbox(path, list(reversed(_ORDERED)))
    before = path.read_bytes()
    loaded = load_mbox(path)
    assert [m.id for m in loaded] == [_fixture(n).id for n in _ORDERED]
    assert loaded == [_fixture(n) for n in _ORDERED]
    assert path.read_bytes() == before  # read-only


def test_mbox_without_from_line_is_one_message(tmp_path):
    path = tmp_path / "single.mbox"
    shutil.copy(FIXTURES / "forward.eml", path)
    assert [m.message_id for m in load_mbox(path)] == ["<fwd-1@hearthly.example>"]


def test_load_path_single_files(tmp_path):
    assert [m.message_id for m in load_path(FIXTURES / "forward.eml")] == [
        "<fwd-1@hearthly.example>"
    ]
    path = tmp_path / "two.mbox"
    _write_mbox(path, ["forward.eml", "gmail_reply.eml"])
    assert len(load_path(path)) == 2


def test_load_path_directory_recursive_and_sorted(tmp_path):
    nested = tmp_path / "2026" / "january"
    nested.mkdir(parents=True)
    shutil.copy(FIXTURES / "forward.eml", tmp_path / "forward.eml")
    shutil.copy(FIXTURES / "outlook_reply.eml", nested / "OUTLOOK.EML")
    shutil.copy(FIXTURES / "no_id_bad_date.eml", nested / "undated.eml")
    _write_mbox(nested / "older.mbox", ["gmail_reply.eml", "iphone_reply.eml"])
    (tmp_path / "notes.txt").write_text("not mail")
    hidden = tmp_path / ".cache"
    hidden.mkdir()
    shutil.copy(FIXTURES / "html_only.eml", hidden / "skip.eml")

    loaded = load_path(tmp_path)
    assert [m.subject for m in loaded] == [
        "App keeps logging me out",  # undated sorts first
        "Re: Thermostat shows E4 after update",
        "Re: Thermostat shows E4 after update",
        "RE: Invoice INV-2291 charged twice",
        "Fwd: Refund still missing",
    ]
    assert load_path(str(tmp_path)) == loaded  # str paths work, order is stable


def test_load_path_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_path(tmp_path / "missing")
    other = tmp_path / "mail.txt"
    other.write_text("Subject: x\n\nbody")
    with pytest.raises(ValueError, match="unsupported"):
        load_path(other)


def test_malformed_input_never_raises():
    raw = (
        b"From: =?x-bogus?Q?Ann?= <ann@example.com>\n"
        b"Subject: =?utf-8?B?not-base64!!?=\n"
        b"Date: Mon, 99 Foo 2026 25:61:00 +9999\n"
        b"Content-Type: text/plain; charset=utf-8\n"
        b"Content-Transfer-Encoding: base64\n\n"
        b"@@@ not base64 @@@\n"
    )
    m = parse_eml(raw)
    assert m.date is None
    assert "ann@example.com" in m.sender
    assert isinstance(m.body, str) and m.id.startswith("m-")
