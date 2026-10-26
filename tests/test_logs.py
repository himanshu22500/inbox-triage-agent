import io
import json
import logging

from inbox_triage.logs import configure_logging, redact


def test_redact_masks_common_pii():
    text = (
        "Mail jane.doe@example.com or call (555) 010-1234; card 4111 1111 1111 1111, "
        "SSN 123-45-6789, lives at 42 Maple Grove Lane. Order HL-104233 is fine."
    )
    out = redact(text)
    for secret in (
        "jane.doe@example.com",
        "010-1234",
        "4111",
        "123-45-6789",
        "42 Maple",
    ):
        assert secret not in out
    assert "HL-104233" in out  # order numbers are not personal data
    assert "[REDACTED:email]" in out and "[REDACTED:card]" in out


def test_json_logs_are_redacted_including_extras_and_exceptions():
    stream = io.StringIO()
    handler = configure_logging(level="INFO", fmt="json", stream=stream)
    try:
        log = logging.getLogger("inbox_triage.test")
        log.info(
            "reply sent to %s", "ann@example.com", extra={"sender": "bo@example.org"}
        )
        try:
            raise ValueError("bad address 9 Elm Street")
        except ValueError:
            log.exception("failed for 555-010-9999")
    finally:
        logging.getLogger().removeHandler(handler)
    lines = [json.loads(line) for line in stream.getvalue().splitlines()]
    assert lines[0]["msg"] == "reply sent to [REDACTED:email]"
    assert lines[0]["sender"] == "[REDACTED:email]"
    assert lines[0]["level"] == "INFO" and lines[0]["logger"] == "inbox_triage.test"
    assert "555-010-9999" not in lines[1]["msg"]
    assert "Elm Street" not in lines[1]["exc"] and "ValueError" in lines[1]["exc"]
