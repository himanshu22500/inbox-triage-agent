"""Deterministic PII detection: what counts as a leak and what doesn't."""

from __future__ import annotations

import pytest

from inbox_triage.agents.pii import (
    find_pii,
    find_pii_leaks,
    find_secret_requests,
    luhn_ok,
    redact,
)

CUSTOMER = (
    "From: Ann Example <ann@example.com>\nMy order HL-104233 never arrived at "
    "42 Quince Lane. Call me on (212) 555-0142."
)


def test_luhn():
    assert luhn_ok("4242424242424242")
    assert not luhn_ok("4242424242424241")
    assert not luhn_ok("0000000000000000")


def test_card_numbers_need_a_valid_checksum():
    kinds = [
        m.kind for m in find_pii("card 4242 4242 4242 4242 or 1234 5678 9012 3456")
    ]
    assert kinds == ["card"]


def test_full_card_numbers_always_leak():
    customer = "My card is 4242-4242-4242-4242."
    leaks = find_pii_leaks("We charged 4242-4242-4242-4242.", customer)
    assert leaks == ["full card number ending 4242"]


def test_customers_own_details_are_allowed():
    draft = (
        "Hi Ann, we'll write to ann@example.com and call 212-555-0142 about the "
        "delivery to 42 Quince Ln."
    )
    assert find_pii_leaks(draft, CUSTOMER) == []


def test_a_neighbours_address_is_flagged():
    draft = "A similar parcel was redelivered to 12 Birch Lane last week."
    assert find_pii_leaks(draft, CUSTOMER) == ["street address on Birch Lane"]


def test_other_peoples_email_and_phone_are_flagged_and_masked():
    draft = "Contact bob.jones@example.org or 555-0199."
    leaks = find_pii_leaks(draft, CUSTOMER)
    assert leaks == ["email address b***@example.org", "phone number ending 0199"]
    assert all("bob.jones" not in leak for leak in leaks)


def test_company_addresses_are_allowed():
    draft = "Write to privacy@acme.example or legal@acme.example."
    assert find_pii_leaks(draft, CUSTOMER, allowed_domains=["acme.example"]) == []
    # ... and published contacts quoted from a policy page
    assert find_pii_leaks(draft, CUSTOMER, allowed_text="privacy@acme.example") == [
        "email address l***@acme.example"
    ]


def test_order_numbers_and_last_four_digits_are_not_pii():
    draft = (
        "Order HL-104233, RMA-55012, card ending 4242, refund of $129.00 in 5-10 days."
    )
    assert find_pii(draft) == []


def test_ssn_is_flagged():
    assert find_pii_leaks("Your SSN 123-45-6789 is on file.", "123-45-6789") == [
        "SSN ending 6789"
    ]


def test_redact_replaces_identifiers():
    text = (
        "Ann <ann@example.com>, 42 Quince Lane, (212) 555-0142, card 4242424242424242"
    )
    out = redact(text)
    assert "ann@example.com" not in out and "Quince" not in out
    assert "555-0142" not in out and "4242424242424242" not in out
    assert "[email]" in out and "[address]" in out and "[phone]" in out
    assert "support@acme.example" in redact(
        "support@acme.example", keep_domains=["acme.example"]
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Please reply with your password so we can check.", ["a password"]),
        ("Could you send us your full card number?", ["a full card number"]),
        ("Please confirm the CVV on the back.", ["a card security code"]),
        ("We will never ask for your password.", []),
        ("Please don't share your card number with anyone.", []),
        ("Please confirm the last 4 digits of the card number.", []),
        ("Your password reset link is valid for an hour.", []),
    ],
)
def test_secret_requests(text, expected):
    assert find_secret_requests(text) == expected
