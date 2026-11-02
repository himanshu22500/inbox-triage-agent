"""Quote, signature and HTML cleanup (synthetic text on example domains only)."""

from __future__ import annotations

import pytest

from inbox_triage.ingest import clean_body, html_to_text, strip_quoted, strip_signature

# --------------------------------------------------------------------------- #
# strip_quoted
# --------------------------------------------------------------------------- #


def test_gmail_top_post_drops_attribution_and_quotes():
    text = (
        "The heater is still off.\n"
        "\n"
        "On Mon, Jan 5, 2026 at 10:00 AM Hearthly Support <support@hearthly.example> wrote:\n"
        "\n"
        "> Please try a reset.\n"
        "> \n"
        "> Hearthly Support\n"
    )
    assert strip_quoted(text) == "The heater is still off."


@pytest.mark.parametrize(
    "attribution",
    [
        "On Mon, Jan 5, 2026 at 10:00 AM Hearthly Support <\nsupport@hearthly.example> wrote:",
        "On Mon, Jan 5, 2026 at 10:00 AM Hearthly Support <support@hearthly.example>\nwrote:",
    ],
)
def test_attribution_wrapped_over_two_lines(attribution):
    text = f"Still broken.\n\n{attribution}\n\n> Please try a reset.\n"
    assert strip_quoted(text) == "Still broken."


def test_apple_mail_quoted_attribution():
    text = (
        "Still broken.\n"
        "\n"
        "> On Jan 5, 2026, at 10:00, Hearthly Support <support@hearthly.example> wrote:\n"
        ">\n"
        "> Please try a reset.\n"
    )
    assert strip_quoted(text) == "Still broken."


def test_localised_attributions():
    german = "Danke, geht wieder.\n\nAm 05.01.2026 um 10:00 schrieb Support <support@hearthly.example>:\n> Bitte neu starten."
    french = "Merci.\n\nLe lun. 5 janv. 2026 à 10:00, Support <support@hearthly.example> a écrit :\n> Bonjour"
    assert strip_quoted(german) == "Danke, geht wieder."
    assert strip_quoted(french) == "Merci."


def test_outlook_original_message_marker():
    text = (
        "Please cancel my plan.\n"
        "\n"
        "-----Original Message-----\n"
        "From: Hearthly Billing <billing@hearthly.example>\n"
        "Sent: Monday, January 5, 2026 10:00 AM\n"
        "Subject: Your invoice\n"
        "\n"
        "Your invoice is attached.\n"
    )
    assert strip_quoted(text) == "Please cancel my plan."


def test_outlook_header_block_without_separator():
    text = (
        "Please cancel my plan.\n"
        "\n"
        "From: Hearthly Billing <billing@hearthly.example>\n"
        "Sent: Monday, January 5, 2026 10:00 AM\n"
        "To: Ann Example <ann@example.com>\n"
        "Cc: billing-team@hearthly.example\n"
        "Subject: Your invoice\n"
        "\n"
        "Your invoice is attached.\n"
    )
    assert strip_quoted(text) == "Please cancel my plan."


def test_underscore_separator_followed_by_from_with_bold_labels():
    text = (
        "Yes, the serial is SN-2231.\n"
        "\n"
        "________________________________\n"
        "*From:* Hearthly Support <support@hearthly.example>\n"
        "*Sent:* Monday, January 5, 2026 10:00 AM\n"
        "*To:* Ann Example <ann@example.com>\n"
        "*Subject:* RE: Serial number\n"
        "\n"
        "What is the serial number?\n"
    )
    assert strip_quoted(text) == "Yes, the serial is SN-2231."


def test_german_outlook_header_block():
    text = (
        "Bitte stornieren.\n"
        "\n"
        "Von: Hearthly Billing <billing@hearthly.example>\n"
        "Gesendet: Montag, 5. Januar 2026 10:00\n"
        "An: Ann Example <ann@example.com>\n"
        "Betreff: Ihre Rechnung\n"
        "\n"
        "Rechnung anbei.\n"
    )
    assert strip_quoted(text) == "Bitte stornieren."


def test_a_lone_from_line_is_not_a_header_block():
    text = "From: my kitchen the noise is loud.\nIt started on Monday."
    assert strip_quoted(text) == text


def test_gmail_forward_is_kept_verbatim():
    text = (
        "Can billing pick this up?\n"
        "\n"
        "---------- Forwarded message ---------\n"
        "From: Priya Shah <priya.shah@example.net>\n"
        "Date: Thu, Jan 15, 2026 at 7:00 PM\n"
        "Subject: Refund still missing\n"
        "To: <support@hearthly.example>\n"
        "\n"
        "I returned the thermostat two weeks ago.\n"
    )
    assert strip_quoted(text) == text.strip()


def test_apple_forward_is_kept():
    text = (
        "See below.\n\nBegin forwarded message:\n\n"
        "From: Priya Shah <priya.shah@example.net>\n"
        "Subject: Refund\n\n"
        "Where is my refund?"
    )
    assert strip_quoted(text) == text


def test_quote_above_a_forward_marker_still_cut():
    text = (
        "Thanks, done.\n"
        "\n"
        "On Mon, Jan 5, 2026 at 10:00 AM Ops <ops@hearthly.example> wrote:\n"
        "> ---------- Forwarded message ---------\n"
        "> From: someone@example.com\n"
    )
    assert strip_quoted(text) == "Thanks, done."


def test_inline_reply_keeps_customer_lines():
    text = (
        "Answers below.\n"
        "\n"
        "On Mon, Jan 5, 2026 at 10:00 AM Hearthly Support <support@hearthly.example> wrote:\n"
        "> Which model do you have?\n"
        "\n"
        "The Thermo Pro 2.\n"
        "\n"
        "> And the serial number?\n"
        "\n"
        "SN-2231, bought in December.\n"
    )
    result = strip_quoted(text)
    assert "The Thermo Pro 2." in result
    assert "SN-2231, bought in December." in result
    assert "Answers below." in result
    assert ">" not in result
    assert "wrote:" not in result


def test_bottom_posted_reply_keeps_answer():
    text = "> Did the reset help?\n\nNo, it still shows E4."
    assert strip_quoted(text) == "No, it still shows E4."


def test_attribution_like_prose_without_quotes_is_kept():
    text = "On Monday my installer wrote:\nthe wiring is fine, so it must be the unit."
    assert strip_quoted(text) == text


def test_outlook_forward_without_comment_is_not_emptied():
    text = (
        "________________________________\n"
        "From: Priya Shah <priya.shah@example.net>\n"
        "Sent: Thursday, January 15, 2026 7:00 PM\n"
        "To: support@hearthly.example\n"
        "Subject: Refund still missing\n"
        "\n"
        "Where is my refund?\n"
    )
    assert "Where is my refund?" in strip_quoted(text)


def test_crlf_line_endings():
    text = (
        "Still broken.\r\n\r\nOn Mon, Jan 5, 2026, Support wrote:\r\n> Try a reset.\r\n"
    )
    assert strip_quoted(text) == "Still broken."


# --------------------------------------------------------------------------- #
# strip_signature
# --------------------------------------------------------------------------- #


def test_rfc3676_delimiter():
    text = "Please reset my password.\n\n-- \nAnn Example\nSome long quote I like to end with, always."
    assert strip_signature(text) == "Please reset my password."


def test_bare_double_dash_needs_a_signature_shaped_tail():
    signed = "Please reset my password.\n--\nAnn Example\n+1 555 0100"
    assert strip_signature(signed) == "Please reset my password."
    # A bare "--" used as a divider, followed by more request text, stays.
    prose = "Error log:\n--\nit shows E4 at night and the fan never stops"
    assert strip_signature(prose) == prose


def test_dash_dash_inside_text_survives():
    text = "The display flickers.\n-- the thermostat shows E4\nPlease advise."
    assert strip_signature(text) == text
    assert clean_body(text) == text


@pytest.mark.parametrize(
    "footer",
    [
        "Sent from my iPhone",
        "Sent from my Android",
        "Sent from my Samsung Galaxy S23",
        "Sent from Outlook for Android",
        "Get Outlook for iOS<https://aka.ms/o0ukef>",
        "Sent from Yahoo Mail on Android",
        "Sent from Mail for Windows",
    ],
)
def test_mobile_footers(footer):
    assert strip_signature(f"Where is my parcel?\n\n{footer}") == "Where is my parcel?"


def test_mobile_like_prose_is_kept():
    text = "Sent from my work laptop yesterday but it bounced."
    assert strip_signature(text) == text


def test_trailing_disclaimer_dropped():
    text = (
        "Please send the invoice again.\n"
        "\n"
        "CONFIDENTIALITY NOTICE: This message is intended only for the named recipient.\n"
        "If you have received this email in error, please delete it."
    )
    assert strip_signature(text) == "Please send the invoice again."


def test_disclaimer_phrase_inside_a_request_is_kept():
    text = "This email is confidential to me, but can you confirm my new address?"
    assert strip_signature(text) == text


def test_contact_block_after_signoff_dropped_with_signoff():
    text = (
        "We were charged twice for INV-2291.\n"
        "\n"
        "Best regards,\n"
        "Chidi Okafor\n"
        "Head of Operations | Northwind Example Ltd\n"
        "T: +44 20 7946 0000\n"
        "chidi.okafor@example.org\n"
        "www.northwind.example\n"
    )
    assert strip_signature(text) == "We were charged twice for INV-2291."


def test_signoff_with_name_only():
    assert (
        strip_signature("Where is my parcel?\n\nThanks,\nDana") == "Where is my parcel?"
    )
    assert strip_signature("Where is my parcel?\n\nCheers!") == "Where is my parcel?"


def test_contact_block_then_disclaimer_without_blank_line():
    text = (
        "Refund please.\n\nKind regards,\nDana Reyes\nwww.example.com\n"
        "This email and any attachments are confidential and may be privileged."
    )
    assert strip_signature(text) == "Refund please."


def test_signoff_followed_by_request_text_is_kept():
    text = "Thanks!\n\nAlso my order HX-1 never arrived."
    assert strip_signature(text) == text


def test_signoff_followed_by_ps_is_kept():
    text = (
        "Can you check my order?\n\nThanks,\nDana\n\nP.S. The order number is HX-4821"
    )
    assert "HX-4821" in strip_signature(text)


def test_contact_block_without_signoff_is_kept():
    text = "Please call me back.\n\nDana Reyes\n+1 555 0100"
    assert strip_signature(text) == text


def test_signature_only_message_is_not_emptied():
    assert strip_signature("Thanks!") == "Thanks!"


# --------------------------------------------------------------------------- #
# html_to_text
# --------------------------------------------------------------------------- #


def test_html_paragraphs_breaks_and_entities():
    html = "<p>Hello &amp; welcome,</p><p>Line one<br>Line two&nbsp;&mdash; end</p>"
    # &nbsp; is whitespace like any other and collapses to one space.
    assert html_to_text(html) == "Hello & welcome,\n\nLine one\nLine two — end"


def test_html_drops_script_style_head_and_comments():
    html = (
        "<html><head><title>Title</title><style>p{color:red}</style></head>"
        "<body><!--[if mso]>outlook only<![endif]--><p>Visible</p>"
        "<script>track()</script><noscript>no js</noscript></body></html>"
    )
    assert html_to_text(html) == "Visible"


def test_html_lists_divs_and_self_closing_br():
    html = "<div>Items:</div><ul><li>Thermostat</li><li>Bracket</li></ul><div>a<br/>b</div><div><br></div><div>c</div>"
    assert html_to_text(html) == "Items:\n\n- Thermostat\n- Bracket\n\na\nb\n\nc"


def test_html_blockquotes_become_quote_markers():
    html = (
        "<p>New text</p><blockquote><p>Old text</p>"
        "<blockquote>Older text</blockquote></blockquote>"
    )
    text = html_to_text(html)
    assert "> Old text" in text
    assert ">> Older text" in text
    assert strip_quoted(text) == "New text"


def test_html_preformatted_keeps_spacing():
    html = "<pre>E4  10:00\nE4  10:05</pre>"
    assert html_to_text(html) == "E4  10:00\nE4  10:05"


def test_html_outlook_reply_is_cut_by_clean_body():
    html = (
        "<div>Please refund the duplicate charge.</div>"
        '<hr style="display:inline-block;width:98%">'
        '<div id="divRplyFwdMsg"><b>From:</b> Hearthly Billing &lt;billing@hearthly.example&gt;<br>'
        "<b>Sent:</b> Monday, January 5, 2026 10:00 AM<br>"
        "<b>To:</b> Ann Example &lt;ann@example.com&gt;<br>"
        "<b>Subject:</b> Your invoice</div><div>Invoice attached.</div>"
    )
    assert clean_body(html_to_text(html)) == "Please refund the duplicate charge."


def test_html_table_cells_are_separated():
    html = "<table><tr><td>Order</td><td>HX-4821</td></tr><tr><td>Total</td><td>$49</td></tr></table>"
    assert html_to_text(html) == "Order HX-4821\nTotal $49"


# --------------------------------------------------------------------------- #
# clean_body
# --------------------------------------------------------------------------- #


def test_clean_body_normalises_whitespace():
    text = "Hello,   \n\n\n\n\nMy\xa0order is late.  \n\n\n"
    assert clean_body(text) == "Hello,\n\nMy order is late."


def test_clean_body_full_reply():
    text = (
        "Hi,\n"
        "\n"
        "The replacement also shows E4. Can you refund me instead?\n"
        "\n"
        "Thanks,\n"
        "Dana Reyes\n"
        "\n"
        "Sent from my iPhone\n"
        "\n"
        "On Mon, Jan 5, 2026 at 10:00 AM Hearthly Support <support@hearthly.example> wrote:\n"
        "\n"
        "> Hello Dana,\n"
        "> We shipped a replacement.\n"
    )
    assert (
        clean_body(text)
        == "Hi,\n\nThe replacement also shows E4. Can you refund me instead?"
    )


def test_clean_body_inline_reply_with_signature():
    text = (
        "On Mon, Jan 5, 2026, Hearthly Support <support@hearthly.example> wrote:\n"
        "> Which model?\n"
        "Thermo Pro 2.\n"
        "> Serial?\n"
        "SN-2231\n"
        "\n"
        "Thanks,\n"
        "Dana\n"
    )
    assert clean_body(text) == "Thermo Pro 2.\nSN-2231"
