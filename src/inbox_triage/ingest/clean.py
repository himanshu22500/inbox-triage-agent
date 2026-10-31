"""Reduce a raw email body to the latest message: the text triage should read.

Real mail carries the whole conversation: quoted replies, Outlook header
blocks, signatures, "Sent from my iPhone" footers and legal disclaimers. The
classifier and the drafter need only what the sender just wrote, so this module
peels those layers off.

Three principles hold throughout:

* **Conservative.** Every rule needs a strong structural signal (an attribution
  line *followed by* ``>`` quotes, an exact ``-- `` delimiter, a whole-line
  sign-off followed by signature-shaped lines...). Losing a customer's request
  costs more than leaving some noise in, so when in doubt the text stays.
* **Never empty.** No cut removes everything: if nothing would remain above a
  cut point, that history *is* the content (an Outlook forward with no comment).
* **Forwards are content.** A forwarded message is what the sender wants us to
  read, so everything from a forward marker down is kept verbatim.

Signature policy: a sign-off ("Thanks,", "Best regards,"...) is dropped together
with everything after it (name, title, phone, disclaimer), consistently, as long
as what follows looks like a signature. The sender's name is already in the
``From`` header, and dropping the block keeps phone numbers away from the model.
A contact block *without* a sign-off is left alone: it is too easy to confuse
with a short request.
"""

from __future__ import annotations

import re
from html.parser import HTMLParser

__all__ = ["clean_body", "html_to_text", "strip_quoted", "strip_signature"]

# --------------------------------------------------------------------------- #
# Shared helpers
# --------------------------------------------------------------------------- #

_QUOTE_RE = re.compile(r"^[ \t]*>")
# A line made only of rule characters: "-----", "_____", "=====".
_RULE_RE = re.compile(r"^[-_=*~]{3,}$")


def _lines(text: str) -> list[str]:
    return text.replace("\r\n", "\n").replace("\r", "\n").split("\n")


def _join(lines: list[str]) -> str:
    """Join lines, dropping blank lines at either end."""
    start, end = 0, len(lines)
    while start < end and not lines[start].strip():
        start += 1
    while end > start and not lines[end - 1].strip():
        end -= 1
    return "\n".join(lines[start:end])


def _has_content(lines: list[str]) -> bool:
    return any(line.strip() for line in lines)


def _next_content(lines: list[str], start: int) -> int | None:
    for j in range(start, len(lines)):
        if lines[j].strip():
            return j
    return None


# --------------------------------------------------------------------------- #
# Quoted reply history
# --------------------------------------------------------------------------- #

# Gmail "---------- Forwarded message ---------", Thunderbird "-------- Forwarded
# Message --------", Apple Mail "Begin forwarded message:".
_FORWARD_RE = re.compile(
    r"^(?:-{2,}\s*Forwarded message\s*-{2,}|Begin forwarded message:)$", re.I
)
# Outlook / Thunderbird "-----Original Message-----".
_ORIGINAL_RE = re.compile(r"^-{2,}\s*Original Message\s*-{2,}$", re.I)
# Outlook's horizontal rule in plain text (and what html_to_text renders <hr> as).
_SEPARATOR_RE = re.compile(r"^_{8,}$")
# "From: x", "*From:* x" (Gmail's plain-text rendering of Outlook's bold labels).
_HEADER_RE = re.compile(r"^\*?([^\W\d_]+)\*?:\*?(?:\s|$)")
_FROM_WORDS = frozenset({"from", "von", "de", "van", "da"})
_SENT_WORDS = frozenset(
    {"sent", "date", "gesendet", "datum", "envoyé", "enviado", "fecha", "verzonden"}
)
_SUBJECT_WORDS = frozenset(
    {"subject", "betreff", "objet", "asunto", "onderwerp", "oggetto"}
)

# "On <date>, <name> wrote:" and its German, French and Spanish forms.
_ATTRIBUTION_RES = (
    re.compile(r"^On\b.+\bwrote\s*:$", re.I),
    re.compile(r"^Am\b.+\bschrieb\b.*:$", re.I),
    re.compile(r"^Le\b.+\ba écrit\s*:$", re.I),
    re.compile(r"^El\b.+\bescribió\s*:$", re.I),
)
_ATTRIBUTION_START_RE = re.compile(r"^(?:On|Am|Le|El)\b", re.I)
_MAX_ATTRIBUTION = 300  # characters; a longer line is prose, not an attribution


def _is_attribution(text: str) -> bool:
    return len(text) <= _MAX_ATTRIBUTION and any(
        rx.match(text) for rx in _ATTRIBUTION_RES
    )


def _attribution_span(lines: list[str], i: int) -> int:
    """How many lines (0, 1 or 2) starting at ``i`` form an attribution line.

    Gmail wraps a long attribution, so ``On Mon, ... Support <\\nsupport@...>
    wrote:`` arrives as two lines.
    """
    first = lines[i].strip()
    if not first or _QUOTE_RE.match(lines[i]):
        return 0
    if _is_attribution(first):
        return 1
    if i + 1 < len(lines) and _ATTRIBUTION_START_RE.match(first):
        second = lines[i + 1].strip()
        if second and not _QUOTE_RE.match(lines[i + 1]):
            if _is_attribution(f"{first} {second}"):
                return 2
    return 0


def _is_from_line(line: str) -> bool:
    m = _HEADER_RE.match(line.strip())
    return m is not None and m.group(1).casefold() in _FROM_WORDS


def _is_header_block(lines: list[str], i: int) -> bool:
    """An Outlook-style ``From: / Sent: / To: / Subject:`` block starts at ``i``."""
    if not _is_from_line(lines[i]):
        return False
    names: set[str] = set()
    seen = 0
    for line in lines[i + 1 : i + 16]:
        stripped = line.strip()
        if not stripped:
            continue
        seen += 1
        if seen > 7:
            break
        m = _HEADER_RE.match(stripped)
        if m:
            names.add(m.group(1).casefold())
    return bool(names & _SENT_WORDS) and bool(names & _SUBJECT_WORDS)


def _is_history_start(lines: list[str], i: int) -> bool:
    """Line ``i`` opens an Outlook-style reply history (cut it and all below)."""
    stripped = lines[i].strip()
    if _ORIGINAL_RE.match(stripped):
        return True
    if _SEPARATOR_RE.match(stripped):
        j = _next_content(lines, i + 1)
        return j is not None and _is_from_line(lines[j])
    return _is_header_block(lines, i)


def _has_inline_answers(lines: list[str], start: int) -> bool:
    """After an attribution: does unquoted text follow a quoted block?

    That is an inline reply (answers interleaved with the quoted questions), so
    the sender's lines must survive. A top-posted reply has only quotes below.
    """
    seen_quote = False
    for j in range(start, len(lines)):
        if _QUOTE_RE.match(lines[j]):
            seen_quote = True
            continue
        stripped = lines[j].strip()
        if not stripped:
            continue
        if _FORWARD_RE.match(stripped) or _is_history_start(lines, j):
            return False
        if seen_quote:
            return True
    return False


def strip_quoted(text: str) -> str:
    """Drop reply history and keep what the sender wrote in this message.

    Removed: ``On <date>, <name> wrote:`` (also wrapped over two lines, and in
    German, French and Spanish) with everything below it when ``>`` quotes
    follow; ``>``-quoted lines anywhere; Outlook ``-----Original Message-----``,
    ``From:/Sent:/To:/Subject:`` header blocks and ``____`` separators followed
    by ``From:``, with everything below them.

    Kept: forwarded messages (``---------- Forwarded message ---------``,
    ``Begin forwarded message:``) verbatim, and the sender's own lines in an
    inline reply. If stripping would leave nothing, the text is returned whole.
    """
    lines = _lines(text)
    kept: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if _FORWARD_RE.match(stripped):
            kept.extend(lines[i:])
            break
        if _is_history_start(lines, i):
            break
        span = _attribution_span(lines, i)
        if span:
            j = _next_content(lines, i + span)
            if j is not None and _QUOTE_RE.match(lines[j]):
                if not _has_inline_answers(lines, i + span):
                    break  # top-posted reply: the rest is history
                i += span  # inline reply: drop the attribution, keep answers
                continue
        if not _QUOTE_RE.match(line):
            kept.append(line)
        i += 1
    result = _join(kept)
    return result if result.strip() else _join(lines)


# --------------------------------------------------------------------------- #
# Signatures, phone footers, disclaimers
# --------------------------------------------------------------------------- #

_MOBILE_RE = re.compile(
    r"^(?:Sent from my (?:iPhone|iPad|iPod|Android|BlackBerry|mobile(?: device| phone)?"
    r"|phone|smartphone|(?:Samsung|Galaxy|Pixel|Huawei|Xiaomi|OnePlus|Motorola)\b[\w .-]*)"
    r"|Sent from (?:Outlook|Mail|Yahoo Mail|AOL Mail|Gmail|Proton Mail)"
    r"(?: (?:for|on) [\w ]{1,20})?"
    r"|Get Outlook for (?:iOS|Android)"
    r"|Sent with Proton Mail(?: secure email)?"
    r"|Sent via (?:Superhuman|Spark))"
    r"(?:\s*<\S+>)?[.!]?$",
    re.I,
)

_SIGNOFF_RE = re.compile(
    r"^(?:best(?: regards| wishes)?|kind regards|warm(?:est)? regards|regards"
    r"|many thanks|thanks(?: again| so much| a lot| in advance)?"
    r"|thank you(?: so much| again| in advance)?|thx|cheers|sincerely"
    r"|yours(?: truly| sincerely)?|all the best|take care|talk soon"
    r"|mit freundlichen grüßen|viele grüße|cordialement|saludos|un saludo)[,.!]*$",
    re.I,
)

_DISCLAIMER_RE = re.compile(
    r"confidentiality (?:notice|note|statement)"
    r"|^disclaimer\b"
    r"|^(?:this|the information in this|the contents of this)"
    r" (?:e-?mail|message|communication|transmission)\b.{0,80}?"
    r"\b(?:confidential|privileged|intended (?:solely|only))"
    r"|intended (?:solely|only) for the (?:use of the )?"
    r"(?:individual|person|addressee|named recipient|recipient)"
    r"|if you (?:have )?received this (?:e-?mail|message|communication|transmission)"
    r" (?:in error|by mistake)"
    r"|please consider the environment before printing",
    re.I,
)

# Signals that a short line is contact information.
_CONTACT_RE = re.compile(
    r"\+?\d[\d ().-]{6,}\d"  # a phone number
    r"|[\w.+-]+@[\w-]+\.[\w.-]+"  # an email address
    r"|https?://|www\."  # a link
    r"|^(?:t|tel|phone|mobile|mob|cell|m|p|f|fax|e|email|w|web)\s*[:.]\s"  # "T: ..."
    r"|\s[|•·]\s",  # "Office Manager | Northwind Ltd"
    re.I,
)
_WORD_RE = re.compile(r"[^\W\d_][\w'.&-]*")
# Small words that stay lowercase in titles ("Head of Operations").
_TITLE_SMALL_WORDS = frozenset(
    {"of", "and", "the", "for", "at", "in", "on", "to", "de", "von", "van", "du"}
)
_PS_RE = re.compile(r"^p\.?\s?s\b", re.I)
_MAX_SIGNATURE_LINES = 7


def _is_signature_line(line: str) -> bool:
    """A name, a title, a company or a contact detail, not a sentence."""
    if len(line) > 72 or "?" in line or _PS_RE.match(line):
        return False
    if _CONTACT_RE.search(line):
        return True
    words = [
        w for w in _WORD_RE.findall(line) if w.casefold() not in _TITLE_SMALL_WORDS
    ]
    if not words or len(words) > 6:
        return False
    capitalised = sum(1 for w in words if w[0].isupper())
    return capitalised / len(words) >= 0.75


def _looks_like_signature(tail: list[str]) -> bool:
    """Every non-blank line is signature-shaped (a disclaimer ends the check)."""
    count = 0
    for line in tail:
        stripped = line.strip()
        if not stripped or _RULE_RE.match(stripped):
            continue
        if _DISCLAIMER_RE.search(stripped):
            return True
        if not _is_signature_line(stripped):
            return False
        count += 1
        if count > _MAX_SIGNATURE_LINES:
            return False
    return True


def _cut_at_delimiter(lines: list[str]) -> list[str]:
    """RFC 3676: ``-- `` starts the signature.

    The exact ``-- `` (with its trailing space) is trusted. Many editors strip
    that space, so a bare ``--`` only counts when what follows looks like a
    signature; a line such as ``-- the thermostat shows E4`` never matches.
    """
    for i, line in enumerate(lines):
        if line.strip() != "--" or not _has_content(lines[:i]):
            continue
        if line == "-- " or _looks_like_signature(lines[i + 1 :]):
            return lines[:i]
    return lines


def _trim_tail(lines: list[str]) -> list[str]:
    """Drop trailing blank lines and trailing rules (``----``, ``____``)."""
    end = len(lines)
    while end > 0 and (
        not lines[end - 1].strip() or _RULE_RE.match(lines[end - 1].strip())
    ):
        end -= 1
    return lines[:end]


def _cut_disclaimer(lines: list[str]) -> list[str]:
    """Drop a trailing legal disclaimer that starts its own paragraph."""
    first = max(0, len(lines) - 25)
    for k in range(first, len(lines)):
        stripped = lines[k].strip()
        if not stripped or not _DISCLAIMER_RE.search(stripped):
            continue
        prev = lines[k - 1].strip() if k else ""
        if prev and not _RULE_RE.match(prev):
            continue  # mid-paragraph: not a standalone disclaimer
        if not _has_content(lines[:k]) or any("?" in line for line in lines[k:]):
            continue
        return lines[:k]
    return lines


def _cut_signoff(lines: list[str]) -> list[str]:
    """Drop the last sign-off and the signature block after it."""
    content = [i for i, line in enumerate(lines) if line.strip()]
    if len(content) < 2:
        return lines
    for idx in reversed(content[1:][-30:]):
        if _SIGNOFF_RE.match(lines[idx].strip()) and _looks_like_signature(
            lines[idx + 1 :]
        ):
            return lines[:idx]
    return lines


def strip_signature(text: str) -> str:
    """Drop the sender's signature, phone footer and legal disclaimer.

    Handles an RFC 3676 ``-- `` delimiter, "Sent from my iPhone"-style footers,
    trailing disclaimers ("This email and any attachments are confidential..."),
    and a sign-off followed by a name / title / contact block, which is dropped
    *with* the sign-off (see the module docstring). A rule only cuts when there
    is text above the cut point, so the request itself is never removed.
    """
    lines = _cut_at_delimiter(_lines(text))
    lines = [line for line in lines if not _MOBILE_RE.match(line.strip())]
    while True:
        before = len(lines)
        lines = _trim_tail(_cut_signoff(_cut_disclaimer(_trim_tail(lines))))
        if len(lines) == before:
            break
    return _join(lines)


# --------------------------------------------------------------------------- #
# HTML to text
# --------------------------------------------------------------------------- #

_SKIP_TAGS = frozenset({"script", "style", "head", "title", "noscript", "template"})
_PARAGRAPH_TAGS = frozenset(
    {"p", "h1", "h2", "h3", "h4", "h5", "h6", "ul", "ol", "dl", "table", "pre"}
)
_BLOCK_TAGS = frozenset(
    {
        "address",
        "article",
        "aside",
        "caption",
        "center",
        "dd",
        "div",
        "dt",
        "fieldset",
        "figcaption",
        "figure",
        "footer",
        "form",
        "header",
        "li",
        "main",
        "nav",
        "section",
        "tr",
    }
)
_VOID_TAGS = frozenset(
    {"area", "base", "br", "col", "hr", "img", "input", "link", "meta", "source", "wbr"}
)
_SPACE_RE = re.compile(r"\s+")


class _TextExtractor(HTMLParser):
    """Collects (blockquote depth, text) lines from an HTML document."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.lines: list[tuple[int, str]] = []
        self._buf: list[str] = []
        self._quote = 0
        self._skip = 0
        self._pre = 0

    # -- line assembly ---------------------------------------------------- #

    def _flush(self, *, force: bool = False) -> None:
        raw = "".join(self._buf)
        self._buf = []
        line = raw.rstrip() if self._pre else _SPACE_RE.sub(" ", raw).strip()
        if line or force:
            self.lines.append((self._quote, line))

    def _blank(self) -> None:
        if self.lines and self.lines[-1][1]:
            self.lines.append((self._quote, ""))

    def _paragraph(self) -> None:
        self._flush()
        self._blank()

    # -- parser callbacks ------------------------------------------------- #

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in _SKIP_TAGS:
            self._skip += 1
        elif self._skip:
            return
        elif tag == "br":
            self._flush(force=True)
        elif tag == "hr":
            self._flush()
            self.lines.append((self._quote, "_" * 32))
        elif tag == "blockquote":
            self._paragraph()
            self._quote += 1
        elif tag in _PARAGRAPH_TAGS:
            self._paragraph()
            self._pre += tag == "pre"
        elif tag in _BLOCK_TAGS:
            self._flush()
            if tag == "li":
                self._buf.append("- ")
        elif tag in ("td", "th"):
            self._buf.append(" ")

    def handle_endtag(self, tag: str) -> None:
        if tag in _SKIP_TAGS:
            self._skip = max(0, self._skip - 1)
        elif self._skip:
            return
        elif tag == "blockquote":
            self._flush()
            self._quote = max(0, self._quote - 1)
            self._blank()
        elif tag in _PARAGRAPH_TAGS:
            self._paragraph()
            if tag == "pre":
                self._pre = max(0, self._pre - 1)
        elif tag in _BLOCK_TAGS:
            self._flush()

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        # <br/> and <hr/> must not break twice; <div/> opens and closes.
        self.handle_starttag(tag, attrs)
        if tag not in _VOID_TAGS:
            self.handle_endtag(tag)

    def handle_data(self, data: str) -> None:
        if self._skip:
            return
        if not self._pre:
            self._buf.append(data)
            return
        for k, part in enumerate(data.split("\n")):
            if k:
                self._flush(force=True)
            self._buf.append(part)

    def text(self) -> str:
        self._flush()
        out: list[str] = []
        for depth, line in self.lines:
            rendered = (
                (">" * depth + " " + line if depth else line) if line else ">" * depth
            )
            if not rendered.strip(">") and out and out[-1] == rendered:
                continue  # one blank line at most
            out.append(rendered)
        return _join(out)


def html_to_text(html: str) -> str:
    """Render an HTML email body as plain text with the standard library only.

    Keeps paragraph and line breaks, drops ``<script>``, ``<style>`` and the
    ``<head>``, unescapes entities, renders list items as ``- item`` and
    ``<hr>`` as an Outlook-style ``____`` rule. ``<blockquote>`` content is
    prefixed with ``>`` (``>>`` when nested), so :func:`strip_quoted` treats a
    quoted HTML reply exactly like a quoted plain-text one.
    """
    parser = _TextExtractor()
    parser.feed(html)
    parser.close()
    return parser.text()


# --------------------------------------------------------------------------- #
# The whole pipeline
# --------------------------------------------------------------------------- #

_BLANK_RUN_RE = re.compile(r"\n{3,}")


def _normalize_whitespace(text: str) -> str:
    text = text.replace("\xa0", " ").replace(" ", " ").replace("​", "")
    text = "\n".join(line.rstrip() for line in _lines(text))
    return _BLANK_RUN_RE.sub("\n\n", text).strip()


def clean_body(text: str) -> str:
    """The latest message only: quotes, then the signature, stripped.

    Whitespace is normalised: trailing spaces removed, non-breaking spaces made
    plain, and runs of blank lines collapsed to one.
    """
    return _normalize_whitespace(strip_signature(strip_quoted(text)))
