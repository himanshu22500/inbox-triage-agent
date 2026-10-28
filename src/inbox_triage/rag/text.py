"""The tokenizer shared by BM25 and the LSA encoder.

Rules (deterministic, no external data):

1. Case-fold, drop apostrophes (``don't`` -> ``dont``, ``customer's`` -> ``customers``).
2. Tokens are runs of letters and digits. Two joiners keep codes whole:
   - a dot between digits: ``2.4``, ``5.99``, ``4.2.1`` stay one token;
   - a hyphen: the compound is kept *without* the hyphen, plus each part, so
     ``HL-104233`` -> ``hl104233``, ``hl``, ``104233`` and ``Wi-Fi`` -> ``wifi``,
     ``wi``, ``fi``. A customer who types ``wifi`` or ``104233`` still matches.
   Codes such as ``E4``, ``T2`` or ``24V`` are plain alphanumeric tokens.
3. English stopwords and email boilerplate (``hi``, ``thanks``, ``regards``...)
   are dropped: in a small KB they are rare, so BM25 would give them a high idf.
4. Light suffix stemming of purely alphabetic tokens (see ``stem``). Tokens
   with digits are never stemmed.
"""

from __future__ import annotations

import re

_TOKEN_RE = re.compile(r"[^\W_]+(?:(?:-|(?<=\d)\.(?=\d))[^\W_]+)*")
_APOSTROPHES = re.compile(r"['’‘`]")

STOPWORDS: frozenset[str] = frozenset(
    """
    a about above after again against all also am an and any are as at be because
    been before being below between both but by can could did do does doing down
    during each either else etc ever every few for from further get gets got had
    has have having he her here hers herself him himself his how however i if in
    into is it its itself just let lets may me might more most much must my myself
    no nor not now of off on once one only or other our ours ourselves out over own
    per same shall she should since so some such than that the their theirs them
    themselves then there these they this those though through thus to too under
    until up upon us very via was we were what when where whether which while who
    whom whose why will with within without would yet you your yours yourself
    yourselves
    dont doesnt didnt cant cannot couldnt wont wouldnt shouldnt isnt arent wasnt
    werent hasnt havent hadnt im ive id youre youve youd youll hes shes theyre
    theyve weve were thats theres whats heres
    hi hello hey dear thanks thank regards cheers sincerely please kind best
    """.split()
)


def _undouble(word: str) -> str:
    # "shipp" -> "ship", "sett" -> "set"; keep "ll"/"ss"/"zz" ("bill", "pass").
    if len(word) > 3 and word[-1] == word[-2] and word[-1] not in "aeioulsz":
        return word[:-1]
    return word


def stem(word: str) -> str:
    """A small, deterministic suffix stripper (plural, -ed, -ing, final -e).

    It is not Porter: it only aims to map the forms a support email uses onto
    the forms a policy uses (``refunds``/``refunded``/``refund``,
    ``charge``/``charges``/``charged``/``charging``, ``ships``/``shipped``/
    ``shipping``). Words of three letters or fewer and anything containing a
    digit are returned unchanged.
    """
    if len(word) <= 3 or not word.isalpha():
        return word
    # Plurals.
    if word.endswith("ies") and len(word) > 4:
        word = word[:-3] + "y"  # batteries -> battery
    elif word.endswith("sses"):
        word = word[:-2]  # addresses -> address
    elif word.endswith(("ches", "shes", "xes", "zes")):
        word = word[:-2]  # switches -> switch, boxes -> box
    elif word.endswith("s") and not word.endswith(("ss", "us", "is")):
        word = word[:-1]  # orders -> order (but address, status, analysis)
    # Past tense and gerunds (keep a stem of at least three letters).
    if word.endswith("ied") and len(word) > 4:
        word = word[:-3] + "y"  # applied -> apply
    elif word.endswith("ed") and not word.endswith("eed") and len(word) >= 5:
        word = _undouble(word[:-2])  # shipped -> ship, refunded -> refund
    elif word.endswith("ing") and len(word) >= 6:
        word = _undouble(word[:-3])  # shipping -> ship, billing -> bill
    # Final silent e, so charge/charged/charging meet at "charg".
    if word.endswith("e") and not word.endswith("ee") and len(word) > 3:
        word = word[:-1]
    return word


def _raw_tokens(text: str) -> list[str]:
    text = _APOSTROPHES.sub("", text.casefold())
    out: list[str] = []
    for match in _TOKEN_RE.finditer(text):
        tok = match.group(0)
        if "-" in tok:
            parts = [p for p in tok.split("-") if p]
            out.append("".join(parts))
            out.extend(parts)
        else:
            out.append(tok)
    return out


def tokenize(text: str) -> list[str]:
    """Index/query terms for ``text``, in order (duplicates kept for tf)."""
    return [stem(t) for t in _raw_tokens(text) if t not in STOPWORDS]
