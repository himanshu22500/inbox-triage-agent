"""Thread reconstruction (synthetic messages on example domains only)."""

from __future__ import annotations

import hashlib
import itertools
from datetime import UTC, datetime, timedelta

import pytest

from inbox_triage.ingest import build_threads, normalize_subject
from inbox_triage.models import EmailMessage

T0 = datetime(2026, 1, 5, 9, 0, tzinfo=UTC)
SUPPORT = "Hearthly Support <support@hearthly.example>"
ANN = "Ann Example <ann@example.com>"
BOB = "Bob Example <bob@example.org>"


def msg(
    key: str,
    *,
    day: float = 0,
    subject: str = "Thermostat shows E4",
    sender: str = ANN,
    to: str = SUPPORT,
    reply_to: str = "",
    refs: tuple[str, ...] = (),
    with_id: bool = True,
) -> EmailMessage:
    return EmailMessage(
        id=f"e-{key}",
        message_id=f"<{key}@example.com>" if with_id else "",
        in_reply_to=f"<{reply_to}@example.com>" if reply_to else "",
        references=[f"<{r}@example.com>" for r in refs],
        sender=sender,
        to=to,
        subject=subject,
        date=T0 + timedelta(days=day),
        body=f"body {key}",
        clean_body=f"body {key}",
    )


def tid(root_key: str) -> str:
    return "t-" + hashlib.sha1(f"<{root_key}@example.com>".encode()).hexdigest()[:10]


def shape(threads) -> list[list[str]]:
    return [[m.id for m in t.messages] for t in threads]


# --------------------------------------------------------------------------- #
# normalize_subject
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("subject", "expected"),
    [
        ("Thermostat shows E4", "thermostat shows e4"),
        ("Re: Thermostat shows E4", "thermostat shows e4"),
        ("RE: re: Fwd: FW: Thermostat shows E4", "thermostat shows e4"),
        ("AW: SV: WG: Thermostat  shows\tE4 ", "thermostat shows e4"),
        ("Re[2]: Re(3): Thermostat shows E4", "thermostat shows e4"),
        ("[Support] Re: [Ticket #12] Thermostat shows E4", "thermostat shows e4"),
        ("Re : Thermostat shows E4", "thermostat shows e4"),
        ("Regarding the thermostat", "regarding the thermostat"),
        ("Fwdx: something", "fwdx: something"),
        ("", ""),
        (None, ""),
    ],
)
def test_normalize_subject(subject, expected):
    assert normalize_subject(subject) == expected


# --------------------------------------------------------------------------- #
# Linking by headers
# --------------------------------------------------------------------------- #


def test_reply_chain_by_in_reply_to_and_references():
    a = msg("a", day=0)
    b = msg(
        "b",
        day=1,
        sender=SUPPORT,
        to=ANN,
        subject="Re: Thermostat shows E4",
        reply_to="a",
        refs=("a",),
    )
    c = msg(
        "c", day=2, subject="Re: Thermostat shows E4", reply_to="b"
    )  # In-Reply-To only
    other = msg("x", day=3, subject="Invoice question", sender=BOB)
    threads = build_threads([c, other, a, b])
    assert shape(threads) == [["e-x"], ["e-a", "e-b", "e-c"]]
    thread = threads[1]
    assert thread.thread_id == tid("a")
    assert thread.subject == "Thermostat shows E4"
    assert {m.thread_id for m in thread.messages} == {tid("a")}
    assert thread.latest.id == "e-c"


def test_missing_parent_still_joins_siblings():
    # Both replies reference root "r", which was never loaded.
    b = msg("b", day=1, subject="Re: Thermostat shows E4", reply_to="r", refs=("r",))
    c = msg(
        "c",
        day=2,
        sender=SUPPORT,
        to=ANN,
        subject="RE: Thermostat shows E4",
        reply_to="r",
        refs=("r",),
    )
    (thread,) = build_threads([b, c])
    assert shape([thread]) == [["e-b", "e-c"]]
    assert thread.thread_id == tid("r")  # named after the missing root
    assert thread.subject == "Thermostat shows E4"  # reply prefix stripped


def test_missing_middle_message_links_through_references():
    a = msg("a", day=0)
    # "b" is missing; "c" references the whole chain a -> b.
    c = msg(
        "c", day=2, subject="Re: Thermostat shows E4", reply_to="b", refs=("a", "b")
    )
    (thread,) = build_threads([a, c])
    assert shape([thread]) == [["e-a", "e-c"]]


def test_thread_id_unchanged_when_root_arrives_later():
    b = msg("b", day=1, subject="Re: Thermostat shows E4", reply_to="a", refs=("a",))
    before = build_threads([b])[0].thread_id
    after = build_threads([b, msg("a", day=0)])[0].thread_id
    assert before == after == tid("a")


def test_thread_ids_stable_regardless_of_input_order():
    messages = [
        msg("a", day=0),
        msg("b", day=1, sender=SUPPORT, to=ANN, reply_to="a", refs=("a",)),
        msg("c", day=2, reply_to="b", refs=("a", "b")),
        msg("x", day=1.5, subject="Invoice", sender=BOB),
        msg("y", day=4, subject="Invoice", sender=BOB, reply_to="x", refs=("x",)),
        msg("z", day=3, subject="Different", with_id=False),
    ]
    expected = build_threads(messages)
    for perm in itertools.permutations(messages):
        assert build_threads(list(perm)) == expected


def test_messages_without_message_id_stay_separate():
    one = msg("n1", subject="Hello", with_id=False)
    two = msg("n2", subject="Other", day=1, with_id=False)
    threads = build_threads([one, two])
    assert len(threads) == 2
    assert all(t.thread_id.startswith("t-") and len(t.thread_id) == 12 for t in threads)


# --------------------------------------------------------------------------- #
# Subject fallback
# --------------------------------------------------------------------------- #


def test_subject_fallback_joins_same_participant_within_window():
    a = msg("a", day=0)
    b = msg("b", day=1, sender=SUPPORT, to=ANN, reply_to="a", refs=("a",))
    # A web form / broken client: no reference headers at all.
    c = msg("c", day=5, subject="RE: thermostat shows e4")
    (thread,) = build_threads([a, b, c])
    assert shape([thread]) == [["e-a", "e-b", "e-c"]]
    assert thread.thread_id == tid("a")


def test_subject_fallback_needs_the_sender_to_be_a_participant():
    ann = msg("a", day=0)
    bob = msg("b", day=1, sender=BOB)  # same subject, same support inbox
    assert shape(build_threads([ann, bob])) == [["e-b"], ["e-a"]]


def test_subject_fallback_support_follow_up_goes_to_the_right_customer():
    ann = msg("a", day=0)
    bob = msg("b", day=1, sender=BOB)
    follow_up = msg("f", day=2, sender=SUPPORT, to=ANN)  # support writes to Ann again
    threads = build_threads([ann, bob, follow_up])
    assert shape(threads) == [["e-a", "e-f"], ["e-b"]]


def test_subject_fallback_respects_the_14_day_window():
    a = msg("a", day=0)
    inside = msg("b", day=14)
    late = msg("c", day=30)
    assert shape(build_threads([a, inside, late])) == [["e-c"], ["e-a", "e-b"]]


def test_subject_fallback_ignores_empty_subjects_and_replies():
    a = msg("a", subject="")
    b = msg("b", subject="", day=1)
    assert len(build_threads([a, b])) == 2
    # A message *with* reference headers is never re-linked by subject.
    c = msg("c", day=0)
    d = msg("d", day=1, reply_to="elsewhere")
    assert len(build_threads([c, d])) == 2


# --------------------------------------------------------------------------- #
# Ordering, purity, edge cases
# --------------------------------------------------------------------------- #


def test_threads_sorted_by_newest_activity():
    old = msg("old", day=0, subject="Old thread")
    new = msg("new", day=2, subject="New thread")
    revived = msg("rev", day=5, subject="Re: Old thread", reply_to="old", refs=("old",))
    assert shape(build_threads([old, new])) == [["e-new"], ["e-old"]]
    assert shape(build_threads([old, new, revived])) == [["e-old", "e-rev"], ["e-new"]]


def test_messages_sorted_by_date_even_with_clock_skew():
    # The reply's clock runs early: it sorts first, the root still names the thread.
    a = msg("a", day=1)
    b = msg("b", day=0.5, reply_to="a", refs=("a",))
    (thread,) = build_threads([a, b])
    assert shape([thread]) == [["e-b", "e-a"]]
    assert thread.thread_id == tid("a")
    assert thread.subject == "Thermostat shows E4"


def test_build_threads_is_pure():
    a = msg("a")
    b = msg("b", day=1, reply_to="a", refs=("a",))
    snapshot = [a.model_dump(), b.model_dump()]
    (thread,) = build_threads([a, b])
    assert [a.model_dump(), b.model_dump()] == snapshot
    assert a.thread_id == "" and thread.messages[0] is not a
    thread.messages[1].references.append("<mutated@example.com>")
    assert b.references == ["<a@example.com>"]


def test_duplicates_and_undated_messages():
    a = msg("a")
    undated = msg("u", subject="No date").model_copy(update={"date": None})
    naive = msg("n", day=1, subject="Naive date").model_copy(
        update={"date": datetime(2026, 1, 6, 9, 0)}
    )
    threads = build_threads([a, a, undated, naive])
    assert shape(threads) == [["e-n"], ["e-a"], ["e-u"]]


def test_empty_input():
    assert build_threads([]) == []
