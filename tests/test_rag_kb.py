"""Knowledge-base loading: chunk ids, titles, intro merge, splitting, threads."""

from __future__ import annotations

import json

import pytest

from inbox_triage.rag import (
    load_knowledge_base,
    load_policy_docs,
    load_resolved_threads,
    split_text,
)

REFUND_MD = """# Refund policy

Hearthly refunds devices returned in good order.

## Refund window

Devices get a full refund within 30 days of delivery.

## Hearthly Plus

Monthly plans are not refunded for partial months.

### Annual plans

Annual plans are refunded within 14 days of the charge.
"""

SHIPPING_MD = """# Shipping policy

## Lost packages

No tracking movement for 7 days past the estimate: we open a carrier trace.
"""


def _write_kb(root, *, threads: list[dict] | None = None, extra: dict | None = None):
    policies = root / "policies"
    policies.mkdir(parents=True)
    (policies / "refund-policy.md").write_text(REFUND_MD, encoding="utf-8")
    (policies / "shipping-policy.md").write_text(SHIPPING_MD, encoding="utf-8")
    for name, text in (extra or {}).items():
        (policies / name).write_text(text, encoding="utf-8")
    if threads is not None:
        lines = [json.dumps(t) for t in threads]
        (root / "resolved_threads.jsonl").write_text(
            "\n".join(lines) + "\n\n", encoding="utf-8"
        )
    return root


THREAD = {
    "id": "resolved-001",
    "category": "refund",
    "subject": "Refund for a returned T1",
    "customer_message": "I returned my T1 last week. When do I get my money?",
    "agent_reply": "Your refund was issued today; allow 5-10 business days.",
    "resolution": "Refund issued after the return was scanned.",
    "policy_refs": ["refund-policy"],
}


def test_one_chunk_per_section_with_stable_ids_and_titles(tmp_path):
    chunks = load_policy_docs(_write_kb(tmp_path) / "policies")
    assert [c.chunk_id for c in chunks] == [
        "refund-policy#0",
        "refund-policy#1",
        "shipping-policy#0",
    ]
    assert [c.title for c in chunks] == [
        "Refund policy › Refund window",
        "Refund policy › Hearthly Plus",
        "Shipping policy › Lost packages",
    ]
    assert {c.source for c in chunks} == {"policy"}
    assert [c.doc_id for c in chunks] == [
        "refund-policy",
        "refund-policy",
        "shipping-policy",
    ]


def test_intro_merges_into_first_section_and_text_keeps_heading(tmp_path):
    first, second, _ = load_policy_docs(_write_kb(tmp_path) / "policies")
    assert first.text.startswith("## Refund window\n\n")
    assert "refunds devices returned in good order" in first.text
    assert "30 days of delivery" in first.text
    assert "good order" not in second.text
    # A ### subsection stays inside its ## section.
    assert "### Annual plans" in second.text and "14 days" in second.text


def test_document_without_sections_is_one_chunk(tmp_path):
    kb = _write_kb(
        tmp_path, extra={"about.md": "# About Hearthly\n\nWe make thermostats.\n"}
    )
    chunks = [c for c in load_policy_docs(kb / "policies") if c.doc_id == "about"]
    assert len(chunks) == 1
    assert chunks[0].chunk_id == "about#0"
    assert chunks[0].title == "About Hearthly"
    assert chunks[0].text == "We make thermostats."


def test_long_section_splits_on_paragraphs_and_repeats_heading(tmp_path):
    paragraphs = [f"Paragraph {i}. " + ("word " * 70).strip() for i in range(6)]
    body = "\n\n".join(paragraphs)  # ~6 x 360 chars
    md = (
        f"# Warranty\n\nIntro line.\n\n## Coverage\n\n{body}\n\n## Claims\n\nCall us.\n"
    )
    kb = _write_kb(tmp_path, extra={"warranty-policy.md": md})
    chunks = [
        c for c in load_policy_docs(kb / "policies") if c.doc_id == "warranty-policy"
    ]
    coverage = [c for c in chunks if c.title == "Warranty › Coverage"]
    assert len(coverage) > 1
    assert [c.chunk_id for c in chunks] == [
        f"warranty-policy#{i}" for i in range(len(chunks))
    ]
    assert chunks[-1].title == "Warranty › Claims"
    for chunk in coverage:
        assert chunk.text.startswith("## Coverage\n\n")
        assert len(chunk.text) <= 1200 + len("## Coverage\n\n")
    # Paragraphs are never cut: each appears whole in exactly one chunk.
    for p in paragraphs:
        assert sum(p in c.text for c in coverage) == 1
    assert "Intro line." in coverage[0].text


def test_split_text_falls_back_to_lines_then_sentences():
    bullets = "\n".join(f"- item {i} " + "x" * 50 for i in range(40))  # one block
    parts = split_text(bullets, max_chars=300)
    assert all(len(p) <= 300 for p in parts)
    assert "\n".join(parts) == bullets  # cut only at line ends
    sentences = " ".join(f"Sentence number {i} is here." for i in range(50))
    parts = split_text(sentences, max_chars=200)
    assert all(len(p) <= 200 and p.endswith(".") for p in parts)
    assert split_text("") == []
    assert split_text("a" * 25, max_chars=10) == ["a" * 10, "a" * 10, "a" * 5]


def test_resolved_threads_one_chunk_each(tmp_path):
    other = {**THREAD, "id": "resolved-002", "subject": "Lost parcel"}
    kb = _write_kb(tmp_path, threads=[THREAD, other])
    chunks = load_resolved_threads(kb / "resolved_threads.jsonl")
    assert [c.chunk_id for c in chunks] == ["resolved-001#0", "resolved-002#0"]
    first = chunks[0]
    assert first.doc_id == "resolved-001"
    assert first.source == "resolved_thread"
    assert first.title == "Refund for a returned T1"
    assert first.text == (
        "Customer: I returned my T1 last week. When do I get my money?\n\n"
        "Agent reply: Your refund was issued today; allow 5-10 business days.\n\n"
        "Resolution: Refund issued after the return was scanned."
    )


def test_bad_resolved_thread_line_names_the_line(tmp_path):
    path = tmp_path / "resolved_threads.jsonl"
    path.write_text(json.dumps(THREAD) + "\n{not json\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"resolved_threads.jsonl:2"):
        load_resolved_threads(path)
    path.write_text(json.dumps({"subject": "no id"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r":1"):
        load_resolved_threads(path)


def test_knowledge_base_loads_policies_then_threads_and_ignores_kb_json(tmp_path):
    kb = _write_kb(tmp_path, threads=[THREAD])
    (kb / "kb.json").write_text(
        json.dumps({"company_name": "Hearthly"}), encoding="utf-8"
    )
    (kb / "policies" / "README.md").write_text(
        "# Notes for writers\n", encoding="utf-8"
    )
    chunks = load_knowledge_base(kb)
    assert [c.chunk_id for c in chunks] == [
        "refund-policy#0",
        "refund-policy#1",
        "shipping-policy#0",
        "resolved-001#0",
    ]


def test_missing_resolved_threads_is_fine_but_missing_kb_is_not(tmp_path):
    kb = _write_kb(tmp_path / "kb")
    assert len(load_knowledge_base(kb)) == 3
    with pytest.raises(FileNotFoundError):
        load_knowledge_base(tmp_path / "nowhere")
    with pytest.raises(FileNotFoundError):
        load_policy_docs(tmp_path / "nowhere")


def test_duplicate_ids_across_sources_are_rejected(tmp_path):
    clash = {**THREAD, "id": "refund-policy"}  # "refund-policy#0" twice
    kb = _write_kb(tmp_path, threads=[clash])
    with pytest.raises(ValueError, match="duplicate chunk id"):
        load_knowledge_base(kb)
