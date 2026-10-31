"""Load the knowledge base into citable chunks.

Layout of a knowledge-base directory::

    <kb_dir>/policies/<doc-id>.md     # "# Title", intro, then "## Section" blocks
    <kb_dir>/resolved_threads.jsonl   # optional: past tickets, one JSON per line

Anything else in the directory (for example ``kb.json``, the organisation
profile) is not knowledge and is not indexed.

Chunk ids are stable citation ids: ``<doc-id>#<n>``, numbered from 0 in document
order, so a cited id keeps pointing at the same passage until the document
itself is edited.

- A policy yields one chunk per ``## `` section. The intro paragraph(s) before
  the first section are merged into that section. ``title`` is
  ``"<Doc title> › <Section>"``, and ``text`` starts with the ``## Section``
  heading. A section longer than ``max_chars`` is split on paragraph
  boundaries (then lines, then sentences), and every part repeats the heading.
- A resolved thread yields a single chunk ``<id>#0`` whose text is
  ``"Customer: ...\\n\\nAgent reply: ...\\n\\nResolution: ..."``.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from inbox_triage.models import KBChunk

TITLE_SEP = " › "
DEFAULT_MAX_CHARS = 1200

# Coarse to fine: paragraphs, lines (bullet lists), sentences, words.
_SPLITTERS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\n[ \t]*\n"), "\n\n"),
    (re.compile(r"\n"), "\n"),
    (re.compile(r"(?<=[.!?])\s+"), " "),
    (re.compile(r"\s+"), " "),
)


def split_text(text: str, max_chars: int = DEFAULT_MAX_CHARS) -> list[str]:
    """Split ``text`` into pieces of at most ``max_chars``, cutting at the
    coarsest boundary that works and packing neighbours greedily."""
    return _split(text.strip(), max_chars, 0)


def _split(text: str, max_chars: int, level: int) -> list[str]:
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]
    if level == len(_SPLITTERS):  # one enormous word: hard cut
        return [text[i : i + max_chars] for i in range(0, len(text), max_chars)]
    pattern, joiner = _SPLITTERS[level]
    units: list[str] = []
    for part in pattern.split(text):
        units.extend(_split(part.strip(), max_chars, level + 1))
    out: list[str] = []
    current = ""
    for unit in units:
        candidate = f"{current}{joiner}{unit}" if current else unit
        if len(candidate) <= max_chars:
            current = candidate
        else:
            out.append(current)
            current = unit
    if current:
        out.append(current)
    return out


def _parse_markdown(
    text: str, fallback_title: str
) -> tuple[str, str, list[tuple[str, str]]]:
    """(title, intro, [(heading, body)...]) of a policy document."""
    lines = text.splitlines()
    start = 0
    while start < len(lines) and not lines[start].strip():
        start += 1
    title = fallback_title
    if start < len(lines) and lines[start].startswith("# "):
        title = lines[start][2:].strip() or fallback_title
        start += 1
    intro: list[str] = []
    sections: list[tuple[str, list[str]]] = []
    in_fence = False
    for line in lines[start:]:
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
        if not in_fence and line.startswith("## "):
            sections.append((line[3:].strip(), []))
            continue
        (sections[-1][1] if sections else intro).append(line)
    return (
        title,
        "\n".join(intro).strip(),
        [(h, "\n".join(body).strip()) for h, body in sections],
    )


def _policy_chunks(path: Path, max_chars: int) -> list[KBChunk]:
    doc_id = path.stem
    fallback = doc_id.replace("-", " ").replace("_", " ").capitalize()
    title, intro, sections = _parse_markdown(path.read_text(encoding="utf-8"), fallback)
    blocks: list[tuple[str | None, str]]
    if not sections:  # a document without sections is one passage
        blocks = [(None, intro)]
    else:
        blocks = [(h, body) for h, body in sections]
        if intro:
            h0, body0 = blocks[0]
            blocks[0] = (h0, f"{intro}\n\n{body0}".strip())
    chunks: list[KBChunk] = []
    for heading, content in blocks:
        for part in split_text(content, max_chars):
            chunks.append(
                KBChunk(
                    chunk_id=f"{doc_id}#{len(chunks)}",
                    doc_id=doc_id,
                    title=f"{title}{TITLE_SEP}{heading}" if heading else title,
                    source="policy",
                    text=f"## {heading}\n\n{part}" if heading else part,
                )
            )
    return chunks


def load_policy_docs(
    policies_dir: str | Path, *, max_chars: int = DEFAULT_MAX_CHARS
) -> list[KBChunk]:
    """Chunks of every ``*.md`` policy in ``policies_dir``, ordered by doc id."""
    root = Path(policies_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"policies directory not found: {root}")
    chunks: list[KBChunk] = []
    for path in sorted(root.glob("*.md")):
        if path.name.lower() == "readme.md" or path.name.startswith((".", "_")):
            continue
        chunks.extend(_policy_chunks(path, max_chars))
    return chunks


def resolved_thread_text(record: dict) -> str:
    parts = [
        ("Customer", record.get("customer_message", "")),
        ("Agent reply", record.get("agent_reply", "")),
        ("Resolution", record.get("resolution", "")),
    ]
    return "\n\n".join(
        f"{label}: {str(value).strip()}" for label, value in parts if value
    )


def load_resolved_threads(path: str | Path) -> list[KBChunk]:
    """One chunk per resolved ticket in a JSONL file (blank lines skipped)."""
    path = Path(path)
    chunks: list[KBChunk] = []
    with path.open(encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                thread_id = str(record["id"]).strip()
                if not thread_id:
                    raise ValueError("empty id")
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"{path}:{n}: bad resolved thread: {exc}") from exc
            chunks.append(
                KBChunk(
                    chunk_id=f"{thread_id}#0",
                    doc_id=thread_id,
                    title=str(record.get("subject") or thread_id).strip(),
                    source="resolved_thread",
                    text=resolved_thread_text(record),
                )
            )
    return chunks


def load_knowledge_base(
    kb_dir: str | Path, *, max_chars: int = DEFAULT_MAX_CHARS
) -> list[KBChunk]:
    """Policies, then resolved threads. A missing resolved-threads file is fine."""
    root = Path(kb_dir)
    policies = root / "policies"
    resolved = root / "resolved_threads.jsonl"
    if not policies.is_dir() and not resolved.is_file():
        raise FileNotFoundError(
            f"no knowledge base at {root}: expected {policies}/ or {resolved}"
        )
    chunks = (
        load_policy_docs(policies, max_chars=max_chars) if policies.is_dir() else []
    )
    if resolved.is_file():
        chunks.extend(load_resolved_threads(resolved))
    seen: set[str] = set()
    for chunk in chunks:
        if chunk.chunk_id in seen:
            raise ValueError(f"duplicate chunk id {chunk.chunk_id!r} in {root}")
        seen.add(chunk.chunk_id)
    return chunks
