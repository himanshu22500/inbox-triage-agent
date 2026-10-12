"""The retrieval contract the agents depend on."""

from __future__ import annotations

from typing import Protocol

from inbox_triage.models import KBChunk, RetrievedChunk


class Retriever(Protocol):
    def search(self, query: str, k: int = 5) -> list[RetrievedChunk]:
        """Top ``k`` chunks for ``query``, best first."""
        ...

    def add_chunks(self, chunks: list[KBChunk]) -> None:
        """Index more chunks (e.g. newly resolved threads, reviewer feedback)."""
        ...
