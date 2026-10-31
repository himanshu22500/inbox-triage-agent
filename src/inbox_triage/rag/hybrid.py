"""Hybrid retrieval: BM25 and a dense encoder, fused with reciprocal rank fusion.

For a query, each side ranks the chunks it considers relevant (BM25: score > 0,
i.e. at least one shared term; dense: cosine > 0) and keeps its top
``candidates``. Reciprocal rank fusion (Cormack et al., 2009) then scores each
chunk by

    fused(c) = sum over lists L containing c of 1 / (rrf_k + rank_L(c))

with 1-based ranks. RRF needs no score calibration between BM25 and cosine, and
a chunk that both sides like beats one that only a single side ranks first.
``mode="bm25"`` / ``"dense"`` fuse a single list, so ``score`` has the same
meaning (and scale) in every mode.

Ties: within each list, chunks with equal scores share a rank (competition
ranking, 1-2-2-4), so the fused score depends only on the scores, never on chunk
names. Per-list scores are rounded to 9 decimals first, so BLAS noise cannot
split near-equal chunks differently across machines. The final order breaks any
remaining tie by ``chunk_id`` (as does the ``candidates`` cut-off), so results
are fully deterministic.

Diversity: with ``max_per_doc`` set, at most that many chunks per ``doc_id``
enter the results while other documents still have candidates; if the cap
leaves fewer than ``k`` results, the best capped chunks fill the remaining
slots (at the end). Results for ``k`` are therefore a prefix of the results for
any larger ``k`` up to ``candidates``.
"""

from __future__ import annotations

import copy
import threading
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from inbox_triage.models import KBChunk, RetrievedChunk
from inbox_triage.rag.bm25 import BM25Index
from inbox_triage.rag.embeddings import Embedder, LSAEmbedder, embed_queries

MODES = ("hybrid", "bm25", "dense")


def index_text(chunk: KBChunk) -> str:
    """What gets indexed: the title (doc › section) gives every chunk its context."""
    return f"{chunk.title}\n\n{chunk.text}"


def reciprocal_rank_fusion(
    rankings: Iterable[Sequence[str] | Mapping[str, int]], k: float = 60
) -> dict[str, float]:
    """``{id: sum of 1 / (k + rank)}`` over several rankings.

    A ranking is either a list of ids, best first (rank = 1-based position; an
    id repeated within one list counts once, at its best rank), or a mapping
    ``{id: rank}`` with explicit 1-based ranks, which may tie.
    """
    fused: dict[str, float] = {}
    for ranking in rankings:
        if isinstance(ranking, Mapping):
            ranked = ranking.items()
        else:
            first: dict[str, int] = {}
            for pos, item in enumerate(ranking, 1):
                first.setdefault(item, pos)
            ranked = first.items()
        for item, rank in ranked:
            fused[item] = fused.get(item, 0.0) + 1.0 / (k + rank)
    return fused


@dataclass(frozen=True)
class _Index:
    """An immutable snapshot; ``add_chunks`` swaps in a new one atomically."""

    chunks: tuple[KBChunk, ...]
    positions: dict[str, int]
    id_order: np.ndarray  # rank of each chunk_id in sorted order (tie-break key)
    bm25: BM25Index
    embedder: Embedder | None
    embeddings: np.ndarray | None  # (n, d), unit rows


def _check_unique(chunks: Sequence[KBChunk]) -> None:
    counts = Counter(c.chunk_id for c in chunks)
    dupes = sorted(cid for cid, n in counts.items() if n > 1)
    if dupes:
        raise ValueError(f"duplicate chunk ids: {dupes[:5]}")


class HybridRetriever:
    """BM25 + dense retrieval over ``KBChunk``s (implements ``Retriever``)."""

    def __init__(
        self,
        chunks: Iterable[KBChunk],
        embedder: Embedder | None = None,
        *,
        mode: str = "hybrid",
        rrf_k: float = 60,
        candidates: int = 20,
        max_per_doc: int | None = 2,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.mode = self._check_mode(mode)
        if rrf_k < 0 or candidates < 1 or (max_per_doc is not None and max_per_doc < 1):
            raise ValueError(
                "need rrf_k >= 0, candidates >= 1, max_per_doc >= 1 or None"
            )
        self.rrf_k = rrf_k
        self.candidates = candidates
        self.max_per_doc = max_per_doc
        self.k1 = k1
        self.b = b
        if self.mode != "bm25" and embedder is None:
            embedder = LSAEmbedder()
        chunks = list(chunks)
        _check_unique(chunks)
        self._lock = threading.Lock()
        self._state = self._build(chunks, embedder if self.mode != "bm25" else None)

    # ------------------------------------------------------------------ build
    @staticmethod
    def _check_mode(mode: str) -> str:
        if mode not in MODES:
            raise ValueError(f"unknown retrieval mode {mode!r}; choose one of {MODES}")
        return mode

    def _build(
        self,
        chunks: list[KBChunk],
        embedder: Embedder | None,
        previous: _Index | None = None,
    ) -> _Index:
        texts = [index_text(c) for c in chunks]
        ids = [c.chunk_id for c in chunks]
        id_order = np.empty(len(ids), dtype=np.intp)
        id_order[np.argsort(np.array(ids, dtype=object), kind="stable")] = np.arange(
            len(ids)
        )
        embeddings = None
        if embedder is not None:
            embedder, embeddings = self._embed_corpus(chunks, texts, embedder, previous)
        return _Index(
            chunks=tuple(chunks),
            positions={cid: i for i, cid in enumerate(ids)},
            id_order=id_order,
            bm25=BM25Index(self.k1, self.b).fit(texts),
            embedder=embedder,
            embeddings=embeddings,
        )

    @staticmethod
    def _embed_corpus(
        chunks: list[KBChunk],
        texts: list[str],
        embedder: Embedder,
        previous: _Index | None,
    ) -> tuple[Embedder, np.ndarray]:
        if not chunks:
            embedder.fit([])
            return embedder, np.zeros((0, 0))
        if (
            getattr(embedder, "needs_fit", True)
            or previous is None
            or previous.embeddings is None
        ):
            if previous is not None:
                # Refit a copy: searches still running on the old snapshot keep
                # their own fitted encoder.
                embedder = copy.deepcopy(embedder)
            embedder.fit(texts)
            return embedder, np.asarray(embedder.embed(texts), dtype=np.float64)
        # A pretrained encoder: only embed new or changed chunks.
        rows: dict[int, np.ndarray] = {}
        todo: list[int] = []
        for i, chunk in enumerate(chunks):
            pos = previous.positions.get(chunk.chunk_id)
            if pos is not None and previous.chunks[pos] == chunk:
                rows[i] = previous.embeddings[pos]
            else:
                todo.append(i)
        if todo:
            fresh = np.asarray(
                embedder.embed([texts[i] for i in todo]), dtype=np.float64
            )
            rows.update(zip(todo, fresh, strict=True))
        return embedder, np.vstack([rows[i] for i in range(len(chunks))])

    def add_chunks(self, chunks: list[KBChunk]) -> None:
        """Index more chunks. A chunk whose id is already indexed replaces it.

        The corpus is small, so BM25 (and a corpus-fitted encoder such as LSA)
        is rebuilt; a pretrained encoder only embeds the new chunks.
        """
        new = list(chunks)
        if not new:
            return
        _check_unique(new)
        with self._lock:
            state = self._state
            merged = list(state.chunks)
            positions = dict(state.positions)
            for chunk in new:
                if chunk.chunk_id in positions:
                    merged[positions[chunk.chunk_id]] = chunk
                else:
                    positions[chunk.chunk_id] = len(merged)
                    merged.append(chunk)
            self._state = self._build(merged, state.embedder, previous=state)

    def with_mode(self, mode: str) -> HybridRetriever:
        """The same index searched in another mode (for ablations; no re-embedding).

        The two objects share the current snapshot; later ``add_chunks`` calls
        on one do not affect the other.
        """
        mode = self._check_mode(mode)
        if mode != "bm25" and self._state.embeddings is None:
            raise ValueError(
                "this retriever has no dense index (it was built in 'bm25' mode)"
            )
        other = copy.copy(self)
        other.mode = mode
        other._lock = threading.Lock()
        return other

    # ------------------------------------------------------------------ query
    @property
    def chunks(self) -> list[KBChunk]:
        return list(self._state.chunks)

    @property
    def embedder(self) -> Embedder | None:
        return self._state.embedder

    @property
    def name(self) -> str:
        emb = self._state.embedder
        return (
            self.mode
            if self.mode == "bm25" or emb is None
            else f"{self.mode}-{emb.name}"
        )

    def params(self) -> dict:
        emb = self._state.embedder
        return {
            "mode": self.mode,
            "embedder": emb.name if emb is not None and self.mode != "bm25" else None,
            "rrf_k": self.rrf_k,
            "candidates": self.candidates,
            "max_per_doc": self.max_per_doc,
            "bm25_k1": self.k1,
            "bm25_b": self.b,
        }

    def __len__(self) -> int:
        return len(self._state.chunks)

    def get(self, chunk_id: str) -> KBChunk | None:
        state = self._state
        pos = state.positions.get(chunk_id)
        return None if pos is None else state.chunks[pos]

    @staticmethod
    def _ranked(scores: np.ndarray, state: _Index, depth: int) -> dict[str, int]:
        """``{chunk_id: rank}`` for the top ``depth`` positive scores, best first.

        Equal (rounded) scores share the best rank of their group; order within
        a group, and the cut-off at ``depth``, go by chunk_id.
        """
        keys = np.round(scores, 9)
        order = np.lexsort((state.id_order, -keys))
        order = order[keys[order] > 0][:depth]
        desc = -keys[order]  # ascending
        ranks = np.searchsorted(desc, desc, side="left") + 1
        return {
            state.chunks[i].chunk_id: int(r) for i, r in zip(order, ranks, strict=True)
        }

    def search(self, query: str, k: int = 5) -> list[RetrievedChunk]:
        state = self._state
        if k <= 0 or not state.chunks or not query.strip():
            return []
        depth = max(self.candidates, k)
        lists: dict[str, dict[str, int]] = {}
        if self.mode != "dense":
            lists["bm25"] = self._ranked(state.bm25.scores(query), state, depth)
        if self.mode != "bm25":
            if state.embedder is None or state.embeddings is None:  # see with_mode
                raise RuntimeError("this retriever has no dense index")
            q = embed_queries(state.embedder, [query])[0]
            lists["dense"] = self._ranked(state.embeddings @ q, state, depth)
        fused = reciprocal_rank_fusion(lists.values(), k=self.rrf_k)
        order = sorted(fused, key=lambda cid: (-fused[cid], cid))
        return [
            RetrievedChunk(
                chunk=state.chunks[state.positions[cid]],
                score=fused[cid],
                bm25_rank=lists.get("bm25", {}).get(cid),
                dense_rank=lists.get("dense", {}).get(cid),
            )
            for cid in self._diversify(order, state, k)
        ]

    def _diversify(self, order: list[str], state: _Index, k: int) -> list[str]:
        if self.max_per_doc is None:
            return order[:k]
        picked: list[str] = []
        spill: list[str] = []
        per_doc: Counter[str] = Counter()
        for cid in order:
            doc = state.chunks[state.positions[cid]].doc_id
            if per_doc[doc] < self.max_per_doc:
                per_doc[doc] += 1
                picked.append(cid)
                if len(picked) == k:
                    return picked
            else:
                spill.append(cid)
        return picked + spill[: k - len(picked)]
