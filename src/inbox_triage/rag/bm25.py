"""Okapi BM25 over an in-memory corpus.

For a query ``q`` and document ``d``::

    score(q, d) = sum over query terms t (repeats counted) of
                  idf(t) * tf(t, d) * (k1 + 1)
                  / (tf(t, d) + k1 * (1 - b + b * |d| / avgdl))

    idf(t) = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))

This is the Robertson-Sparck Jones idf with the ``1 +`` inside the log (as in
Lucene), so it is always positive: a term in every document still counts a
little instead of subtracting. ``|d|`` and ``avgdl`` are in tokens after
stopword removal (see ``inbox_triage.rag.text``).
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Iterable

import numpy as np

from inbox_triage.rag.text import tokenize


class BM25Index:
    def __init__(
        self,
        k1: float = 1.5,
        b: float = 0.75,
        *,
        tokenizer: Callable[[str], list[str]] = tokenize,
    ) -> None:
        if k1 < 0 or not 0.0 <= b <= 1.0:
            raise ValueError("BM25 needs k1 >= 0 and 0 <= b <= 1")
        self.k1 = k1
        self.b = b
        self.tokenizer = tokenizer
        self._doc_tfs: list[Counter[str]] = []
        self._doc_len = np.zeros(0, dtype=np.float64)
        self._norm = np.zeros(0, dtype=np.float64)  # k1 * (1 - b + b * |d| / avgdl)
        self._postings: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._idf: dict[str, float] = {}
        self._avgdl = 0.0

    # ------------------------------------------------------------------ build
    def fit(self, texts: Iterable[str]) -> BM25Index:
        """Index ``texts`` from scratch (document ``i`` is ``texts[i]``)."""
        self._doc_tfs = []
        return self.add(texts)

    def add(self, texts: Iterable[str]) -> BM25Index:
        """Append documents; ``df``, ``idf`` and ``avgdl`` are recomputed."""
        new = [Counter(self.tokenizer(t)) for t in texts]
        self._doc_tfs.extend(new)
        self._rebuild()
        return self

    def _rebuild(self) -> None:
        lengths = [sum(tf.values()) for tf in self._doc_tfs]
        self._doc_len = np.asarray(lengths, dtype=np.float64)
        self._avgdl = float(self._doc_len.mean()) if lengths else 0.0
        avgdl = self._avgdl or 1.0
        self._norm = self.k1 * (1.0 - self.b + self.b * self._doc_len / avgdl)
        docs: dict[str, list[int]] = {}
        freqs: dict[str, list[int]] = {}
        for i, tf in enumerate(self._doc_tfs):
            for term, count in tf.items():
                docs.setdefault(term, []).append(i)
                freqs.setdefault(term, []).append(count)
        n = len(self._doc_tfs)
        self._postings = {
            t: (np.asarray(docs[t], dtype=np.intp), np.asarray(freqs[t], dtype=float))
            for t in docs
        }
        self._idf = {t: self._idf_of(len(docs[t]), n) for t in docs}

    @staticmethod
    def _idf_of(df: int, n: int) -> float:
        return math.log(1.0 + (n - df + 0.5) / (df + 0.5))

    # ------------------------------------------------------------------ query
    def __len__(self) -> int:
        return len(self._doc_tfs)

    def idf(self, term: str) -> float:
        """idf of an already-tokenized term (0.0 if it is not in the corpus)."""
        return self._idf.get(term, 0.0)

    def scores(self, query: str) -> np.ndarray:
        """BM25 score of every document for ``query`` (shape ``(len(self),)``).

        Vectorised per query term over its posting list; there is no loop over
        documents on the query path.
        """
        out = np.zeros(len(self._doc_tfs), dtype=np.float64)
        if not self._doc_tfs:
            return out
        norm = self._norm
        for term, qtf in sorted(Counter(self.tokenizer(query)).items()):
            posting = self._postings.get(term)
            if posting is None:
                continue
            idx, tf = posting
            out[idx] += qtf * self._idf[term] * tf * (self.k1 + 1.0) / (tf + norm[idx])
        return out
