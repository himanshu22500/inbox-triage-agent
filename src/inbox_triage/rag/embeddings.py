"""Dense encoders for the semantic half of hybrid search.

Two implementations behind one small protocol:

- ``LSAEmbedder`` (default, numpy only, nothing to download): TF-IDF with
  sublinear tf, then a truncated SVD fitted on the knowledge base (latent
  semantic analysis). Queries are folded into the same space by projecting
  their TF-IDF vector onto the fitted components.
- ``FastEmbedEmbedder``: a pretrained ONNX sentence encoder
  (``BAAI/bge-small-en-v1.5`` by default) via the optional ``fastembed`` extra
  (``uv sync --extra embeddings``). It downloads the model on first use.

Every ``embed`` returns L2-normalised rows, so a dot product is a cosine. The one
exception is text with no known term (LSA): its row is all zeros, which scores
0 against everything instead of producing NaNs.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

import numpy as np

from inbox_triage.rag.text import tokenize

EMBEDDER_NAMES = ("lsa", "fastembed")


class EmbedderUnavailableError(ImportError):
    """An optional embedder's package is not installed."""


@runtime_checkable
class Embedder(Protocol):
    """A text encoder. ``fit`` sees the corpus once before any ``embed``.

    ``needs_fit`` says whether ``fit`` learns from the corpus (LSA does, a
    pretrained model does not); when the corpus changes, a retriever must refit
    and re-embed everything for the former, but only the new texts for the
    latter. Encoders whose queries need different treatment from passages may
    also define ``embed_queries(texts)``; retrievers use it when present.
    """

    name: str
    needs_fit: bool

    def fit(self, texts: Sequence[str]) -> None: ...

    def embed(self, texts: Sequence[str]) -> np.ndarray: ...


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    """Rows scaled to unit length; all-zero rows stay zero."""
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.ndim == 1:
        matrix = matrix[None, :]
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return np.divide(matrix, norms, out=np.zeros_like(matrix), where=norms > 0)


def embed_queries(embedder: Embedder, texts: Sequence[str]) -> np.ndarray:
    """Encode queries, using the encoder's query-side method if it has one."""
    fn = getattr(embedder, "embed_queries", None)
    return fn(texts) if callable(fn) else embedder.embed(texts)


# --------------------------------------------------------------------------- #
# LSA: TF-IDF + truncated SVD, numpy only
# --------------------------------------------------------------------------- #


class LSAEmbedder:
    """TF-IDF (sublinear tf, smoothed idf, unit rows) -> truncated SVD.

    ``dim`` is an upper bound: the output has ``min(dim, rank)`` columns, where
    ``rank`` is the numerical rank of the corpus TF-IDF matrix, so a corpus of
    three passages yields at most three dimensions.
    """

    needs_fit = True

    def __init__(self, dim: int = 128) -> None:
        if dim < 1:
            raise ValueError("dim must be >= 1")
        self.dim = dim
        self.name = f"lsa-{dim}"
        self.vocab: dict[str, int] = {}
        self.idf = np.zeros(0)
        self.components = np.zeros((0, 0))  # (k, |vocab|), rows orthonormal
        self._fitted = False

    @property
    def output_dim(self) -> int:
        return int(self.components.shape[0]) if self._fitted else 0

    def _tfidf(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), len(self.vocab)), dtype=np.float64)
        for i, text in enumerate(texts):
            for term, tf in Counter(tokenize(text)).items():
                j = self.vocab.get(term)
                if j is not None:
                    out[i, j] = 1.0 + math.log(tf)
        return l2_normalize(out * self.idf)

    def fit(self, texts: Sequence[str]) -> None:
        texts = list(texts)
        df: Counter[str] = Counter()
        for text in texts:
            df.update(set(tokenize(text)))
        self.vocab = {t: j for j, t in enumerate(sorted(df))}
        n = len(texts)
        self.idf = np.array(
            [math.log((1 + n) / (1 + df[t])) + 1.0 for t in sorted(df)],
            dtype=np.float64,
        )
        self._fitted = True
        x = self._tfidf(texts)
        if x.size == 0:
            self.components = np.zeros((0, len(self.vocab)))
            return
        _, s, vt = np.linalg.svd(x, full_matrices=False)
        rank = int(np.sum(s > s[0] * 1e-10)) if s.size and s[0] > 0 else 0
        k = min(self.dim, rank)
        comps = vt[:k]
        # Deterministic signs (largest-magnitude loading positive), so vectors are
        # reproducible across LAPACK builds; cosines do not depend on it.
        signs = np.sign(comps[np.arange(k), np.argmax(np.abs(comps), axis=1)])
        signs[signs == 0] = 1.0
        self.components = comps * signs[:, None]

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("LSAEmbedder.embed() called before fit()")
        texts = list(texts)
        if self.components.shape[0] == 0:
            return np.zeros((len(texts), 1))
        return l2_normalize(self._tfidf(texts) @ self.components.T)


# --------------------------------------------------------------------------- #
# fastembed: optional pretrained encoder
# --------------------------------------------------------------------------- #

_FASTEMBED_HINT = (
    "The 'fastembed' embedder needs the optional extra: run "
    "`uv sync --extra embeddings` (or set INBOX_TRIAGE_EMBEDDER=lsa)."
)


def _import_fastembed() -> Any:
    try:
        import fastembed  # optional extra, imported lazily
    except ImportError as exc:
        raise EmbedderUnavailableError(_FASTEMBED_HINT) from exc
    return fastembed


def fastembed_available() -> bool:
    try:
        _import_fastembed()
    except EmbedderUnavailableError:
        return False
    return True


class FastEmbedEmbedder:
    """A pretrained sentence encoder via ``fastembed`` (ONNX, CPU).

    The package is imported when the object is created (so a missing extra fails
    fast with an actionable message); the model itself loads, and downloads to
    ``cache_dir`` if needed, on the first ``embed``.
    """

    needs_fit = False

    def __init__(
        self,
        model: str = "BAAI/bge-small-en-v1.5",
        cache_dir: str | None = ".cache/fastembed",
    ) -> None:
        self._fastembed = _import_fastembed()
        self.model = model
        self.cache_dir = cache_dir
        self.name = f"fastembed:{model}"
        self._encoder: Any = None

    def _load(self) -> Any:
        if self._encoder is None:
            self._encoder = self._fastembed.TextEmbedding(
                model_name=self.model, cache_dir=self.cache_dir
            )
        return self._encoder

    def fit(self, texts: Sequence[str]) -> None:
        """No-op: the encoder is pretrained."""

    @staticmethod
    def _stack(vectors: Any, n: int) -> np.ndarray:
        rows = [np.asarray(v, dtype=np.float64) for v in vectors]
        return l2_normalize(np.vstack(rows)) if rows else np.zeros((n, 0))

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        texts = list(texts)
        if not texts:
            return np.zeros((0, 0))
        return self._stack(self._load().passage_embed(texts), len(texts))

    def embed_queries(self, texts: Sequence[str]) -> np.ndarray:
        # bge models expect an instruction prefix on queries; fastembed adds it.
        texts = list(texts)
        if not texts:
            return np.zeros((0, 0))
        return self._stack(self._load().query_embed(texts), len(texts))


def get_embedder(name: str) -> Embedder:
    """``"lsa"``, ``"lsa:<dim>"``, ``"fastembed"`` or ``"fastembed:<model>"``."""
    kind, _, arg = name.strip().partition(":")
    kind = kind.lower()
    if kind == "lsa":
        return LSAEmbedder(dim=int(arg)) if arg else LSAEmbedder()
    if kind == "fastembed":
        return FastEmbedEmbedder(model=arg) if arg else FastEmbedEmbedder()
    raise ValueError(f"unknown embedder {name!r}; choose one of {EMBEDDER_NAMES}")
