"""Knowledge base and hybrid retrieval (BM25 + dense, fused with RRF).

Typical use::

    from inbox_triage.rag import build_retriever
    retriever = build_retriever(settings)          # loads settings.kb_dir
    hits = retriever.search("my T1 shows E4", k=5)  # list[RetrievedChunk]
    hits[0].chunk.chunk_id                          # "device-troubleshooting#3"
"""

from __future__ import annotations

from inbox_triage.config import Settings, get_settings
from inbox_triage.rag.base import Retriever
from inbox_triage.rag.bm25 import BM25Index
from inbox_triage.rag.embeddings import (
    Embedder,
    EmbedderUnavailableError,
    FastEmbedEmbedder,
    LSAEmbedder,
    fastembed_available,
    get_embedder,
)
from inbox_triage.rag.hybrid import (
    MODES,
    HybridRetriever,
    index_text,
    reciprocal_rank_fusion,
)
from inbox_triage.rag.kb import (
    load_knowledge_base,
    load_policy_docs,
    load_resolved_threads,
    split_text,
)
from inbox_triage.rag.text import STOPWORDS, stem, tokenize


def build_retriever(
    settings: Settings | None = None, *, mode: str | None = None
) -> HybridRetriever:
    """A retriever over ``settings.kb_dir`` with the ``settings.embedder`` encoder.

    ``mode`` defaults to ``"hybrid"``; ``"bm25"`` skips the dense encoder.
    """
    settings = settings or get_settings()
    mode = mode or "hybrid"
    chunks = load_knowledge_base(settings.kb_dir)
    embedder = None if mode == "bm25" else get_embedder(settings.embedder)
    return HybridRetriever(chunks, embedder, mode=mode)


__all__ = [
    "MODES",
    "STOPWORDS",
    "BM25Index",
    "Embedder",
    "EmbedderUnavailableError",
    "FastEmbedEmbedder",
    "HybridRetriever",
    "LSAEmbedder",
    "Retriever",
    "build_retriever",
    "fastembed_available",
    "get_embedder",
    "index_text",
    "load_knowledge_base",
    "load_policy_docs",
    "load_resolved_threads",
    "reciprocal_rank_fusion",
    "split_text",
    "stem",
    "tokenize",
]
