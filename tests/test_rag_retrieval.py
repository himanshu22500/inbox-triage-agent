"""Tokenizer, BM25, dense encoders and the hybrid (RRF) retriever."""

from __future__ import annotations

import math
import sys
import types

import numpy as np
import pytest

from inbox_triage.config import Settings
from inbox_triage.models import KBChunk
from inbox_triage.rag import (
    BM25Index,
    EmbedderUnavailableError,
    FastEmbedEmbedder,
    HybridRetriever,
    LSAEmbedder,
    Retriever,
    build_retriever,
    get_embedder,
    reciprocal_rank_fusion,
    stem,
    tokenize,
)


def chunk(cid: str, text: str, title: str = "") -> KBChunk:
    doc = cid.split("#")[0]
    return KBChunk(
        chunk_id=cid, doc_id=doc, title=title or doc, source="policy", text=text
    )


KB = [
    chunk("refund-policy#0", "Devices get a full refund within 30 days of delivery."),
    chunk(
        "refund-policy#1",
        "Hearthly Plus monthly plans are not refunded for partial months.",
    ),
    chunk(
        "shipping-policy#0",
        "Standard shipping takes 3-5 business days; express 1-2 days.",
    ),
    chunk(
        "shipping-policy#1",
        "Lost package: no tracking movement for 7 days opens a carrier trace.",
    ),
    chunk(
        "device-troubleshooting#0",
        "Error E4 means an HVAC wiring fault: no call for heat.",
    ),
    chunk(
        "device-troubleshooting#1", "Error E2 means the Wi-Fi password was rejected."
    ),
    chunk("account-security#0", "Password reset links are valid for 1 hour."),
    chunk("privacy-policy#0", "Data deletion requests are handled within 30 days."),
]


# --------------------------------------------------------------------------- #
# Tokenizer
# --------------------------------------------------------------------------- #


def test_tokenizer_keeps_codes_and_drops_stopwords():
    assert tokenize("Hi, my T2 Pro shows error E4!") == [
        "t2",
        "pro",
        "show",
        "error",
        "e4",
    ]
    assert tokenize("Order HL-104233 / RMA-55012") == [
        "order",
        "hl104233",
        "hl",
        "104233",
        "rma55012",
        "rma",
        "55012",
    ]
    assert tokenize("Wi-Fi 2.4 GHz, app 4.2.1, $5.99/month") == [
        "wifi",
        "wi",
        "fi",
        "2.4",
        "ghz",
        "app",
        "4.2.1",
        "5.99",
        "month",
    ]
    # A sentence-final period is not a joiner; a hyphenated code matches its
    # unhyphenated spelling.
    assert tokenize("It ended.") == ["end"]
    assert set(tokenize("wifi")) <= set(tokenize("Wi-Fi"))
    assert "104233" in tokenize("HL-104233")


def test_tokenizer_handles_apostrophes_case_and_empty_text():
    assert tokenize("Don't CHARGE the customer's card") == ["charg", "customer", "card"]
    assert tokenize("I can’t log in") == ["log"]  # curly apostrophe
    assert tokenize("") == [] and tokenize("the and of, hello thanks") == []


@pytest.mark.parametrize(
    "forms, root",
    [
        (["refund", "refunds", "refunded", "refunding"], "refund"),
        (["charge", "charges", "charged", "charging"], "charg"),
        (["ship", "ships", "shipped", "shipping"], "ship"),
        (["bill", "bills", "billed", "billing"], "bill"),
        (["address", "addresses"], "address"),
        (["battery", "batteries"], "battery"),
        (["apply", "applied"], "apply"),
        (["device", "devices"], "devic"),
        (["switch", "switches"], "switch"),
    ],
)
def test_stemmer_conflates_inflections(forms, root):
    assert {stem(f) for f in forms} == {root}


def test_stemmer_leaves_short_words_codes_and_ss_us_endings():
    for word in (
        "status",
        "plus",
        "access",
        "gas",
        "e4",
        "t2",
        "hl104233",
        "free",
        "need",
    ):
        assert stem(word) == word


# --------------------------------------------------------------------------- #
# BM25
# --------------------------------------------------------------------------- #


def test_bm25_hand_computed_score():
    index = BM25Index().fit(["apple banana", "banana cherry"])
    # N=2, df(apple)=1 -> idf = ln(1 + 1.5/1.5) = ln 2; tf=1 and |d| = avgdl, so
    # the tf part is 1 * 2.5 / (1 + 1.5) = 1.
    np.testing.assert_allclose(index.scores("apple"), [math.log(2), 0.0])
    # idf of a term in every document stays positive: ln(1 + 0.5/2.5).
    assert index.idf("banana") == pytest.approx(math.log(1.2))
    # idf() takes index terms (tokenized, so stemmed: "apple" -> "appl").
    assert index.idf("apple") == 0.0
    assert index.idf(stem("apple")) == pytest.approx(math.log(2))
    assert index.idf(stem("apple")) > index.idf("banana") > 0


def test_bm25_exact_code_match_ranks_first_and_rare_terms_dominate():
    index = BM25Index().fit([c.text for c in KB])
    scores = index.scores("error E4")
    assert int(np.argmax(scores)) == 4
    assert scores[4] > scores[5] > 0  # both share "error"; only one has "e4"
    assert scores[0] == 0.0


def test_bm25_length_normalisation_and_repeated_terms():
    index = BM25Index().fit(["refund", "refund " + "filler " * 20, "other"])
    s = index.scores("refund")
    assert s[0] > s[1] > 0 == s[2]
    assert np.all(index.scores("refund refund") == 2 * s)  # query tf counts


def test_bm25_add_equals_fit_and_handles_empty():
    a = BM25Index().fit(["apple banana", "banana cherry"])
    b = BM25Index().fit(["apple banana"]).add(["banana cherry"])
    np.testing.assert_allclose(a.scores("banana apple"), b.scores("banana apple"))
    assert len(b) == 2
    assert BM25Index().scores("anything").shape == (0,)
    assert not a.scores("the of and").any()
    with pytest.raises(ValueError):
        BM25Index(b=1.5)


# --------------------------------------------------------------------------- #
# Dense encoders
# --------------------------------------------------------------------------- #


def test_lsa_shapes_normalisation_and_fold_in():
    texts = [c.text for c in KB]
    lsa = LSAEmbedder(dim=4)
    lsa.fit(texts)
    docs = lsa.embed(texts)
    assert docs.shape == (len(texts), 4) and lsa.output_dim == 4
    np.testing.assert_allclose(np.linalg.norm(docs, axis=1), 1.0)
    q = lsa.embed(["wiring fault E4"])[0]
    assert int(np.argmax(docs @ q)) == 4
    assert lsa.name == "lsa-4"


def test_lsa_tiny_corpus_caps_dim_at_rank_and_unknown_text_is_zero():
    lsa = LSAEmbedder(dim=128)
    lsa.fit(["refund window", "shipping times", "refund window"])  # rank 2
    assert lsa.output_dim == 2
    out = lsa.embed(["refund", "zebra quantum"])
    assert out.shape == (2, 2)
    assert np.linalg.norm(out[0]) == pytest.approx(1.0)
    assert not out[1].any() and not np.isnan(out).any()


def test_lsa_is_deterministic_and_must_be_fitted():
    texts = [c.text for c in KB]
    a, b = LSAEmbedder(dim=6), LSAEmbedder(dim=6)
    a.fit(texts)
    b.fit(texts)
    np.testing.assert_allclose(a.embed(texts), b.embed(texts))
    with pytest.raises(RuntimeError, match="fit"):
        LSAEmbedder().embed(["x"])
    empty = LSAEmbedder()
    empty.fit(["the and of"])  # no terms at all
    assert empty.embed(["refund"]).shape == (1, 1)


def test_fastembed_missing_gives_install_hint(monkeypatch):
    monkeypatch.setitem(sys.modules, "fastembed", None)  # import fails
    with pytest.raises(EmbedderUnavailableError, match="uv sync --extra embeddings"):
        FastEmbedEmbedder()
    with pytest.raises(ImportError):  # it is an ImportError too
        get_embedder("fastembed")


def test_fastembed_uses_passage_and_query_sides(monkeypatch):
    calls: list[tuple[str, list[str]]] = []

    class FakeTextEmbedding:
        def __init__(self, model_name, cache_dir):
            calls.append(("init", [model_name, cache_dir]))

        def passage_embed(self, texts):
            calls.append(("passage", list(texts)))
            return (np.array([3.0, 4.0]) for _ in texts)

        def query_embed(self, texts):
            calls.append(("query", list(texts)))
            return iter([np.array([0.0, 2.0]) for _ in texts])

    fake = types.ModuleType("fastembed")
    fake.TextEmbedding = FakeTextEmbedding
    monkeypatch.setitem(sys.modules, "fastembed", fake)
    emb = get_embedder("fastembed:test/model")
    assert emb.name == "fastembed:test/model" and not emb.needs_fit
    emb.fit(["ignored"])
    assert calls == []  # the model loads lazily
    np.testing.assert_allclose(emb.embed(["a", "b"]), [[0.6, 0.8], [0.6, 0.8]])
    np.testing.assert_allclose(emb.embed_queries(["q"]), [[0.0, 1.0]])
    assert [c[0] for c in calls] == ["init", "passage", "query"]
    assert calls[0][1][0] == "test/model"


def test_get_embedder_parses_names():
    assert get_embedder("lsa").name == "lsa-128"
    assert get_embedder(" LSA:32 ").name == "lsa-32"
    with pytest.raises(ValueError, match="unknown embedder"):
        get_embedder("word2vec")


# --------------------------------------------------------------------------- #
# Reciprocal rank fusion and the hybrid retriever
# --------------------------------------------------------------------------- #


def test_rrf_hand_checked():
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["c", "a", "d"]], k=60)
    assert fused == pytest.approx(
        {"a": 1 / 61 + 1 / 62, "b": 1 / 62, "c": 1 / 63 + 1 / 61, "d": 1 / 63}
    )
    assert sorted(fused, key=lambda x: -fused[x]) == ["a", "c", "b", "d"]
    # A repeated id counts once, at its best rank.
    assert reciprocal_rank_fusion([["a", "a", "b"]], k=0) == {"a": 1.0, "b": 1 / 3}
    # Explicit ranks may tie (competition ranking).
    assert reciprocal_rank_fusion(
        [{"a": 1, "b": 1, "c": 3}, ["b"]], k=0
    ) == pytest.approx({"a": 1.0, "b": 2.0, "c": 1 / 3})


class TableEmbedder:
    """Vectors chosen by the first table key found in the text (order matters)."""

    name = "table"
    needs_fit = False

    def __init__(self, table: dict[str, list[float]]):
        self.table = table
        self.embedded: list[str] = []

    def fit(self, texts):
        pass

    def embed(self, texts):
        self.embedded.extend(texts)
        rows = [self.table[next(k for k in self.table if k in t)] for t in texts]
        arr = np.asarray(rows, dtype=float)
        return arr / np.linalg.norm(arr, axis=1, keepdims=True)


def test_hybrid_fuses_hand_checked_example():
    chunks = [
        chunk("one#0", "alpha alpha", title="one"),
        chunk("two#0", "alpha beta", title="two"),
        chunk("three#0", "gamma", title="three"),
    ]
    # BM25 for "alpha": one (tf 2) > two (tf 1); three shares no term.
    # Dense cosines with the query [0, 1]: one 0 (not a candidate), two 0.8,
    # three 0.6.
    emb = TableEmbedder(
        {"one": [1, 0], "two": [0.6, 0.8], "three": [0.8, 0.6], "alpha": [0, 1]}
    )
    r = HybridRetriever(chunks, emb, max_per_doc=None)
    hits = r.search("alpha", k=5)
    got = [(h.chunk.chunk_id, h.bm25_rank, h.dense_rank) for h in hits]
    assert got == [("two#0", 2, 1), ("one#0", 1, None), ("three#0", None, 2)]
    assert [h.score for h in hits] == pytest.approx([1 / 62 + 1 / 61, 1 / 61, 1 / 62])


def test_modes_fill_only_their_own_rank():
    r = HybridRetriever(KB, LSAEmbedder(dim=8))
    hybrid = r.search("error E4 wiring", k=3)
    assert hybrid[0].chunk.chunk_id == "device-troubleshooting#0"
    assert hybrid[0].bm25_rank == 1 and hybrid[0].dense_rank == 1
    bm25 = r.with_mode("bm25").search("error E4 wiring", k=3)
    dense = r.with_mode("dense").search("error E4 wiring", k=3)
    assert all(h.dense_rank is None and h.bm25_rank for h in bm25)
    assert all(h.bm25_rank is None and h.dense_rank for h in dense)
    # In a single-list mode the score is still 1 / (rrf_k + rank).
    assert [h.score for h in bm25] == pytest.approx(
        [1 / (60 + h.bm25_rank) for h in bm25]
    )
    with pytest.raises(ValueError, match="mode"):
        HybridRetriever(KB, mode="sparse")
    bm25_only = HybridRetriever(KB, mode="bm25")
    assert bm25_only.embedder is None and bm25_only.name == "bm25"
    with pytest.raises(ValueError, match="dense index"):
        bm25_only.with_mode("hybrid")


def test_per_doc_cap_diversifies_and_backfills():
    chunks = [chunk(f"a#{i}", f"refund refund refund code{i}") for i in range(4)]
    chunks.append(chunk("b#0", "refund and a lot of other words about delivery"))
    capped = HybridRetriever(chunks, mode="bm25", max_per_doc=2)
    assert [h.chunk.chunk_id for h in capped.search("refund", k=3)] == [
        "a#0",
        "a#1",
        "b#0",
    ]
    uncapped = HybridRetriever(chunks, mode="bm25", max_per_doc=None)
    assert [h.chunk.doc_id for h in uncapped.search("refund", k=3)] == ["a", "a", "a"]
    # Only one other doc: the cap is soft, so k results still come back.
    got = [h.chunk.chunk_id for h in capped.search("refund", k=5)]
    assert got == ["a#0", "a#1", "b#0", "a#2", "a#3"]


def test_results_are_deterministic_with_chunk_id_tie_break():
    twins = [chunk(f"{d}-doc#0", "carrier trace", title="Trace") for d in ("z", "a")]
    r = HybridRetriever([*twins, *KB], LSAEmbedder(dim=8))
    hits = r.search("carrier trace", k=2)
    assert [h.chunk.chunk_id for h in hits] == ["a-doc#0", "z-doc#0"]
    # Identical chunks share each rank, so the fused scores tie exactly and
    # only the final order looks at chunk ids.
    assert [(h.bm25_rank, h.dense_rank) for h in hits] == [(1, 1), (1, 1)]
    assert hits[0].score == hits[1].score
    again = HybridRetriever([*twins, *KB], LSAEmbedder(dim=8))
    for q in ("refund within 30 days", "password", "Wi-Fi E2"):
        assert r.search(q, k=5) == again.search(q, k=5) == r.search(q, k=5)


def test_smaller_k_is_a_prefix_of_larger_k():
    r = HybridRetriever(KB, LSAEmbedder(dim=8))
    for q in ("refund 30 days", "lost package tracking", "error"):
        ids = [h.chunk.chunk_id for h in r.search(q, k=10)]
        for k in (1, 3, 5):
            assert [h.chunk.chunk_id for h in r.search(q, k=k)] == ids[:k]


def test_add_chunks_indexes_new_text_and_upserts_by_id():
    r = HybridRetriever(KB, LSAEmbedder(dim=8))
    assert r.search("installer partner programme", k=3) == []
    note = KBChunk(
        chunk_id="feedback-001#0",
        doc_id="feedback-001",
        title="Reviewer note",
        source="feedback",
        text="Installer partner programme applications go to the partners page.",
    )
    r.add_chunks([note])
    assert len(r) == len(KB) + 1 and r.get("feedback-001#0") == note
    assert (
        r.search("installer partner programme", k=1)[0].chunk.chunk_id
        == "feedback-001#0"
    )
    edited = note.model_copy(update={"text": "Bulk orders of 50+ units get 15% off."})
    r.add_chunks([edited])
    assert len(r) == len(KB) + 1 and r.get("feedback-001#0").text.startswith("Bulk")
    assert r.search("installer partner programme", k=3) == []
    with pytest.raises(ValueError, match="duplicate"):
        r.add_chunks([note, note])
    assert r.get("missing#0") is None and r.chunks[-1] == edited


def test_add_chunks_embeds_only_new_text_with_a_pretrained_encoder():
    emb = TableEmbedder({"": [1.0, 0.0]})
    r = HybridRetriever(KB, emb)
    assert len(emb.embedded) == len(KB)
    r.add_chunks([chunk("new#0", "a brand new passage")])
    assert len(emb.embedded) == len(KB) + 1 and emb.embedded[-1].endswith(
        "brand new passage"
    )


def test_empty_inputs_and_protocol():
    r = HybridRetriever([], LSAEmbedder())
    assert r.search("refund") == [] and len(r) == 0
    r.add_chunks([KB[0]])
    assert r.search("refund", k=1)[0].chunk.chunk_id == "refund-policy#0"
    full: Retriever = HybridRetriever(KB)  # satisfies the agents' protocol
    assert full.search("", k=5) == [] and full.search("refund", k=0) == []
    with pytest.raises(ValueError, match="duplicate"):
        HybridRetriever([KB[0], KB[0]])


def test_build_retriever_from_settings(tmp_path):
    policies = tmp_path / "policies"
    policies.mkdir()
    (policies / "refund-policy.md").write_text(
        "# Refund policy\n\n## Window\n\nFull refund within 30 days.\n",
        encoding="utf-8",
    )
    settings = Settings(kb_dir=str(tmp_path), embedder="lsa", _env_file=None)
    r = build_retriever(settings)
    assert r.mode == "hybrid" and r.name == "hybrid-lsa-128"
    assert r.search("refund", k=1)[0].chunk.title == "Refund policy › Window"
    assert build_retriever(settings, mode="bm25").embedder is None
