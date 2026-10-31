"""Retrieval evaluation: metrics on hand-computed fixtures, queries, CLI."""

from __future__ import annotations

import json
import sys
import types

import pytest

from inbox_triage.eval import retrieval as ev
from inbox_triage.eval.dataset import EvalEmail
from inbox_triage.models import KBChunk, RetrievedChunk


def email(
    eid: str, gold: list[str], *, subject: str = "Help", body: str = "Body"
) -> EvalEmail:
    return EvalEmail.model_validate(
        {
            "id": eid,
            "thread_id": f"t-{eid}",
            "message_id": f"<{eid}@example.com>",
            "from": "Customer <customer@example.com>",
            "subject": subject,
            "date": "2026-11-01T10:00:00Z",
            "body": body,
            "labels": {
                "category": "spam" if not gold else "refund",
                "intent": "spam" if not gold else "request_refund",
                "priority": "normal",
                "sentiment": "neutral",
                "route": "spam" if not gold else "billing",
                "escalate": False,
            },
            "gold_doc_ids": gold,
        }
    )


class FakeRetriever:
    """Returns a fixed ranking of doc ids per query (one chunk per entry)."""

    def __init__(self, rankings: dict[str, list[str]]):
        self.rankings = rankings
        self.queries: list[str] = []

    def search(self, query: str, k: int = 5) -> list[RetrievedChunk]:
        self.queries.append(query)
        subject = query.split("\n\n")[0]
        out = []
        for i, doc in enumerate(self.rankings.get(subject, [])[:k]):
            c = KBChunk(
                chunk_id=f"{doc}#{i}", doc_id=doc, title=doc, source="policy", text=""
            )
            out.append(RetrievedChunk(chunk=c, score=1.0 / (i + 1)))
        return out

    def add_chunks(self, chunks: list[KBChunk]) -> None:
        raise NotImplementedError


@pytest.fixture
def no_cleaner(monkeypatch):
    monkeypatch.setitem(sys.modules, "inbox_triage.ingest.clean", None)


def test_score_ranking_counts_chunks_not_docs():
    row = ev.score_ranking(
        ["refund", "refund", "shipping"], ["shipping"], ks=(1, 3), mrr_depth=10
    )
    assert row == {
        "hit@1": 0.0,
        "hit@3": 1.0,
        "recall@1": 0.0,
        "recall@3": 1.0,
        "mrr@10": pytest.approx(1 / 3),
    }
    with pytest.raises(ValueError):
        ev.score_ranking(["a"], [])


def test_metrics_match_hand_computed_values(no_cleaner):
    emails = [
        email("e1", ["refund-policy"], subject="s1"),
        email("e2", ["shipping-policy", "warranty-policy"], subject="s2"),
        email("e3", ["privacy-policy"], subject="s3"),
        email("e4", [], subject="spam"),
    ]
    other = [f"other-{i}" for i in range(7)]
    fake = FakeRetriever(
        {
            "s1": ["refund-policy", "shipping-policy"],  # first hit at 1
            "s2": ["device", "shipping-policy", "x", "warranty-policy", "y"],  # at 2
            "s3": [*other, "privacy-policy"],  # at 8: inside MRR@10, outside top 5
            "spam": ["refund-policy"],
        }
    )
    report = ev.evaluate_retrieval(emails, {"fake": fake}, ks=(1, 3, 5))
    assert report["n_emails"] == 4 and report["n_scored"] == 3
    assert report["n_skipped_no_gold"] == 1
    assert len(fake.queries) == 3  # spam is never searched
    m = report["retrievers"]["fake"]["metrics"]
    assert m["hit@1"] == pytest.approx(1 / 3)
    assert m["hit@3"] == pytest.approx(2 / 3)
    assert m["hit@5"] == pytest.approx(2 / 3)
    assert m["recall@1"] == pytest.approx(1 / 3)
    assert m["recall@3"] == pytest.approx((1 + 0.5 + 0) / 3)
    assert m["recall@5"] == pytest.approx((1 + 1 + 0) / 3)
    assert m["mrr@10"] == pytest.approx((1 + 1 / 2 + 1 / 8) / 3)
    rows = {r["id"]: r for r in report["retrievers"]["fake"]["per_email"]}
    assert (
        rows["e3"]["first_hit_rank"] == 8
        and rows["e1"]["retrieved"][0] == "refund-policy#0"
    )
    assert report["retrievers"]["fake"]["by_category"]["refund"]["n"] == 3
    assert report["retrievers"]["fake"]["latency_ms"]["p50"] >= 0


def test_mrr_depth_cuts_off(no_cleaner):
    fake = FakeRetriever({"s": [f"o{i}" for i in range(10)] + ["gold"]})  # rank 11
    report = ev.evaluate_retrieval([email("e", ["gold"], subject="s")], {"f": fake})
    assert report["retrievers"]["f"]["metrics"]["mrr@10"] == 0.0
    deeper = ev.evaluate_retrieval(
        [email("e", ["gold"], subject="s")], {"f": fake}, mrr_depth=20
    )
    assert deeper["retrievers"]["f"]["metrics"]["mrr@20"] == pytest.approx(1 / 11)


def test_query_is_subject_plus_raw_body_without_cleaner(no_cleaner):
    fake = FakeRetriever({})
    report = ev.evaluate_retrieval(
        [email("e", ["refund-policy"], subject="Refund", body="Hi\n\n> old quote")],
        {"f": fake},
    )
    assert fake.queries == ["Refund\n\nHi\n\n> old quote"]
    assert report["query"]["body"] == "raw_body"
    assert report["retrievers"]["f"]["metrics"]["hit@1"] == 0.0


def test_query_uses_clean_body_when_available(monkeypatch):
    module = types.ModuleType("inbox_triage.ingest.clean")
    module.clean_body = lambda body: (
        body.split("\n\n>")[0] if "boom" not in body else ""
    )
    monkeypatch.setitem(sys.modules, "inbox_triage.ingest.clean", module)
    fake = FakeRetriever({})
    emails = [
        email("a", ["refund-policy"], subject="Refund", body="Latest\n\n> quoted"),
        email("b", ["refund-policy"], subject="Other", body="boom"),  # cleans to ""
    ]
    report = ev.evaluate_retrieval(emails, {"f": fake})
    assert fake.queries == ["Refund\n\nLatest", "Other\n\nboom"]
    assert report["query"] == {
        "fields": "subject + latest message",
        "body": "clean_body",
        "clean_body_fallbacks": 1,
    }


def test_sample_emails_is_seeded_and_keeps_order():
    items = list(range(50))
    a = ev.sample_emails(items, 10, seed=7)
    assert a == ev.sample_emails(items, 10, seed=7) == sorted(a) and len(a) == 10
    assert a != ev.sample_emails(items, 10, seed=8)
    assert ev.sample_emails(items, None, seed=0) == items
    assert ev.sample_emails(items, 99, seed=0) == items


def _write_fixture(tmp_path):
    policies = tmp_path / "kb" / "policies"
    policies.mkdir(parents=True)
    (policies / "refund-policy.md").write_text(
        "# Refund policy\n\n## Window\n\nFull refund within 30 days of delivery.\n",
        encoding="utf-8",
    )
    (policies / "device-troubleshooting.md").write_text(
        "# Troubleshooting\n\n## Error codes\n\nE4 means an HVAC wiring fault.\n",
        encoding="utf-8",
    )
    (tmp_path / "kb" / "kb.json").write_text("{}", encoding="utf-8")
    rows = [
        email(
            "e1",
            ["refund-policy"],
            subject="Refund please",
            body="I want my money back",
        ),
        email("e2", ["device-troubleshooting"], subject="E4 on screen", body="Wiring?"),
        email("e3", [], subject="Win a prize", body="Click here"),
    ]
    dataset = tmp_path / "emails.jsonl"
    dataset.write_text(
        "\n".join(r.model_dump_json(by_alias=True) for r in rows) + "\n",
        encoding="utf-8",
    )
    return dataset, tmp_path / "kb"


def test_cli_writes_report_and_skips_missing_fastembed(
    tmp_path, monkeypatch, capsys, no_cleaner
):
    monkeypatch.setitem(sys.modules, "fastembed", None)
    monkeypatch.setattr(ev, "_git_commit", lambda: "abc123")
    dataset, kb = _write_fixture(tmp_path)
    out = tmp_path / "report.json"
    code = ev.main(
        [
            "--dataset",
            str(dataset),
            "--kb",
            str(kb),
            "--out",
            str(out),
            "--embedders",
            "lsa:8,fastembed",
        ]
    )
    assert code == 0
    report = json.loads(out.read_text())
    assert set(report["retrievers"]) == {"bm25", "dense-lsa:8", "hybrid-lsa:8"}
    assert (
        "uv sync --extra embeddings"
        in report["config"]["embedders_skipped"]["fastembed"]
    )
    assert report["config"]["n_chunks"] == 2 and report["n_scored"] == 2
    assert report["retrievers"]["hybrid-lsa:8"]["metrics"]["hit@1"] == 1.0
    meta = report["metadata"]
    assert meta["git_commit"] == "abc123" and meta["cpu_count"] and meta["numpy"]
    assert {"python", "platform", "machine", "timestamp", "package_version"} <= set(
        meta
    )
    printed = capsys.readouterr().out
    assert "| retriever | hit@1 | hit@3 | hit@5 | recall@5 | MRR@10 |" in printed
    assert "skipped fastembed" in printed


def test_cli_default_output_path_and_limit(tmp_path, monkeypatch, no_cleaner):
    monkeypatch.setattr(ev, "_git_commit", lambda: None)
    dataset, kb = _write_fixture(tmp_path)
    monkeypatch.chdir(tmp_path)
    args = ["--dataset", str(dataset), "--kb", str(kb), "--embedders", "lsa"]
    assert ev.main([*args, "--limit", "1", "--seed", "3", "--no-per-email"]) == 0
    [out] = (tmp_path / "benchmarks" / "results").glob("retrieval-*.json")
    report = json.loads(out.read_text())
    assert report["n_emails"] == 1 and report["config"]["n_emails_in_dataset"] == 3
    assert (
        report["config"]["seed"] == 3
        and "per_email" not in report["retrievers"]["bm25"]
    )


def test_git_commit_is_best_effort(monkeypatch):
    def boom(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(ev.subprocess, "run", boom)
    assert ev._git_commit() is None
