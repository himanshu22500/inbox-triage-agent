"""Retrieval evaluation: does the retriever surface the documents a reply needs?

Run it::

    uv run python -m inbox_triage.eval.retrieval \\
        --dataset data/eval/emails.jsonl --kb data/kb \\
        [--embedders lsa,fastembed] [--limit 100 --seed 0] [--out path.json]

It builds BM25, dense and hybrid retrievers over the same knowledge base (a
dense/hybrid pair per encoder; ``fastembed`` ones only if the optional extra is
installed, otherwise listed as skipped), scores them on the labelled emails,
writes a JSON report (default ``benchmarks/results/retrieval-<UTC time>.json``)
and prints a markdown table.

Exact definitions
-----------------
Query
    ``subject + "\\n\\n" + latest message``. The latest message is
    ``inbox_triage.ingest.clean.clean_body(body)`` (quoted history and signature
    removed) when that module imports; otherwise the raw body. The report
    records which was used, and how many emails fell back to the raw body
    because cleaning failed or returned nothing.
Scored emails
    Emails with a non-empty ``gold_doc_ids`` (spam has none and is skipped; the
    report gives ``n_scored`` and ``n_skipped_no_gold``).
Ranking
    One ``search(query, k=D)`` call per email, with ``D = max(max(ks), mrr_depth)``.
    The top-k for every k is the first k chunks of that list (the hybrid
    retriever's results for k are a prefix of those for any larger k). Ranks
    count *chunks*, as the drafter sees them, not distinct documents.
A chunk is relevant
    when its ``doc_id`` is in the email's ``gold_doc_ids`` (document-level
    relevance: any chunk of a gold document counts).
``hit@k``
    1 if at least one of the top-k chunks is relevant, else 0.
``recall@k``
    ``|gold docs that appear among the top-k chunks| / |gold docs|``.
``mrr@D`` (D = ``mrr_depth``, 10 by default)
    ``1 / rank`` of the first relevant chunk if it is within the top D, else 0.
All three are averaged (macro) over scored emails. Latency is wall-clock time
of each ``search`` call on this machine, in milliseconds.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np

from inbox_triage.rag.base import Retriever

DEFAULT_KS = (1, 3, 5)
DEFAULT_MRR_DEPTH = 10
DEFAULT_OUT_DIR = Path("benchmarks/results")

METRIC_DEFINITIONS = {
    "query": "subject + blank line + latest message (clean_body if importable, else raw body)",
    "relevant": "a retrieved chunk whose doc_id is in gold_doc_ids",
    "hit@k": "1 if any of the top-k chunks is relevant, else 0; mean over scored emails",
    "recall@k": "fraction of gold docs with a chunk in the top k; mean over scored emails",
    "mrr@D": "1/rank of the first relevant chunk within the top D, else 0; mean over scored emails",
    "ranks": "1-based over chunks (not distinct docs), from one search(k=D) per email",
}


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #


def score_ranking(
    retrieved_doc_ids: Sequence[str],
    gold_doc_ids: Iterable[str],
    ks: Sequence[int] = DEFAULT_KS,
    mrr_depth: int = DEFAULT_MRR_DEPTH,
) -> dict[str, float]:
    """Per-email metrics for a ranked list of chunk ``doc_id``s (best first)."""
    gold = set(gold_doc_ids)
    if not gold:
        raise ValueError("score_ranking needs at least one gold doc id")
    out: dict[str, float] = {}
    for k in ks:
        top = set(retrieved_doc_ids[:k])
        out[f"hit@{k}"] = 1.0 if top & gold else 0.0
        out[f"recall@{k}"] = len(top & gold) / len(gold)
    rr = 0.0
    for rank, doc_id in enumerate(retrieved_doc_ids[:mrr_depth], 1):
        if doc_id in gold:
            rr = 1.0 / rank
            break
    out[f"mrr@{mrr_depth}"] = rr
    return out


def _first_hit_rank(retrieved_doc_ids: Sequence[str], gold: set[str]) -> int | None:
    for rank, doc_id in enumerate(retrieved_doc_ids, 1):
        if doc_id in gold:
            return rank
    return None


def _mean_metrics(
    rows: list[dict[str, float]], names: list[str]
) -> dict[str, float | None]:
    if not rows:
        return dict.fromkeys(names)
    return {name: sum(r[name] for r in rows) / len(rows) for name in names}


def _latency_summary(ms: list[float]) -> dict[str, float | None]:
    if not ms:
        return {"mean": None, "p50": None, "p95": None, "max": None}
    arr = np.asarray(ms)
    return {
        "mean": float(arr.mean()),
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "max": float(arr.max()),
    }


# --------------------------------------------------------------------------- #
# Queries
# --------------------------------------------------------------------------- #


def _resolve_cleaner() -> tuple[Callable[[str], Any] | None, str]:
    """``clean_body`` from the ingest package if it imports, resolved per call."""
    try:
        from inbox_triage.ingest.clean import clean_body
    except ImportError:
        return None, "raw_body"
    return clean_body, "clean_body"


def _query_for(email: Any, cleaner: Callable[[str], Any] | None) -> tuple[str, bool]:
    """(query, fell_back_to_raw_body)."""
    body = email.body or ""
    latest, fell_back = body, False
    if cleaner is not None:
        try:
            cleaned = cleaner(body)
        except Exception:  # a cleaner bug must not abort the eval; it is counted
            cleaned = None
        if isinstance(cleaned, str) and cleaned.strip():
            latest = cleaned
        else:
            fell_back = True
    return f"{email.subject or ''}\n\n{latest}".strip(), fell_back


def _category(email: Any) -> str | None:
    labels = getattr(email, "labels", None)
    category = getattr(labels, "category", None)
    return None if category is None else str(category)


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #


def evaluate_retrieval(
    emails: Iterable[Any],
    retrievers: Mapping[str, Retriever],
    ks: Sequence[int] = DEFAULT_KS,
    *,
    mrr_depth: int = DEFAULT_MRR_DEPTH,
    per_email: bool = True,
) -> dict:
    """Score each retriever on the emails (``EvalEmail``-like: ``id``,
    ``subject``, ``body``, ``gold_doc_ids``, optional ``labels.category``).

    See the module docstring for the exact metric definitions.
    """
    ks = sorted({int(k) for k in ks})
    if not ks or ks[0] < 1 or mrr_depth < 1:
        raise ValueError("ks must be positive integers and mrr_depth >= 1")
    depth = max(ks[-1], mrr_depth)
    names = (
        [f"hit@{k}" for k in ks] + [f"recall@{k}" for k in ks] + [f"mrr@{mrr_depth}"]
    )

    emails = list(emails)
    cleaner, body_source = _resolve_cleaner()
    scored: list[tuple[Any, str, set[str]]] = []
    fallbacks = 0
    for email in emails:
        gold = {str(d) for d in (email.gold_doc_ids or [])}
        if not gold:
            continue
        query, fell_back = _query_for(email, cleaner)
        fallbacks += fell_back
        scored.append((email, query, gold))

    report: dict[str, Any] = {
        "ks": ks,
        "mrr_depth": mrr_depth,
        "search_depth": depth,
        "metric_definitions": METRIC_DEFINITIONS,
        "query": {
            "fields": "subject + latest message",
            "body": body_source,
            "clean_body_fallbacks": fallbacks,
        },
        "n_emails": len(emails),
        "n_scored": len(scored),
        "n_skipped_no_gold": len(emails) - len(scored),
        "retrievers": {},
    }

    for name, retriever in retrievers.items():
        rows: list[dict[str, float]] = []
        latencies: list[float] = []
        details: list[dict[str, Any]] = []
        by_cat: dict[str, list[dict[str, float]]] = {}
        for email, query, gold in scored:
            t0 = time.perf_counter()
            hits = retriever.search(query, k=depth)
            latencies.append((time.perf_counter() - t0) * 1000.0)
            doc_ids = [h.chunk.doc_id for h in hits]
            row = score_ranking(doc_ids, gold, ks, mrr_depth)
            rows.append(row)
            cat = _category(email)
            if cat is not None:
                by_cat.setdefault(cat, []).append(row)
            if per_email:
                details.append(
                    {
                        "id": email.id,
                        "category": cat,
                        "gold": sorted(gold),
                        "retrieved": [h.chunk.chunk_id for h in hits],
                        "first_hit_rank": _first_hit_rank(doc_ids, gold),
                    }
                )
        entry: dict[str, Any] = {
            "metrics": _mean_metrics(rows, names),
            "latency_ms": _latency_summary(latencies),
            "by_category": {
                cat: {"n": len(r), **_mean_metrics(r, names)}
                for cat, r in sorted(by_cat.items())
            },
        }
        if per_email:
            entry["per_email"] = details
        report["retrievers"][name] = entry
    return report


def markdown_table(report: dict) -> str:
    ks = report["ks"]
    mrr = f"mrr@{report['mrr_depth']}"
    kmax = ks[-1]
    head = [
        "retriever",
        *[f"hit@{k}" for k in ks],
        f"recall@{kmax}",
        f"MRR@{report['mrr_depth']}",
        "p50 ms",
        "p95 ms",
    ]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]

    def fmt(v: float | None, digits: int = 3) -> str:
        return "n/a" if v is None else f"{v:.{digits}f}"

    for name, entry in report["retrievers"].items():
        m, lat = entry["metrics"], entry["latency_ms"]
        cells = [
            name,
            *[fmt(m[f"hit@{k}"]) for k in ks],
            fmt(m[f"recall@{kmax}"]),
            fmt(m[mrr]),
            fmt(lat["p50"], 2),
            fmt(lat["p95"], 2),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    q = report["query"]
    lines.append("")
    lines.append(
        f"{report['n_scored']} emails scored ({report['n_skipped_no_gold']} without gold docs "
        f"skipped); query body: {q['body']} ({q['clean_body_fallbacks']} fell back to raw)."
    )
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def _git_commit() -> str | None:
    """Best effort; never fails the run."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    commit = out.stdout.strip()
    return commit if out.returncode == 0 and commit else None


def _total_ram_bytes() -> int | None:
    try:
        return int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
    except (AttributeError, ValueError, OSError):
        return None


def _package_version() -> str | None:
    try:
        return metadata.version("inbox-triage-agent")
    except metadata.PackageNotFoundError:
        return None


def run_metadata(now: datetime | None = None) -> dict[str, Any]:
    now = now or datetime.now(UTC)
    return {
        "timestamp": now.isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or None,
        "cpu_count": os.cpu_count(),
        "ram_bytes": _total_ram_bytes(),
        "numpy": np.__version__,
        "package_version": _package_version(),
        "git_commit": _git_commit(),
    }


def sample_emails(emails: list[Any], limit: int | None, seed: int) -> list[Any]:
    """A seeded sample of ``limit`` emails, kept in dataset order."""
    if limit is None or limit >= len(emails):
        return list(emails)
    picked = sorted(random.Random(seed).sample(range(len(emails)), limit))
    return [emails[i] for i in picked]


def build_retrievers(
    chunks: list, embedder_specs: Sequence[str], **params: Any
) -> tuple[dict[str, Retriever], dict[str, str], dict[str, float]]:
    """(retrievers by name, skipped encoders with the reason, build seconds)."""
    from inbox_triage.rag import EmbedderUnavailableError, HybridRetriever, get_embedder

    retrievers: dict[str, Retriever] = {}
    skipped: dict[str, str] = {}
    build_s: dict[str, float] = {}
    t0 = time.perf_counter()
    retrievers["bm25"] = HybridRetriever(chunks, mode="bm25", **params)
    build_s["bm25"] = time.perf_counter() - t0
    for spec in embedder_specs:
        try:
            embedder = get_embedder(spec)
        except EmbedderUnavailableError as exc:
            skipped[spec] = str(exc)
            continue
        t0 = time.perf_counter()
        try:
            hybrid = HybridRetriever(chunks, embedder, mode="hybrid", **params)
        except Exception as exc:  # e.g. the model cannot be downloaded offline
            skipped[spec] = f"{type(exc).__name__}: {exc}"
            continue
        build_s[spec] = time.perf_counter() - t0
        retrievers[f"dense-{spec}"] = hybrid.with_mode("dense")
        retrievers[f"hybrid-{spec}"] = hybrid
    return retrievers, skipped, build_s


def _parse_ks(text: str) -> list[int]:
    return [int(x) for x in text.split(",") if x.strip()]


def main(argv: Sequence[str] | None = None) -> int:
    from inbox_triage.eval.dataset import load_dataset
    from inbox_triage.rag import load_knowledge_base

    parser = argparse.ArgumentParser(
        prog="python -m inbox_triage.eval.retrieval",
        description="Evaluate BM25, dense and hybrid retrieval on the labelled emails.",
    )
    parser.add_argument("--dataset", default="data/eval/emails.jsonl")
    parser.add_argument("--kb", default="data/kb")
    parser.add_argument("--out", default=None, help="JSON report path")
    parser.add_argument("--embedders", default="lsa,fastembed", help="comma-separated")
    parser.add_argument("--limit", type=int, default=None, help="score a seeded sample")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ks", type=_parse_ks, default=list(DEFAULT_KS))
    parser.add_argument("--mrr-depth", type=int, default=DEFAULT_MRR_DEPTH)
    parser.add_argument("--candidates", type=int, default=20)
    parser.add_argument("--rrf-k", type=float, default=60)
    parser.add_argument("--max-per-doc", type=int, default=2, help="0 disables the cap")
    parser.add_argument(
        "--no-per-email", action="store_true", help="omit per-email rows"
    )
    args = parser.parse_args(argv)

    now = datetime.now(UTC)
    out = (
        Path(args.out)
        if args.out
        else DEFAULT_OUT_DIR / f"retrieval-{now:%Y%m%dT%H%M%SZ}.json"
    )
    all_emails = load_dataset(args.dataset)
    emails = sample_emails(all_emails, args.limit, args.seed)
    chunks = load_knowledge_base(args.kb)
    specs = [s.strip() for s in args.embedders.split(",") if s.strip()]
    params = {
        "candidates": args.candidates,
        "rrf_k": args.rrf_k,
        "max_per_doc": args.max_per_doc or None,
    }
    try:
        retrievers, skipped, build_s = build_retrievers(chunks, specs, **params)
    except ValueError as exc:
        parser.error(str(exc))

    report = evaluate_retrieval(
        emails,
        retrievers,
        args.ks,
        mrr_depth=args.mrr_depth,
        per_email=not args.no_per_email,
    )
    report = {
        "metadata": run_metadata(now),
        "config": {
            "dataset": str(args.dataset),
            "kb": str(args.kb),
            "n_emails_in_dataset": len(all_emails),
            "limit": args.limit,
            "seed": args.seed,
            "n_chunks": len(chunks),
            "n_docs": len({c.doc_id for c in chunks}),
            "chunks_by_source": dict(sorted(Counter(c.source for c in chunks).items())),
            "embedders_requested": specs,
            "embedders_skipped": skipped,
            "retrievers": {
                name: getattr(r, "params", dict)() for name, r in retrievers.items()
            },
            "build_seconds": build_s,
        },
        **report,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(markdown_table(report))
    for spec, reason in skipped.items():
        print(f"skipped {spec}: {reason}")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
