"""Profile the pipeline's own overhead (no LLM) and record it as JSON.

    uv run python benchmarks/profile_pipeline.py --limit 300 --label before

Runs the full graph with the deterministic ``heuristic`` provider, so the
profile shows where the service itself spends CPU (graph orchestration,
retrieval, validation, tracing), not model latency. Writes the top functions by
cumulative and own time plus emails/second to
``benchmarks/results/profile-<label>-<ts>.json``.
"""

from __future__ import annotations

import argparse
import asyncio
import cProfile
import io
import json
import pstats
import time
from pathlib import Path

from inbox_triage.config import Settings, with_kb_profile
from inbox_triage.eval.dataset import load_dataset
from inbox_triage.eval.meta import run_metadata
from inbox_triage.eval.runner import sample


def _top(stats: pstats.Stats, key: str, n: int) -> list[dict]:
    stats.sort_stats(key)
    out = []
    for func, (_cc, nc, tt, ct, _callers) in list(stats.stats.items()):  # type: ignore[attr-defined]
        out.append(
            {
                "function": f"{Path(func[0]).name}:{func[1]}:{func[2]}",
                "calls": nc,
                "own_s": round(tt, 4),
                "cumulative_s": round(ct, 4),
            }
        )
    field = "cumulative_s" if key == "cumulative" else "own_s"
    return sorted(out, key=lambda r: r[field], reverse=True)[:n]


async def _run(pipeline, rows, concurrency: int) -> float:
    gate = asyncio.Semaphore(concurrency)

    async def one(row):
        async with gate:
            return await pipeline.triage(
                row.to_message(), history=row.history_messages()
            )

    start = time.perf_counter()
    await asyncio.gather(*(one(r) for r in rows))
    return time.perf_counter() - start


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="data/eval/emails.jsonl")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--label", default="run")
    parser.add_argument("--out-dir", default="benchmarks/results")
    args = parser.parse_args()

    from inbox_triage.pipeline import build_pipeline

    settings = with_kb_profile(
        Settings(provider="heuristic", db_path=":memory:", otel_exporter="none")
    )
    rows = sample(load_dataset(args.dataset), args.limit, args.seed)
    build_start = time.perf_counter()
    pipeline = build_pipeline(settings)
    build_s = time.perf_counter() - build_start

    asyncio.run(_run(pipeline, rows[:10], args.concurrency))  # warm-up
    walls = [
        asyncio.run(_run(pipeline, rows, args.concurrency)) for _ in range(args.repeats)
    ]

    profiler = cProfile.Profile()
    profiler.enable()
    asyncio.run(_run(pipeline, rows, args.concurrency))
    profiler.disable()
    stats = pstats.Stats(profiler, stream=io.StringIO())

    best = min(walls)
    report = {
        "kind": "profile",
        "label": args.label,
        "config": vars(args),
        "meta": run_metadata(),
        "n": len(rows),
        "pipeline_build_s": build_s,
        "wall_s": walls,
        "emails_per_s_best": len(rows) / best,
        "ms_per_email_best": 1000 * best / len(rows),
        "top_cumulative": _top(stats, "cumulative", 25),
        "top_own": _top(stats, "tottime", 25),
    }
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"profile-{args.label}-{time.strftime('%Y%m%dT%H%M%S')}.json"
    path.write_text(json.dumps(report, indent=2, default=str))
    print(
        json.dumps(
            {
                k: report[k]
                for k in (
                    "n",
                    "emails_per_s_best",
                    "ms_per_email_best",
                    "pipeline_build_s",
                )
            },
            indent=2,
        )
    )
    for row in report["top_own"][:12]:
        print(
            f"{row['own_s']:8.3f}s own  {row['cumulative_s']:8.3f}s cum  {row['calls']:>8}  {row['function']}"
        )
    print(path)


if __name__ == "__main__":
    main()
