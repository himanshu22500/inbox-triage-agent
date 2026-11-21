"""Throughput and latency under concurrent load.

    uv run inbox-triage eval throughput --provider heuristic --limit 300 \\
        --concurrency 1,4,16,64 --repeats 3
    uv run inbox-triage eval throughput --provider claude-code --limit 24 \\
        --concurrency 1,4,8

For each concurrency level the whole pipeline (classify → route → retrieve →
draft ⇄ critique) runs over the same seeded sample; we record wall time,
emails/minute, per-email latency percentiles, per-stage latency and LLM calls.
The ``heuristic`` provider makes no LLM calls, so it measures the service's own
overhead (graph, retrieval, validation); ``claude-code`` measures the real
end-to-end system, where model latency dominates.
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

from inbox_triage.config import Settings, with_kb_profile
from inbox_triage.eval import metrics as M
from inbox_triage.eval.dataset import load_dataset
from inbox_triage.eval.meta import run_metadata
from inbox_triage.eval.runner import RESULTS_DIR, sample


async def _one_level(pipeline, rows, concurrency: int) -> dict:
    gate = asyncio.Semaphore(concurrency)

    async def one(row):
        async with gate:
            return await pipeline.triage(
                row.to_message(), history=row.history_messages()
            )

    start = time.perf_counter()
    results = await asyncio.gather(*(one(r) for r in rows))
    wall = time.perf_counter() - start
    stages: dict[str, list[float]] = {}
    for res in results:
        for step in res.steps:
            stages.setdefault(step.step, []).append(step.latency_ms)
    return {
        "concurrency": concurrency,
        "n": len(rows),
        "wall_s": wall,
        "emails_per_min": 60 * len(rows) / wall if wall else float("nan"),
        "latency_ms": M.summary([r.latency_ms for r in results]),
        "stage_latency_ms": {k: M.summary(v) for k, v in sorted(stages.items())},
        "llm_calls_per_email": M.mean([float(r.llm_calls) for r in results]),
        "errors": sum(r.status == "error" for r in results),
    }


async def run_throughput(
    *,
    dataset: str,
    limit: int | None,
    seed: int,
    levels: list[int],
    repeats: int,
    provider: str | None,
    label: str,
    settings: Settings | None = None,
    out_dir: Path | str = RESULTS_DIR,
) -> dict:
    from inbox_triage.pipeline import build_pipeline

    base = settings or Settings()
    updates = {"db_path": ":memory:", "otel_exporter": "none"}
    if provider:
        updates["provider"] = provider
    settings = with_kb_profile(
        Settings.model_validate({**base.model_dump(), **updates})
    )
    # LLM fan-out must not cap the sweep below the level being measured.
    settings = settings.model_copy(
        update={"llm_max_concurrency": max(settings.llm_max_concurrency, max(levels))}
    )
    rows = sample(load_dataset(dataset), limit, seed)
    runs = []
    for level in levels:
        for rep in range(repeats):
            pipeline = build_pipeline(settings)  # fresh per run: no warm state
            result = await _one_level(pipeline, rows, level)
            result["repeat"] = rep
            runs.append(result)
    report = {
        "kind": "throughput",
        "label": label,
        "config": {
            "dataset": dataset,
            "limit": limit,
            "seed": seed,
            "levels": levels,
            "repeats": repeats,
            "provider": settings.provider,
            "model": settings.model if settings.provider != "heuristic" else None,
        },
        "meta": run_metadata(),
        "runs": runs,
        "best_by_level": {
            str(level): max(
                (r for r in runs if r["concurrency"] == level),
                key=lambda r: r["emails_per_min"],
            )["emails_per_min"]
            for level in levels
        },
    }
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"throughput-{label}-{time.strftime('%Y%m%dT%H%M%S')}.json"
    path.write_text(json.dumps(report, indent=2, default=str))
    report["path"] = str(path)
    return report
