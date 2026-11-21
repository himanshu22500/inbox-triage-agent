# Benchmarks and evaluation results

Every number in the top-level README is generated from a JSON file in
`benchmarks/results/` by `scripts/render_readme.py`. Each file records the exact
command, configuration (dataset, sample size, seed, concurrency, provider,
model, effort, ablation switches), hardware, library versions and git commit.

| Script | What it measures | Output |
|---|---|---|
| `inbox-triage eval run` | Labels, routing, retrieval, drafts (LLM-as-judge), first-touch resolution, latency, LLM calls and tokens per email | `eval-<label>-<ts>.json` + per-email `*.emails.jsonl` |
| `inbox-triage eval throughput` | Emails/minute and per-stage latency at several concurrency levels | `throughput-<label>-<ts>.json` |
| `inbox-triage eval retrieval` | hit@k, recall@k, MRR@10 for BM25, dense and hybrid retrieval | `retrieval-<ts>.json` |
| `benchmarks/profile_pipeline.py` | CPU profile of the service's own overhead (no LLM) | `profile-<label>-<ts>.json` |

Reproduce a run by re-running the `meta.command` stored in its result file on
the same commit. LLM outputs are not bit-for-bit deterministic, so expect small
run-to-run variation in model-dependent metrics; samples, ordering and retries
are seeded.

Per-email files contain ids, gold and predicted labels, verdicts and timings,
never email text.
