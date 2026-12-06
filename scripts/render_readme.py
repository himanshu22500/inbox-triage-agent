"""Regenerate the README's results section from ``benchmarks/results/*.json``.

    uv run python scripts/render_readme.py          # rewrite README.md in place
    uv run python scripts/render_readme.py --check  # exit 1 if README is stale

Only the text between ``<!-- results:start -->`` and ``<!-- results:end -->`` is
replaced. For each run label the newest result file wins. Every table row names
the command, dataset and hardware that produced it; nothing is typed by hand.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarks" / "results"
README = ROOT / "README.md"
START, END = "<!-- results:start -->", "<!-- results:end -->"

# Which eval labels appear where (labels are chosen when a run is launched).
HEADLINE = ["full", "public-classify"]
# The ablations run on a 15-email subset; "full-15" is the full graph on the
# same 15 emails (seeded samples nest, see eval.runner.sample).
ABLATIONS = ["full-15", "no-critic", "no-retrieval", "heuristic"]


def _latest(kind: str) -> dict[str, dict]:
    out: dict[str, tuple[str, dict]] = {}
    for path in sorted(RESULTS.glob(f"{kind}-*.json")):
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        label = data.get("config", {}).get("label") or data.get("label") or path.stem
        stamp = data.get("meta", {}).get("timestamp", "")
        if label not in out or stamp >= out[label][0]:
            data["_file"] = path.relative_to(ROOT).as_posix()
            out[label] = (stamp, data)
    return {label: d for label, (_, d) in out.items()}


def macro_f1(block: dict) -> float | None:
    """Macro-F1 over the classes present in gold, from the per-class table.

    Computed here rather than read from the file so that every row uses the
    same definition (eval/metrics.py), including files written before it.
    """
    per = block.get("per_class") or {}
    f1s = [v["f1"] for v in per.values() if v.get("support")]
    return sum(f1s) / len(f1s) if f1s else block.get("macro_f1")


def n_emails(d: dict) -> str:
    ds = d.get("dataset", {})
    return f"{ds.get('n_run', '?')} of {ds.get('n_total', '?')}"


def pct(x) -> str:
    return "—" if x is None or x != x else f"{100 * x:.1f}%"


def num(x, digits=2) -> str:
    return "—" if x is None or x != x else f"{x:.{digits}f}"


def secs(ms) -> str:
    return "—" if ms is None or ms != ms else f"{ms / 1000:.1f} s"


def dur(ms) -> str:
    if ms is None or ms != ms:
        return "—"
    return f"{ms:.1f} ms" if ms < 1000 else secs(ms)


def hw(meta: dict) -> str:
    h = meta.get("hardware", {})
    return f"{h.get('cpu', '?')}, {h.get('ram_gb', '?')} GB"


def _dataset(d: dict) -> str:
    ds = d.get("dataset", {})
    return (
        f"`{ds.get('path', '?')}` ({ds.get('n_run', '?')} of {ds.get('n_total', '?')})"
    )


def _model(d: dict) -> str:
    e = d.get("effective", {})
    if e.get("provider") == "heuristic":
        return "heuristic (no LLM)"
    eff = e.get("effort") or ""
    over = e.get("effort_overrides") or ""
    return f"{e.get('model')} (effort {eff}{', ' + over if over else ''})"


def headline(evals: dict[str, dict]) -> list[str]:
    lines = [
        "### Headline results",
        "",
        "| Run | Emails | Category acc / macro-F1 | Intent acc | Routing acc | Escalation P / R | Grounded (judge) | First-touch resolution | p50 latency | LLM calls / email |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    rows = [label for label in HEADLINE if label in evals]
    for label in rows:
        d = evals[label]
        m = d["metrics"]
        j = m.get("judge", {})
        f = m.get("first_touch_resolution", {})
        esc = m["escalation"]
        lines.append(
            f"| `{label}` | {n_emails(d)} | {pct(m['category']['accuracy'])} / {num(macro_f1(m['category']))} "
            f"| {pct(m['intent']['accuracy'])} | {pct(m['routing']['accuracy'])} "
            f"| {_esc(esc)} "
            f"| {pct(j.get('grounded_rate'))} | {pct(f.get('rate'))} "
            f"| {secs(m['latency_ms']['p50'])} | {num(m['llm_calls_per_email']['mean'], 1)} |"
        )
    lines += ["", *_provenance(evals, rows)]
    return lines


def _esc(esc: dict) -> str:
    # A set with no gold escalations (the public one) has no meaningful P / R.
    if not esc.get("positives"):
        return "n/a"
    return f"{pct(esc['precision'])} / {pct(esc['recall'])}"


def _cache(d: dict) -> str:
    c = d.get("llm_cache") or {}
    hits = sum((c.get(k) or {}).get("hits", 0) for k in ("pipeline", "judge"))
    misses = sum((c.get(k) or {}).get("misses", 0) for k in ("pipeline", "judge"))
    if not hits and not misses:
        return ""
    return f" · LLM calls: {misses} made, {hits} from cache"


def _provenance(evals: dict[str, dict], labels: list[str]) -> list[str]:
    out = ["<sub>How each row was produced:</sub>", ""]
    for label in labels:
        d = evals[label]
        out.append(
            f"- `{label}`: `{d['meta'].get('command', '?')}` · dataset {_dataset(d)} · "
            f"seed {d['config'].get('seed')} · {_model(d)} · concurrency "
            f"{d['config'].get('concurrency')}{_cache(d)} · {hw(d['meta'])} · commit "
            f"`{d['meta'].get('git_commit', '?')}` · [{Path(d['_file']).name}]({d['_file']})"
        )
    return out


def ablations(evals: dict[str, dict]) -> list[str]:
    rows = [label for label in ABLATIONS if label in evals]
    if len(rows) < 2:
        return []
    lines = [
        "### Ablation: what each agent adds",
        "",
        "Same emails, same seed; one component removed per row. Upstream calls these",
        "variants share with `full-15` (classification, and the first draft for",
        "`no-critic`) come from the response cache, so each row differs only in the",
        "component removed; latency is therefore not compared here.",
        "",
        "| Run | Emails | Grounded (judge) | Judge pass | Policy violations | Auto-sent | Sent but failed judge | First-touch resolution | Category acc | LLM calls / email |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for label in rows:
        d = evals[label]
        m = d["metrics"]
        j = m.get("judge", {})
        f = m.get("first_touch_resolution", {})
        lines.append(
            f"| `{label}` | {n_emails(d)} | {pct(j.get('grounded_rate'))} | {pct(j.get('pass_rate'))} "
            f"| {pct(j.get('policy_violation_rate'))} | {pct(j.get('auto_send_rate'))} "
            f"| {pct(j.get('sent_but_failed_rate'))} | {pct(f.get('rate'))} "
            f"| {pct(m['category']['accuracy'])} "
            f"| {num(m['llm_calls_per_email']['mean'], 1)} |"
        )
    lines += ["", *_provenance(evals, rows)]
    return lines


def stages(evals: dict[str, dict]) -> list[str]:
    d = evals.get("full")
    if not d or not d["metrics"].get("stage_latency_ms"):
        return []
    lines = [
        "### Per-stage latency (`full` run)",
        "",
        "| Stage | mean | p50 | p95 | runs |",
        "|---|---|---|---|---|",
    ]
    order = [
        "classify",
        "route",
        "retrieve",
        "draft",
        "critique",
        "escalate",
        "finalize",
    ]
    stage_ms = d["metrics"]["stage_latency_ms"]
    for name in sorted(stage_ms, key=lambda n: order.index(n) if n in order else 99):
        s = stage_ms[name]
        lines.append(
            f"| {name} | {dur(s['mean'])} | {dur(s['p50'])} | {dur(s['p95'])} | {s['n']} |"
        )
    t = d["throughput"]
    lines += [
        "",
        f"End to end: {num(t['emails_per_min'], 1)} emails/min at concurrency "
        f"{t['concurrency']} ({num(t['wall_s'], 0)} s wall for {d['dataset']['n_run']} emails).",
    ]
    hits = ((d.get("llm_cache") or {}).get("pipeline") or {}).get("hits", 0)
    if hits:
        lines += [
            "",
            f"<sub>{hits} pipeline calls in this run were answered from the response "
            "cache (written by a smaller run on a subset of the same emails), so a "
            "few emails show near-zero latency; the figures above include them and "
            "slightly understate fresh-call latency.</sub>",
        ]
    return lines


def throughput(runs: dict[str, dict]) -> list[str]:
    if not runs:
        return []
    lines = [
        "### Throughput under concurrent load",
        "",
        "| Run | Concurrency | Emails / min | p50 latency | p95 latency | LLM calls / email |",
        "|---|---|---|---|---|---|",
    ]
    for label, d in sorted(runs.items()):
        best: dict[int, dict] = {}
        for r in d["runs"]:
            c = r["concurrency"]
            if c not in best or r["emails_per_min"] > best[c]["emails_per_min"]:
                best[c] = r
        for c in sorted(best):
            r = best[c]
            lat = r["latency_ms"]
            p50 = f"{lat['p50']:.1f} ms" if lat["p50"] < 1000 else secs(lat["p50"])
            p95 = f"{lat['p95']:.1f} ms" if lat["p95"] < 1000 else secs(lat["p95"])
            lines.append(
                f"| `{label}` | {c} | {num(r['emails_per_min'], 1)} | {p50} | {p95} "
                f"| {num(r['llm_calls_per_email'], 1)} |"
            )
    lines += ["", "<sub>How each run was produced:</sub>", ""]
    for label, d in sorted(runs.items()):
        cfg = d["config"]
        lines.append(
            f"- `{label}`: `{d['meta'].get('command', '?')}` · `{cfg['dataset']}` "
            f"({cfg.get('limit') or 'all'} emails, seed {cfg['seed']}, best of "
            f"{cfg['repeats']}) · {cfg['provider']} · {hw(d['meta'])} · commit "
            f"`{d['meta'].get('git_commit', '?')}` · [{Path(d['_file']).name}]({d['_file']})"
        )
    return lines


def retrieval(
    files: dict[str, dict], evals: dict[str, dict] | None = None
) -> list[str]:
    if not files:
        return []
    d = max(
        files.values(),
        key=lambda x: x.get("meta", {}).get("timestamp", "") or x.get("_file"),
    )
    ks = d.get("ks", [1, 3, 5])
    mrr = f"mrr@{d.get('mrr_depth', 10)}"
    lines = [
        "### Retrieval quality",
        "",
        "| Retriever | "
        + " | ".join(f"hit@{k}" for k in ks)
        + f" | recall@{ks[-1]} | MRR@{d.get('mrr_depth', 10)} |",
        "|---|" + "---|" * (len(ks) + 2),
    ]
    for name, entry in d.get("retrievers", {}).items():
        metrics = entry.get("metrics") or entry
        if entry.get("skipped"):
            continue
        cells = [pct(metrics.get(f"hit@{k}")) for k in ks]
        lines.append(
            f"| {name} | "
            + " | ".join(cells)
            + f" | {pct(metrics.get(f'recall@{ks[-1]}'))} | {num(metrics.get(mrr), 3)} |"
        )
    meta = d.get("meta", d.get("metadata", {}))
    full = (evals or {}).get("full")
    r = (full or {}).get("metrics", {}).get("retrieval") or {}
    hit = next((v for k, v in r.items() if k.startswith("hit_at_")), None)
    if hit is not None:
        k = next(k for k in r if k.startswith("hit_at_")).removeprefix("hit_at_")
        lines += [
            "",
            "These retrievers are queried with the cleaned email body alone. Inside the",
            "pipeline the query adds the classifier's summary and label terms: on the",
            f"`full` run, hit@{k} was {pct(hit)} over {r.get('n')} emails with gold documents.",
            "Dense-only beating the hybrid fusion here is discussed in",
            "[`docs/decisions.md`](docs/decisions.md).",
        ]
    lines += [
        "",
        f"<sub>`{meta.get('command', 'uv run inbox-triage eval retrieval')}` · "
        f"{d.get('n_scored', '?')} emails with gold documents · "
        f"[{Path(d['_file']).name}]({d['_file']})</sub>",
    ]
    return lines


def profiles(files: dict[str, dict]) -> list[str]:
    before, after = files.get("before"), files.get("after")
    if not (before and after):
        return []
    return [
        "### Optimisation: non-LLM overhead before and after",
        "",
        "Profiling the non-LLM path showed pydantic rebuilding each output type's JSON",
        "schema on every structured call; caching it per type removed that cost.",
        "",
        "| | commit | ms / email (no LLM, best of repeats) | emails / s |",
        "|---|---|---|---|",
        f"| before | `{before['meta'].get('git_commit')}` | {num(before['ms_per_email_best'])} | {num(before['emails_per_s_best'], 1)} |",
        f"| after | `{after['meta'].get('git_commit')}` | {num(after['ms_per_email_best'])} | {num(after['emails_per_s_best'], 1)} |",
        f"| change | | {100 * (after['ms_per_email_best'] / before['ms_per_email_best'] - 1):+.0f}% | {100 * (after['emails_per_s_best'] / before['emails_per_s_best'] - 1):+.0f}% |",
        "",
        f"<sub>`{after['meta'].get('command')}` · {after['n']} emails · {hw(after['meta'])} · "
        f"[before]({before['_file']}) / [after]({after['_file']})</sub>",
    ]


def render() -> str:
    evals = _latest("eval")
    parts: list[list[str]] = [
        headline(evals),
        ablations(evals),
        stages(evals),
        throughput(_latest("throughput")),
        retrieval(_latest("retrieval"), evals),
        profiles(_latest("profile")),
    ]
    body = "\n\n".join("\n".join(p) for p in parts if p)
    return f"{START}\n<!-- Generated by scripts/render_readme.py from benchmarks/results/. Do not edit. -->\n\n{body}\n\n{END}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    text = README.read_text()
    if START not in text or END not in text:
        print("README has no results markers", file=sys.stderr)
        return 1
    before, rest = text.split(START, 1)
    _, after = rest.split(END, 1)
    new = before + render() + after
    if args.check:
        return 0 if new == text else 1
    README.write_text(new)
    print("README results section regenerated")
    return 0


if __name__ == "__main__":
    sys.exit(main())
