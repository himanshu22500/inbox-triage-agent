"""The eval runner and CLI end to end, offline: heuristic pipeline, scripted judge."""

from __future__ import annotations

import json

from typer.testing import CliRunner

from inbox_triage.config import Settings
from inbox_triage.eval.runner import EvalConfig, run_eval, sample
from inbox_triage.eval.throughput import run_throughput
from inbox_triage.llm.scripted import ScriptedProvider

DATASET = "data/eval/emails.jsonl"

VERDICT = {
    "grounded": True,
    "groundedness": 5,
    "unsupported_claims": [],
    "policy_violation": False,
    "addresses_request": True,
    "tone_ok": True,
    "rationale": "ok",
}


def _settings() -> Settings:
    return Settings(provider="heuristic", otel_exporter="none", db_path=":memory:")


def test_sample_is_seeded_and_sorted():
    from inbox_triage.eval.dataset import load_dataset

    rows = load_dataset(DATASET)
    a = sample(rows, 10, seed=13)
    b = sample(rows, 10, seed=13)
    c = sample(rows, 10, seed=14)
    assert [r.id for r in a] == [r.id for r in b]
    assert [r.id for r in a] != [r.id for r in c]
    assert [r.id for r in a] == sorted(r.id for r in a)


async def test_full_run_writes_report_without_email_text(tmp_path):
    judge = ScriptedProvider({"judge": VERDICT})
    report = await run_eval(
        EvalConfig(dataset=DATASET, label="t", limit=12, concurrency=4),
        settings=_settings(),
        judge_provider=judge,
        out_dir=tmp_path,
    )
    m = report["metrics"]
    assert m["n"] == 12 and m["errors"] == 0
    assert 0.0 <= m["category"]["accuracy"] <= 1.0
    assert m["llm_calls_per_email"]["mean"] == 0  # heuristic: no LLM calls
    assert m["judge"]["grounded_rate"] == 1.0
    assert 0.0 <= m["first_touch_resolution"]["rate"] <= 1.0
    assert report["meta"]["hardware"]["cpu_count"]
    assert report["effective"]["provider"] == "heuristic"

    files = sorted(p.name for p in tmp_path.iterdir())
    assert len(files) == 2 and files[0].startswith("eval-t-")
    per_email = (tmp_path / files[0]).read_text()
    summary = (tmp_path / files[1]).read_text()
    # Reports carry ids, labels and timings, never email bodies or addresses.
    from inbox_triage.eval.dataset import load_dataset

    row = next(r for r in load_dataset(DATASET) if r.id == "e001")
    for text in (per_email, summary):
        assert row.body[:40] not in text
        assert "@example." not in text


async def test_no_critic_ablation_sends_every_unescalated_draft(tmp_path):
    judge = ScriptedProvider({"judge": {**VERDICT, "grounded": False}})
    report = await run_eval(
        EvalConfig(dataset=DATASET, label="nc", limit=12, use_critic=False),
        settings=_settings(),
        judge_provider=judge,
        out_dir=tmp_path,
    )
    j = report["metrics"]["judge"]
    assert j["auto_send_rate"] > 0
    assert j["sent_but_failed_rate"] == 1.0  # every sent draft failed the judge
    assert report["metrics"]["first_touch_resolution"]["rate"] == 0.0


async def test_classify_mode_on_public_set(tmp_path):
    report = await run_eval(
        EvalConfig(
            dataset="data/public/bitext_sample.jsonl",
            label="pub",
            mode="classify",
            limit=20,
        ),
        settings=_settings(),
        out_dir=tmp_path,
    )
    m = report["metrics"]
    assert m["n"] == 20 and "judge" not in m and "drafts" not in m
    assert 0.0 <= m["routing"]["accuracy"] <= 1.0


async def test_throughput_sweep(tmp_path):
    report = await run_throughput(
        dataset=DATASET,
        limit=8,
        seed=13,
        levels=[1, 4],
        repeats=1,
        provider="heuristic",
        label="tp",
        settings=_settings(),
        out_dir=tmp_path,
    )
    assert {r["concurrency"] for r in report["runs"]} == {1, 4}
    assert all(r["emails_per_min"] > 0 for r in report["runs"])


def test_cli_eval_run(tmp_path, monkeypatch):
    from inbox_triage.cli import app

    monkeypatch.setenv("INBOX_TRIAGE_PROVIDER", "heuristic")
    result = CliRunner().invoke(
        app,
        [
            "eval",
            "run",
            "--label",
            "cli",
            "--limit",
            "5",
            "--no-judge",
            "--out-dir",
            str(tmp_path),
        ],
    )
    assert result.exit_code == 0, result.output
    summary = json.loads(result.stdout)
    assert summary["n"] == 5 and summary["errors"] == 0


def test_smaller_limit_is_a_subset_of_a_larger_one():
    from inbox_triage.eval.dataset import load_dataset

    rows = load_dataset(DATASET)
    small = {r.id for r in sample(rows, 15, seed=13)}
    large = {r.id for r in sample(rows, 30, seed=13)}
    assert len(small) == 15 and small <= large
