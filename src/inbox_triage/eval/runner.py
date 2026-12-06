"""The eval runner: triage a labelled set, judge the drafts, write a JSON report.

    uv run inbox-triage eval run --dataset data/eval/emails.jsonl --seed 13 \\
        --concurrency 8 --label full

Every run is parameterised (dataset, size, seed, concurrency, provider, model,
effort, ablation switches) and reproducible: a seeded sample, sorted by id, and
a JSON report in ``benchmarks/results/`` with the exact config, hardware and
versions. The README's results table is generated from those files
(``scripts/render_readme.py``), never typed by hand.

Two modes:

- ``full``: the whole graph (classify → route → retrieve → draft ⇄ critique),
  then the LLM judge on every draft.
- ``classify``: classifier + router only. Used for the public dataset, whose
  emails belong to a different (unknown) company, so drafting against our
  knowledge base would be meaningless.

Metric definitions live in ``eval/metrics.py`` and ``docs/evaluation.md``.
"""

from __future__ import annotations

import asyncio
import json
import random
import time
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

from inbox_triage.config import Settings
from inbox_triage.eval import metrics as M
from inbox_triage.eval.dataset import EvalEmail, load_dataset
from inbox_triage.eval.judge import JudgeVerdict, judge_draft
from inbox_triage.eval.meta import run_metadata
from inbox_triage.llm import CallMeter, LLMProvider, get_provider, metered
from inbox_triage.models import KBChunk, Route, TriageResult

RESULTS_DIR = Path("benchmarks/results")


class EvalConfig(BaseModel):
    dataset: str = "data/eval/emails.jsonl"
    label: str = "run"
    mode: Literal["full", "classify"] = "full"
    limit: int | None = None
    seed: int = 13
    concurrency: int = 3
    provider: str | None = None  # default: settings.provider
    model: str | None = None
    effort: str | None = None
    effort_overrides: str | None = None
    use_critic: bool = True
    use_retrieval: bool = True
    max_revisions: int | None = None
    judge: bool = True
    judge_model: str | None = None
    # Default: the run's provider; a heuristic run needs a real LLM judge.
    judge_provider: str | None = None
    judge_concurrency: int = 3
    kb_dir: str | None = None
    # Response cache: a re-run, or a variant that shares upstream calls with an
    # earlier run, costs no model calls. None = off.
    cache_dir: str | None = ".cache/llm"


def sample(rows: list[EvalEmail], limit: int | None, seed: int) -> list[EvalEmail]:
    """A seeded sample, returned in id order so runs line up record by record.

    The sample is a prefix of one seeded shuffle, so with the same seed a smaller
    ``--limit`` is always a subset of a larger one: an ablation on 15 emails
    scores exactly 15 of the emails in a 30-email run.
    """
    order = sorted(rows, key=lambda r: r.id)
    random.Random(seed).shuffle(order)
    chosen = order if limit is None else order[:limit]
    return sorted(chosen, key=lambda r: r.id)


def _settings_for(config: EvalConfig, base: Settings) -> Settings:
    updates: dict[str, Any] = {
        "use_critic": config.use_critic,
        "use_retrieval": config.use_retrieval,
        # Each run sees a fresh store: no feedback from earlier runs leaks in.
        "db_path": ":memory:",
        # One LLM call in flight per email in flight, so --concurrency is the
        # real limit (the provider's default gate is tuned for serving).
        "llm_max_concurrency": min(
            64, max(base.llm_max_concurrency, config.concurrency)
        ),
    }
    for key in ("model", "effort", "effort_overrides", "max_revisions", "kb_dir"):
        value = getattr(config, key)
        if value is not None:
            updates[key] = value
    if config.provider:
        updates["provider"] = config.provider
    updates["llm_cache_dir"] = config.cache_dir or ""
    # model_copy skips validation; re-validate so bad values still fail fast.
    return Settings.model_validate({**base.model_dump(), **updates})


# --------------------------------------------------------------------------- #
# Running
# --------------------------------------------------------------------------- #


async def _triage_all(pipeline, rows: list[EvalEmail], concurrency: int):
    gate = asyncio.Semaphore(concurrency)

    async def one(row: EvalEmail) -> TriageResult:
        async with gate:
            return await pipeline.triage(
                row.to_message(), history=row.history_messages()
            )

    return await asyncio.gather(*(one(r) for r in rows))


async def _classify_all(
    provider, settings: Settings, rows: list[EvalEmail], concurrency
):
    from inbox_triage.agents.classifier import classify
    from inbox_triage.agents.prompts import Organisation
    from inbox_triage.agents.router import route

    gate = asyncio.Semaphore(concurrency)

    async def one(row: EvalEmail) -> TriageResult:
        async with gate:
            start = time.perf_counter()
            with metered(CallMeter()) as meter:
                try:
                    c = await classify(
                        provider,
                        _cleaned_thread(row),
                        org=Organisation(
                            name=settings.company_name, signoff=settings.support_signoff
                        ),
                    )
                    r = route(c, min_confidence=settings.min_confidence)
                    status, error = (
                        ("spam" if r.route is Route.spam else "classified"),
                        "",
                    )
                except Exception as exc:  # recorded, not fatal
                    c, r, status, error = (
                        None,
                        None,
                        "error",
                        f"{type(exc).__name__}: {exc}",
                    )
            return TriageResult(
                email_id=row.id,
                classification=c,
                routing=r,
                status=status,
                error=error,
                latency_ms=(time.perf_counter() - start) * 1000,
                llm_calls=meter.n_calls,
                llm_cache_hits=meter.cache_hits,
                input_tokens=meter.input_tokens,
                output_tokens=meter.output_tokens,
            )

    return await asyncio.gather(*(one(r) for r in rows))


async def _judge_all(
    provider: LLMProvider,
    rows: list[EvalEmail],
    results: list[TriageResult],
    kb: dict[str, list[KBChunk]],
    *,
    model: str | None,
    concurrency: int,
) -> tuple[list[JudgeVerdict | None], CallMeter]:
    gate = asyncio.Semaphore(concurrency)
    meter = CallMeter()

    async def one(row: EvalEmail, result: TriageResult) -> JudgeVerdict | None:
        if result.draft is None or row.labels.category == "spam":
            return None
        reference = [c for d in row.gold_doc_ids for c in kb.get(d, [])]
        reference += [r.chunk for r in result.retrieved]
        thread = row.to_thread()
        thread.messages[-1].clean_body = _clean(thread.messages[-1].body)
        async with gate:
            try:
                return await judge_draft(
                    provider, thread, result.draft, reference, model=model
                )
            except Exception:  # a judge failure is reported as missing, not as a fail
                return None

    with metered(meter):
        verdicts = await asyncio.gather(
            *(one(r, x) for r, x in zip(rows, results, strict=True))
        )
    return list(verdicts), meter


def _cleaned_thread(row: EvalEmail):
    thread = row.to_thread()
    for message in thread.messages:
        message.clean_body = _clean(message.body)
    return thread


def _clean(body: str) -> str:
    try:
        from inbox_triage.ingest.clean import clean_body

        return clean_body(body)
    except Exception:
        return body


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #


def _label_block(gold: list, pred: list) -> dict:
    return {
        "accuracy": M.accuracy(gold, pred),
        "macro_f1": M.macro_f1(gold, pred),
        "per_class": M.per_class(gold, pred),
    }


def score(
    rows: list[EvalEmail],
    results: list[TriageResult],
    verdicts: list[JudgeVerdict | None] | None,
    *,
    mode: str,
    k: int,
    use_critic: bool = True,
) -> dict:
    ok = [
        (row, res) for row, res in zip(rows, results, strict=True) if res.classification
    ]
    errors = [res.email_id for res in results if res.classification is None]

    def pairs(attr: str) -> tuple[list, list]:
        gold = [getattr(row.labels, attr).value for row, _ in ok]
        pred = [getattr(res.classification, attr).value for _, res in ok]
        return gold, pred

    # Errors count as wrong: score over every email, an error predicts "error".
    def all_pairs(attr: str) -> tuple[list, list]:
        gold = [getattr(row.labels, attr).value for row in rows]
        pred = [
            getattr(res.classification, attr).value if res.classification else "error"
            for res in results
        ]
        return gold, pred

    out: dict[str, Any] = {"n": len(rows), "errors": len(errors), "error_ids": errors}
    for attr in ("category", "intent", "priority", "sentiment"):
        out[attr] = _label_block(*all_pairs(attr))
        out[attr]["confusion"] = (
            M.confusion(*all_pairs(attr)) if attr == "category" else None
        )

    gold_flags = [sorted(f.value for f in row.labels.flags) for row in rows]
    pred_flags = [
        sorted(f.value for f in res.classification.flags)
        if res.classification
        else ["error"]
        for res in results
    ]
    out["flags_exact_match"] = M.accuracy(
        [tuple(f) for f in gold_flags], [tuple(f) for f in pred_flags]
    )
    route_gold = [row.labels.route.value for row in rows]
    route_pred = [
        res.routing.route.value if res.routing else "error" for res in results
    ]
    out["routing"] = _label_block(route_gold, route_pred)
    out["routing"]["confusion"] = M.confusion(route_gold, route_pred)
    out["escalation"] = M.binary(
        [row.labels.escalate for row in rows],
        [bool(res.routing and res.routing.escalate) for res in results],
    )
    out["spam"] = M.binary(
        [row.labels.category.value == "spam" for row in rows],
        [bool(res.routing and res.routing.route is Route.spam) for res in results],
    )

    out["latency_ms"] = M.summary([res.latency_ms for res in results])
    out["llm_calls_per_email"] = M.summary([float(res.llm_calls) for res in results])
    out["llm_cache_hits"] = sum(res.llm_cache_hits for res in results)
    out["input_tokens_per_email"] = M.summary(
        [float(res.input_tokens) for res in results]
    )
    out["output_tokens_per_email"] = M.summary(
        [float(res.output_tokens) for res in results]
    )
    stages: dict[str, list[float]] = {}
    for res in results:
        for step in res.steps:
            stages.setdefault(step.step, []).append(step.latency_ms)
    out["stage_latency_ms"] = {name: M.summary(v) for name, v in sorted(stages.items())}
    out["status_counts"] = dict(sorted(_count(res.status for res in results).items()))

    if mode == "classify":
        return out

    # Retrieval: did the retrieved chunks cover a gold document?
    scored = [
        (row, res)
        for row, res in zip(rows, results, strict=True)
        if row.gold_doc_ids and res.retrieved
    ]
    out["retrieval"] = {
        "n": len(scored),
        f"hit_at_{k}": M.rate(
            [
                bool(
                    {c.chunk.doc_id for c in res.retrieved[:k]} & set(row.gold_doc_ids)
                )
                for row, res in scored
            ]
        ),
        f"gold_doc_recall_at_{k}": M.mean(
            [
                len({c.chunk.doc_id for c in res.retrieved[:k]} & set(row.gold_doc_ids))
                / len(set(row.gold_doc_ids))
                for row, res in scored
            ]
        ),
    }

    # Drafts: every non-spam email should get one.
    needs_reply = [
        (i, row, res)
        for i, (row, res) in enumerate(zip(rows, results, strict=True))
        if row.labels.category.value != "spam"
    ]
    drafted = [(i, row, res) for i, row, res in needs_reply if res.draft is not None]
    critic_ok = [
        bool(res.critic and res.critic.verdict.value == "approve")
        for _, _, res in drafted
    ]
    out["drafts"] = {
        "needs_reply": len(needs_reply),
        "drafted": len(drafted),
        "critic_approved_rate": M.rate(critic_ok),
        "first_draft_approved_rate": M.rate(
            [
                bool(
                    res.critic
                    and res.critic.verdict.value == "approve"
                    and res.critic_rounds <= 1
                )
                for _, _, res in drafted
            ]
        ),
        "mean_critic_rounds": M.mean(
            [float(res.critic_rounds) for _, _, res in drafted]
        ),
        "with_citations_rate": M.rate(
            [bool(res.draft and res.draft.citations) for _, _, res in drafted]
        ),
    }

    if verdicts is not None:
        judged: list[tuple[int, EvalEmail, TriageResult, JudgeVerdict]] = [
            (i, row, res, v)
            for i, row, res in needs_reply
            if (v := verdicts[i]) is not None
        ]
        out["judge"] = {
            "n": len(judged),
            "grounded_rate": M.rate([v.grounded for *_, v in judged]),
            "mean_groundedness": M.mean([float(v.groundedness) for *_, v in judged]),
            "policy_violation_rate": M.rate([v.policy_violation for *_, v in judged]),
            "addresses_request_rate": M.rate([v.addresses_request for *_, v in judged]),
            "tone_ok_rate": M.rate([v.tone_ok for *_, v in judged]),
            "pass_rate": M.rate([v.passed for *_, v in judged]),
        }

        # A draft "goes out" when nothing stops it: the critic approved it, or
        # (in the no-critic ablation) there is no critic to stop it, and the
        # route does not hand the email to a person.
        def goes_out(res: TriageResult) -> bool:
            if res.draft is None or (res.routing and res.routing.escalate):
                return False
            if not use_critic:
                return True
            return bool(res.critic and res.critic.verdict.value == "approve")

        sent = [(i, res) for i, _, res in needs_reply if goes_out(res)]
        out["judge"]["auto_send_rate"] = M.rate(
            [True] * len(sent) + [False] * (len(needs_reply) - len(sent))
        )
        # Of the drafts that would go out, how many does the judge fail?
        # This is what the critic exists to catch.
        out["judge"]["sent_but_failed_rate"] = M.rate(
            [verdicts[i] is not None and not verdicts[i].passed for i, _ in sent]  # type: ignore[union-attr]
        )

        # First-touch resolution: the draft goes out with no human edit AND the
        # judge passes it. Denominator: every email that needs a reply
        # (non-spam); a missing draft or judge verdict counts as not resolved.
        def first_touch(i: int, res: TriageResult) -> bool:
            v = verdicts[i]
            return bool(goes_out(res) and v is not None and v.passed)

        ftr = [first_touch(i, res) for i, _, res in needs_reply]
        answerable = [
            first_touch(i, res) for i, row, res in needs_reply if row.labels.answerable
        ]
        out["first_touch_resolution"] = {
            "rate": M.rate(ftr),
            "n": len(ftr),
            "rate_answerable_only": M.rate(answerable),
            "n_answerable": len(answerable),
        }
    return out


def _count(items) -> dict[str, int]:
    counts: dict[str, int] = {}
    for item in items:
        counts[item] = counts.get(item, 0) + 1
    return counts


def _per_email(rows, results, verdicts) -> list[dict]:
    out = []
    for i, (row, res) in enumerate(zip(rows, results, strict=True)):
        c, r = res.classification, res.routing
        v = verdicts[i] if verdicts else None
        out.append(
            {
                "id": row.id,
                "gold": row.labels.model_dump(mode="json"),
                "pred": c.model_dump(mode="json", exclude={"summary"}) if c else None,
                "route": r.route.value if r else None,
                "status": res.status,
                "error": res.error[:300],
                "retrieved": [x.chunk.chunk_id for x in res.retrieved],
                "gold_doc_ids": row.gold_doc_ids,
                "citations": [x.chunk_id for x in res.draft.citations]
                if res.draft
                else [],
                "critic": res.critic.verdict.value if res.critic else None,
                "critic_issues": [x.kind for x in res.critic.issues]
                if res.critic
                else [],
                "critic_rounds": res.critic_rounds,
                "judge": v.model_dump(exclude={"rationale"}) if v else None,
                "latency_ms": round(res.latency_ms, 1),
                "llm_calls": res.llm_calls,
                "llm_cache_hits": res.llm_cache_hits,
                "input_tokens": res.input_tokens,
                "output_tokens": res.output_tokens,
                "steps": [s.model_dump() for s in res.steps],
            }
        )
    return out


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #


async def run_eval(
    config: EvalConfig,
    *,
    settings: Settings | None = None,
    provider: LLMProvider | None = None,
    judge_provider: LLMProvider | None = None,
    out_dir: Path | str = RESULTS_DIR,
) -> dict:
    base = settings or Settings()
    settings = _settings_for(config, base)
    rows = sample(load_dataset(config.dataset), config.limit, config.seed)
    provider = provider or get_provider(settings)

    started = time.perf_counter()
    if config.mode == "classify":
        results = await _classify_all(provider, settings, rows, config.concurrency)
        retriever = None
    else:
        from inbox_triage.pipeline import build_pipeline

        pipeline = build_pipeline(settings, provider=provider)
        retriever = pipeline.retriever
        results = await _triage_all(pipeline, rows, config.concurrency)
    wall_s = time.perf_counter() - started

    verdicts = None
    judge_meter = None
    jp: LLMProvider | None = None
    if config.mode == "full" and config.judge:
        kb: dict[str, list[KBChunk]] = {}
        for chunk in getattr(retriever, "chunks", []) or []:
            kb.setdefault(chunk.doc_id, []).append(chunk)
        jp = judge_provider or get_provider(
            settings,
            name=config.judge_provider,
            model=config.judge_model or settings.judge_model,
        )
        verdicts, judge_meter = await _judge_all(
            jp,
            rows,
            list(results),
            kb,
            model=config.judge_model or settings.judge_model,
            concurrency=config.judge_concurrency,
        )

    report = {
        "kind": "eval",
        "config": config.model_dump(),
        "effective": {
            "provider": settings.provider,
            "model": settings.model,
            "effort": settings.effort,
            "effort_overrides": settings.effort_overrides,
            "judge_model": config.judge_model or settings.judge_model,
            "judge_provider": config.judge_provider or settings.provider,
            "embedder": settings.embedder,
            "retrieval_k": settings.retrieval_k,
            "max_revisions": settings.max_revisions,
            "llm_max_concurrency": settings.llm_max_concurrency,
        },
        "dataset": {
            "path": config.dataset,
            "n_total": len(load_dataset(config.dataset)),
            "n_run": len(rows),
        },
        "meta": run_metadata(),
        "throughput": {
            "wall_s": wall_s,
            "emails_per_min": 60 * len(rows) / wall_s if wall_s else float("nan"),
            "concurrency": config.concurrency,
        },
        "metrics": score(
            rows,
            list(results),
            verdicts,
            mode=config.mode,
            k=settings.retrieval_k,
            use_critic=settings.use_critic,
        ),
        "llm_cache": {
            "pipeline": provider.cache.stats() if provider.cache else None,
            "judge": jp.cache.stats() if jp is not None and jp.cache else None,
        },
        "judge_cost": {
            "calls": judge_meter.n_calls if judge_meter else 0,
            "input_tokens": judge_meter.input_tokens if judge_meter else 0,
            "output_tokens": judge_meter.output_tokens if judge_meter else 0,
        },
    }
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%S")
    path = out / f"eval-{config.label}-{stamp}.json"
    path.write_text(json.dumps(report, indent=2, default=str))
    (out / f"eval-{config.label}-{stamp}.emails.jsonl").write_text(
        "\n".join(
            json.dumps(e, default=str) for e in _per_email(rows, results, verdicts)
        )
        + "\n"
    )
    report["path"] = str(path)
    return report
