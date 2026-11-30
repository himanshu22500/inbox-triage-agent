"""Command line: ingest mail, run the queue, serve the API, run evals.

    inbox-triage ingest data/samples/inbox.mbox
    inbox-triage triage --all              # enqueue + process with the durable queue
    inbox-triage serve                     # API + review UI + queue worker
    inbox-triage eval run --label full     # labelled eval -> benchmarks/results/

Settings come from the environment / ``.env`` (``INBOX_TRIAGE_*``); see
``.env.example``. Heavy modules are imported inside commands so ``--help`` stays
fast and a missing optional extra only affects the command that needs it.
"""

from __future__ import annotations

import asyncio
import ipaddress
import json
import logging
import signal
import sys
from pathlib import Path
from typing import Annotated

import typer
from pydantic import ValidationError
from rich.console import Console
from rich.table import Table

from inbox_triage.config import Settings, with_kb_profile
from inbox_triage.logs import configure_logging

app = typer.Typer(no_args_is_help=True, add_completion=False, help=__doc__)
queue_app = typer.Typer(no_args_is_help=True, help="Inspect the durable work queue.")
eval_app = typer.Typer(no_args_is_help=True, help="Evaluation and benchmarks.")
kb_app = typer.Typer(no_args_is_help=True, help="Inspect the knowledge base.")
app.add_typer(queue_app, name="queue")
app.add_typer(eval_app, name="eval")
app.add_typer(kb_app, name="kb")

console = Console(stderr=True)
log = logging.getLogger("inbox_triage.cli")


def _settings(**overrides) -> Settings:
    try:
        settings = Settings(**{k: v for k, v in overrides.items() if v is not None})
    except ValidationError as exc:
        console.print(f"[red]Invalid configuration:[/red]\n{exc}")
        raise typer.Exit(2) from exc
    configure_logging(settings)
    return with_kb_profile(settings)


def _store(settings: Settings):
    from inbox_triage.store import Store

    return Store(settings.db_path)


def _queue(settings: Settings):
    from inbox_triage.queue import JobQueue

    return JobQueue.from_settings(settings)


def _pipeline(settings: Settings, store=None):
    from inbox_triage.observability import setup_tracing
    from inbox_triage.pipeline import build_pipeline

    setup_tracing(settings)
    return build_pipeline(settings, store=store)


# --------------------------------------------------------------------------- #
# Mail in
# --------------------------------------------------------------------------- #


@app.command()
def ingest(
    path: Annotated[Path, typer.Argument(help=".eml file, .mbox file, or a directory")],
) -> None:
    """Load mail from files into the store, rebuilding threads."""
    from inbox_triage.ingest import build_threads, load_path

    settings = _settings()
    messages = load_path(path)
    threads = build_threads(messages)
    flat = [m for t in threads for m in t.messages]
    written = _store(settings).add_emails(flat, source=f"file:{path.name}")
    console.print(f"Ingested {written} messages in {len(threads)} threads from {path}")


@app.command("ingest-imap")
def ingest_imap(
    limit: int = typer.Option(50, help="Newest N messages"),
    unseen: bool = typer.Option(False, help="Only unseen messages"),
) -> None:
    """Fetch mail over IMAP (read-only; credentials from INBOX_TRIAGE_IMAP_*)."""
    from inbox_triage.ingest import ImapSource, build_threads

    settings = _settings()
    try:
        source = ImapSource.from_settings(settings)
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(2) from exc
    messages = source.fetch(limit=limit, unseen_only=unseen)
    threads = build_threads(messages)
    written = _store(settings).add_emails(
        [m for t in threads for m in t.messages], source="imap"
    )
    console.print(f"Fetched {written} messages in {len(threads)} threads")


# --------------------------------------------------------------------------- #
# Triage through the durable queue
# --------------------------------------------------------------------------- #


@app.command()
def triage(
    email_id: Annotated[str | None, typer.Argument(help="One email id")] = None,
    all_new: bool = typer.Option(False, "--all", help="Every untriaged email"),
    concurrency: int = typer.Option(0, help="Worker slots (default: settings)"),
    force: bool = typer.Option(False, help="Re-triage even if already done"),
) -> None:
    """Enqueue triage jobs and process them until the queue is empty."""
    from inbox_triage.queue import Worker, triage_handler

    settings = _settings()
    store = _store(settings)
    queue = _queue(settings)
    if email_id:
        ids = [email_id]
    elif all_new:
        ids = [s.id for s in store.list_emails(status="new", limit=100_000)]
    else:
        console.print("Give an email id or --all")
        raise typer.Exit(2)
    for i in ids:
        queue.enqueue_triage(i, force=force)
    pipeline = _pipeline(settings, store)
    worker = Worker(
        queue,
        triage_handler(store, pipeline),
        concurrency=concurrency or settings.worker_concurrency,
    )
    asyncio.run(worker.run_until_empty())
    console.print(
        f"Processed {worker.processed} jobs, {worker.failed} failed attempts. "
        f"Queue: {queue.stats()}"
    )
    _print_inbox(store)


def _print_inbox(store, limit: int = 30) -> None:
    table = Table(title="Inbox")
    for col in ("id", "status", "route", "category", "priority", "subject"):
        table.add_column(col)
    for s in store.list_emails(limit=limit):
        table.add_row(s.id, s.status, s.route, s.category, s.priority, s.subject[:50])
    Console().print(table)


@app.command()
def inbox(limit: int = 30) -> None:
    """List stored emails and their triage status."""
    _print_inbox(_store(_settings()), limit)


@app.command()
def worker() -> None:
    """Run the queue worker until SIGTERM / Ctrl-C (drains in-flight jobs)."""
    from inbox_triage.queue import Worker, triage_handler

    settings = _settings()
    store = _store(settings)
    pipeline = _pipeline(settings, store)
    w = Worker(
        _queue(settings),
        triage_handler(store, pipeline),
        concurrency=settings.worker_concurrency,
    )

    async def main() -> None:
        stop = asyncio.Event()
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            loop.add_signal_handler(sig, stop.set)
        await w.start()
        await stop.wait()
        log.info("shutdown requested; draining")
        await w.stop(timeout=settings.llm_timeout_s)

    asyncio.run(main())


@app.command()
def serve(
    host: str | None = typer.Option(None, help="Bind address (default: settings)"),
    port: int | None = typer.Option(None),
    with_worker: bool = typer.Option(True, help="Run the queue worker in-process"),
) -> None:
    """Serve the REST API and the review UI."""
    import uvicorn

    from inbox_triage.queue import Worker, triage_handler
    from inbox_triage.service.app import create_app

    settings = _settings(host=host, port=port)
    if not settings.api_key_list and not _is_loopback(settings.host):
        console.print(
            "[red]Refusing to listen on a non-loopback address without API keys.[/red] "
            "Set INBOX_TRIAGE_API_KEYS."
        )
        raise typer.Exit(2)
    if not settings.api_key_list:
        log.warning("API-key auth is OFF (no INBOX_TRIAGE_API_KEYS); loopback only")
    store = _store(settings)
    pipeline = _pipeline(settings, store)
    queue = _queue(settings)
    worker = (
        Worker(
            queue,
            triage_handler(store, pipeline),
            concurrency=settings.worker_concurrency,
        )
        if with_worker
        else None
    )
    api = create_app(store, pipeline, settings, queue=queue, worker=worker)
    uvicorn.run(
        api,
        host=settings.host,
        port=settings.port,
        log_config=None,  # keep our redacting JSON logger
        timeout_graceful_shutdown=int(settings.llm_timeout_s) + 15,
    )


def _is_loopback(host: str) -> bool:
    if host in ("localhost", ""):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


# --------------------------------------------------------------------------- #
# Operators
# --------------------------------------------------------------------------- #


@queue_app.command("stats")
def queue_stats() -> None:
    """Job counts by status."""
    print(json.dumps(_queue(_settings()).stats()))


@queue_app.command("dead-letters")
def queue_dead(limit: int = 50) -> None:
    """Jobs that exhausted their retries."""
    for job in _queue(_settings()).dead_letters(limit):
        print(job.model_dump_json())


@queue_app.command("requeue")
def queue_requeue(job_id: int) -> None:
    """Give a dead job a fresh set of attempts."""
    print(_queue(_settings()).requeue(job_id).model_dump_json())


@app.command()
def audit(email_id: str) -> None:
    """The audit trail of one email: every agent decision and human review."""
    for entry in _store(_settings()).audit_log(email_id):
        print(entry.model_dump_json())


@kb_app.command("stats")
def kb_stats() -> None:
    """Chunks and documents in the knowledge base."""
    from inbox_triage.rag import build_retriever

    settings = _settings()
    retriever = build_retriever(settings)
    docs = {c.doc_id for c in retriever.chunks}
    print(
        json.dumps(
            {
                "kb_dir": settings.kb_dir,
                "chunks": len(retriever),
                "documents": len(docs),
            }
        )
    )


@kb_app.command("search")
def kb_search(query: str, k: int = 5) -> None:
    """Search the knowledge base (hybrid BM25 + dense)."""
    from inbox_triage.rag import build_retriever

    for hit in build_retriever(_settings()).search(query, k=k):
        print(f"{hit.score:.4f}  {hit.chunk.chunk_id:32}  {hit.chunk.title}")


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #


@eval_app.command("run")
def eval_run(
    dataset: str = typer.Option("data/eval/emails.jsonl"),
    label: str = typer.Option("run", help="Name for the result file"),
    mode: str = typer.Option("full", help="full | classify"),
    limit: int | None = typer.Option(None, help="Seeded sample size"),
    seed: int = typer.Option(13),
    concurrency: int = typer.Option(3, help="Emails in flight"),
    provider: str | None = typer.Option(
        None, help="claude-code | anthropic | heuristic"
    ),
    model: str | None = typer.Option(None),
    effort: str | None = typer.Option(None),
    effort_overrides: str | None = typer.Option(None, help='e.g. "classify=low"'),
    critic: bool = typer.Option(True, help="--no-critic for the ablation"),
    retrieval: bool = typer.Option(True, help="--no-retrieval for the ablation"),
    max_revisions: int | None = typer.Option(None, help="Critic revision rounds"),
    judge: bool = typer.Option(True, help="--no-judge to skip LLM-as-judge"),
    judge_model: str | None = typer.Option(None),
    judge_provider: str | None = typer.Option(
        None, help="Default: --provider. Use claude-code to judge a heuristic run."
    ),
    judge_concurrency: int = typer.Option(3),
    cache_dir: str = typer.Option(
        ".cache/llm", help="LLM response cache; a re-run costs no calls"
    ),
    cache: bool = typer.Option(True, help="--no-cache to call the model every time"),
    out_dir: str = typer.Option("benchmarks/results"),
) -> None:
    """Run the labelled eval and write benchmarks/results/eval-<label>-<ts>.json."""
    from inbox_triage.eval.runner import EvalConfig, run_eval

    settings = _settings()
    if provider or settings.provider != "heuristic":
        from inbox_triage.observability import setup_tracing

        setup_tracing(settings)
    config = EvalConfig(
        dataset=dataset,
        label=label,
        mode=mode,  # type: ignore[arg-type]
        limit=limit,
        seed=seed,
        concurrency=concurrency,
        provider=provider,
        model=model,
        effort=effort,
        effort_overrides=effort_overrides,
        use_critic=critic,
        use_retrieval=retrieval,
        max_revisions=max_revisions,
        judge=judge,
        judge_model=judge_model,
        judge_provider=judge_provider,
        judge_concurrency=judge_concurrency,
        cache_dir=cache_dir if cache else None,
    )
    report = asyncio.run(run_eval(config, settings=settings, out_dir=out_dir))
    m = report["metrics"]
    summary = {
        "path": report["path"],
        "n": m["n"],
        "errors": m["errors"],
        "category_acc": round(m["category"]["accuracy"], 4),
        "category_macro_f1": round(m["category"]["macro_f1"], 4),
        "routing_acc": round(m["routing"]["accuracy"], 4),
        "emails_per_min": round(report["throughput"]["emails_per_min"], 2),
        "p50_latency_s": round(m["latency_ms"]["p50"] / 1000, 2),
        "llm_calls_per_email": round(m["llm_calls_per_email"]["mean"], 2),
        "llm_cache": report["llm_cache"],
    }
    if "judge" in m:
        summary["grounded_rate"] = round(m["judge"]["grounded_rate"], 4)
        summary["first_touch_resolution"] = round(
            m["first_touch_resolution"]["rate"], 4
        )
    print(json.dumps(summary, indent=2))


@eval_app.command("throughput")
def eval_throughput(
    dataset: str = typer.Option("data/eval/emails.jsonl"),
    label: str = typer.Option("run"),
    limit: int | None = typer.Option(None),
    seed: int = typer.Option(13),
    concurrency: str = typer.Option("1,4,16", help="Comma-separated levels"),
    repeats: int = typer.Option(1),
    provider: str | None = typer.Option(None),
    out_dir: str = typer.Option("benchmarks/results"),
) -> None:
    """Throughput and per-stage latency at several concurrency levels."""
    from inbox_triage.eval.throughput import run_throughput

    report = asyncio.run(
        run_throughput(
            dataset=dataset,
            limit=limit,
            seed=seed,
            levels=[int(x) for x in concurrency.split(",") if x.strip()],
            repeats=repeats,
            provider=provider,
            label=label,
            settings=_settings(),
            out_dir=out_dir,
        )
    )
    print(
        json.dumps(
            {"path": report["path"], "emails_per_min": report["best_by_level"]},
            indent=2,
        )
    )


@eval_app.command("retrieval")
def eval_retrieval(
    dataset: str = "data/eval/emails.jsonl",
    kb: str = "data/kb",
    embedders: str = "lsa",
    limit: int | None = None,
    seed: int = 13,
) -> None:
    """Retrieval quality (hit@k, recall@k, MRR) for BM25, dense and hybrid."""
    from inbox_triage.eval import retrieval

    args = [
        "--dataset",
        dataset,
        "--kb",
        kb,
        "--embedders",
        embedders,
        "--seed",
        str(seed),
    ]
    if limit:
        args += ["--limit", str(limit)]
    sys.exit(retrieval.main(args))


if __name__ == "__main__":
    app()
