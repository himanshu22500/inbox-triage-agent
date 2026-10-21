# Working agreement for agents and collaborators

Every contributor follows this, human or AI. Claude Code reads it automatically.

## How work flows

```
pick a roadmap item ─▶ code + offline tests ─▶ uv run pytest green
   ─▶ commit to main (small, often) ─▶ CI runs the offline suite
   ─▶ live eval on the maintainer's machine when behaviour changes
   ─▶ README numbers updated from the eval report, never by hand
```

This is a solo portfolio repository: work lands on `main` in small commits.
There are two execution environments:

| | CI / a cloud agent | The maintainer's machine |
|---|---|---|
| Write code and offline tests | yes | yes |
| `uv run pytest` (everything mocked) | yes | yes |
| Live LLM calls (`claude -p`), evals | no | yes |
| An IMAP mailbox (credentials in `.env`) | no | yes, never committed |

## Definition of done

1. **Offline tests for new logic**, and `uv run pytest` is green. Tests never need
   network, secrets, or a live model: mock them (`ScriptedProvider`,
   `httpx.MockTransport`, a fake `claude` script, `tmp_path` SQLite).
2. `uv run ruff check .` and `uv run ruff format --check .` pass.
3. **Every number in the README comes from a script in this repo**, with the
   command, dataset and hardware next to it. Unmeasured goals say "target".
4. Durable decisions go in `docs/decisions.md` (log) or `ROADMAP.md` (direction),
   never only in chat or an agent's private memory.
5. Commit messages end with a co-author trailer, e.g.
   `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Guardrails

- **Privacy first.** No real mail (the maintainer's or anyone's) in tests,
  fixtures, eval data, logs, traces or commits. Use the synthetic dataset or
  RFC 2606 domains (`example.com`, `*.example`). IMAP credentials live in `.env`
  only; `.env` is git-ignored.
- **No secrets in the repo.** Nothing requires an API key; the default provider
  is the signed-in Claude Code CLI.
- **Models.** Default `claude-opus-5-5`. Fable / Mythos models are refused in code
  (`check_model`).
- **Modest evals.** At most ~150 emails per run: evals use the maintainer's plan.
- **Schema changes only add** tables and columns, so old and new code can share
  a database file.

## Project map

- `src/inbox_triage/models.py` — typed contracts and label vocabularies.
- `src/inbox_triage/routing.py` — the routing policy (rule table).
- `src/inbox_triage/llm/` — provider interface, `claude -p`, optional Anthropic
  SDK, heuristic baseline, scripted fake for tests.
- `src/inbox_triage/ingest/` — .eml / mbox / IMAP, threads, quote + signature cleanup.
- `src/inbox_triage/rag/` — knowledge base, BM25 + dense hybrid retrieval.
- `src/inbox_triage/agents/` — classifier, retriever, drafter, critic, escalation.
- `src/inbox_triage/graph.py`, `pipeline.py` — the LangGraph state machine.
- `src/inbox_triage/observability.py` — OpenTelemetry spans and per-email meters.
- `src/inbox_triage/service/` — FastAPI app and the review UI.
- `src/inbox_triage/eval/` — dataset, metrics, LLM-as-judge, reports.
- `data/` — synthetic knowledge base and labelled emails (see `data/README.md`).
- `tests/` — all offline. `docs/decisions.md` — decision log.
