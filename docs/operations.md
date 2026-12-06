# Operations runbook

How to run, watch and repair the service. Settings are environment variables
with the `INBOX_TRIAGE_` prefix (or a `.env` file); every one is listed with its
default in [`.env.example`](../.env.example). Settings are validated at startup,
and a bad value stops the process with a message that names the setting.

## Processes

| Process | Command | What it does |
|---|---|---|
| API + review UI | `inbox-triage serve` | FastAPI on `HOST:PORT`. Also runs an in-process queue worker (started and drained by the app's lifespan). |
| Standalone worker | `inbox-triage worker` | Claims triage jobs from the queue. Run more of these to scale out on one host; they share the SQLite file. |
| Intake | `inbox-triage ingest PATH` / `inbox-triage ingest-imap` | Parses `.eml` / mbox files or reads an IMAP folder (read-only), rebuilds threads, strips quotes and signatures, stores emails. |
| Batch triage | `inbox-triage triage --all` | Enqueues every untriaged email and processes the queue until it is empty. |

`serve` refuses to bind a non-loopback address unless `INBOX_TRIAGE_API_KEYS`
is set.

## Container

```bash
cp .env.example .env          # set INBOX_TRIAGE_API_KEYS and the provider
docker compose up --build     # service on :8000, Jaeger UI on :16686
```

- The image is multi-stage (`uv sync --frozen` in a build stage, a slim runtime
  stage), runs as UID 10001, and keeps its database on the `triage-data`
  volume at `/var/lib/inbox-triage/`.
- The knowledge base is mounted read-only at `/app/kb`.
- Inside a container the `claude` CLI is not available, so use
  `INBOX_TRIAGE_PROVIDER=anthropic` with `INBOX_TRIAGE_ANTHROPIC_API_KEY`, or
  `heuristic`.
- `stop_grace_period` is 45 s: on SIGTERM the server stops accepting requests,
  the worker finishes in-flight jobs, and anything still unfinished is left
  leased and is retried by the next worker when its lease expires.

## Health and readiness

| Endpoint | Auth | Meaning |
|---|---|---|
| `GET /healthz` | none | Liveness: the process answers. Touches nothing. |
| `GET /readyz` | none | Readiness: the database answers, a pipeline is loaded and the knowledge base is non-empty. Returns 503 with a `failing` list otherwise. |

Point the orchestrator's liveness probe at `/healthz` and its readiness probe at
`/readyz`. The image's `HEALTHCHECK` uses `/healthz`.

## Authentication and CORS

- Every `/api/*` route requires a key from `INBOX_TRIAGE_API_KEYS`
  (comma-separated), sent as `X-API-Key: <key>` or `Authorization: Bearer <key>`.
  Keys are compared in constant time.
- Reviews are attributed to `human:<first 8 hex of sha256(key)>`, so the audit
  log shows which key approved a draft without storing the key.
- With no keys configured the API is open, which `serve` only allows on
  loopback.
- `INBOX_TRIAGE_CORS_ORIGINS` lists allowed browser origins; empty means
  same-origin only.
- To rotate a key: add the new key to the list, roll the clients, remove the
  old key, restart.

## The work queue

Triage runs through a durable queue in the same SQLite file (`jobs` table).

- **Idempotency.** Enqueueing an email twice returns the existing job (key
  `triage:<email-id>`) unless the caller forces a re-run.
- **Leases.** A worker claims a job with a lease (`JOB_LEASE_S`, default 900 s).
  If the worker dies, the lease expires and another worker retries the job.
- **Retries with backoff.** A failed attempt is retried after
  `min(BACKOFF_MAX_S, BACKOFF_BASE_S * 2^(attempt-1))` seconds, scaled by a
  random 50–100 % jitter.
- **Dead letters.** After `JOB_MAX_ATTEMPTS` attempts (default 4), or on a
  permanent error such as a missing email, the job moves to `dead`.
- **Intake backpressure.** Once `QUEUE_MAX_PENDING` jobs are pending, new
  enqueues fail (`QueueFull`; the API answers 429 with `Retry-After`) instead
  of growing the queue without bound.

```bash
inbox-triage queue stats              # counts by status
inbox-triage queue dead-letters       # jobs that exhausted their retries
inbox-triage queue requeue <job-id>   # give a dead job a fresh set of attempts
```

The same operations are under `/api/jobs/stats`, `/api/dead-letters` and
`POST /api/dead-letters/{job_id}/requeue`.

## LLM calls: limits and failure modes

Every provider call passes through the same guards:

| Guard | Setting | On breach |
|---|---|---|
| Timeout | `LLM_TIMEOUT_S` (180) | The call fails with `LLMError`; the job is retried with backoff. |
| Calls in flight | `LLM_MAX_CONCURRENCY` (4) | Callers wait for a slot. |
| Rate limit | `LLM_RATE_PER_MINUTE` (120), token bucket | Callers wait for a token. |
| Backpressure | `LLM_MAX_WAITING` (256) | New calls are rejected with `Overloaded` instead of queueing; the job is retried later. |

A malformed model reply fails Pydantic validation and is retried once with a
correction note; a second failure fails the step. With `claude-code`, a usage
limit message from the CLI raises `PlanLimitError` and is not retried within
the call (the queue retries the job later with backoff).

## Logs

- JSON by default (`LOG_FORMAT=json`), one object per line on stderr, with
  `ts`, `level`, `logger`, `msg`, any structured extras, and `exc` for exceptions.
- **Every log record passes through a PII redactor** before it is written:
  email addresses, card numbers, SSN-like numbers, phone numbers and street
  addresses become `[REDACTED:<kind>]`, including inside exception text.
- Logs never contain email bodies by design; the redactor is the second line of
  defence.

## Traces

Each graph node runs in an OpenTelemetry span (`triage`, then `classify`,
`route`, `retrieve`, `draft`, `critique`, ...) with latency, LLM calls and
tokens as attributes. Span attributes hold ids, labels and timings, never email
text.

| `OTEL_EXPORTER` | Where spans go |
|---|---|
| `none` | nowhere |
| `console` | stdout |
| `jsonl` | `OTEL_PATH` (default `traces/spans.jsonl`) |
| `otlp` | `OTLP_ENDPOINT` over HTTP (`uv sync --extra otlp`); compose ships Jaeger |

## Audit log

Every agent decision (classification, route, retrieval, draft, critic verdict,
escalation) and every human review is appended to `audit_log` with the email
id, the actor (the agent, e.g. `classifier`, `router`, `critic`, or the reviewer,
`human:<key id>`), the action and a small JSON
detail of labels and ids. Entries never contain email text or draft bodies.

```bash
inbox-triage audit <email-id>          # or GET /api/emails/{id}/audit
```

## Backups and data

- All state is one SQLite file (`DB_PATH`) in WAL mode. Back it up with
  `sqlite3 inbox_triage.db ".backup backup.db"` while the service runs.
- Schema changes are additive only (new tables and columns), so an older
  binary can read a newer database during a rollback.
- Email text stays in this file. Delete an email's rows to honour a deletion
  request; the audit log keeps only ids and labels.

## Common incidents

| Symptom | Likely cause | Action |
|---|---|---|
| `/readyz` 503, `knowledge_base` failing | `KB_DIR` is empty or not mounted | Check the volume mount and `inbox-triage kb stats`. |
| `/readyz` 503, `database` failing | Disk full, wrong permissions, or a locked file | Check the volume; the container user is UID 10001. |
| Jobs piling up in `pending` | Worker down, or the LLM is slow or rate-limited | `inbox-triage queue stats`; check logs for `Overloaded` or timeouts; add a worker or raise `LLM_RATE_PER_MINUTE` within the provider's limits. |
| Many dead letters with `PlanLimitError` | The `claude` CLI hit its usage limit | Wait for the limit to reset, then `queue requeue` the jobs. |
| Many dead letters with `ValidationError` | The model keeps returning malformed output | Check the model setting; try a higher `EFFORT` for that task. |
| Every request 401 | Missing or wrong key | Check `X-API-Key`; check `INBOX_TRIAGE_API_KEYS` for stray spaces. |
