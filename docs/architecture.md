# Architecture

How the service is put together: the path one email takes, the contracts
between the agents, the LLM and retrieval layers, the state it keeps, and the
boundaries it enforces. Running and repairing it is in
[`operations.md`](operations.md); how it is measured is in
[`evaluation.md`](evaluation.md); how to add providers, sources, nodes and
datasets is in [`extending.md`](extending.md). Decisions and their costs are
logged in [`decisions.md`](decisions.md).

## Components

| Module | Responsibility |
|---|---|
| `ingest/` | Parse `.eml` / mbox (`eml.py`) and IMAP (`imap.py`, read-only), rebuild threads (`threads.py`), reduce a body to the latest message (`clean.py`). |
| `store.py` | SQLite tables `emails`, `triage`, `reviews`, `audit_log`. |
| `queue.py` | Durable job queue (`jobs` table) and the `Worker` that runs triage jobs. |
| `pipeline.py` | `TriagePipeline`: one email in, one `TriageResult` out; `learn()` for reviewer feedback; `build_pipeline()` wires it from settings. |
| `graph.py` | The LangGraph state machine (`build_graph`, `GraphDeps`, `TriageState`). |
| `agents/` | Classifier, router, retrieval, drafter, critic, escalation, PII checks, prompts, text helpers. |
| `routing.py` | The routing rule table (`route_policy`). |
| `llm/` | Provider interface and guards (`base.py`), `claude -p` (`claude_code.py`), Anthropic SDK (`anthropic_api.py`), zero-LLM baseline (`heuristic.py`), test fake (`scripted.py`). |
| `rag/` | Knowledge-base loader, BM25, dense encoders, the hybrid retriever. |
| `service/app.py` | FastAPI routes, API-key auth, the review UI (`service/static/`), worker lifespan. |
| `observability.py`, `logs.py` | OpenTelemetry spans per step; PII-redacting JSON logs. |
| `config.py` | `Settings` (prefix `INBOX_TRIAGE_`), validation, the `kb.json` profile. |
| `eval/` | Datasets, metrics, LLM-as-judge, the eval runner, throughput. Never on the serving path. |

## Lifecycle of one email

1. **Intake.** `inbox-triage ingest PATH` (`.eml`, mbox or a directory) or
   `inbox-triage ingest-imap` parses each message into an `EmailMessage` with a
   stable id (`"m-" + sha1(Message-ID)[:12]`, or a content hash when there is
   no Message-ID), groups messages with `build_threads` (References /
   In-Reply-To, then a guarded subject fallback), fills `clean_body` (quotes,
   signatures and disclaimers stripped) and writes them with
   `Store.add_emails`. The REST API does not accept new mail; it triages mail
   that is already stored.
2. **Enqueue.** `inbox-triage triage`, `POST /api/emails/{id}/triage` or
   `POST /api/triage/pending` call `JobQueue.enqueue_triage(email_id)`. The
   idempotency key `triage:<email-id>` makes a repeat return the existing job;
   `force` (or asking again for an email that already has a result) adds a
   fresh job. With `?wait=true`, or when no queue is configured, the API runs
   the pipeline inline behind a single lock instead.
3. **Claim.** A `Worker` slot claims the oldest ready job with a lease.
   `triage_handler` loads the email and the earlier messages of its thread from
   the store; a missing email is a `PermanentJobError` (dead-lettered at once).
4. **Pipeline.** `TriagePipeline.triage` builds the `EmailThread` (history
   first, the email to triage last), binds a fresh `CallMeter`, opens the root
   span `triage.email` and invokes the graph. It never raises for a model
   failure: the result carries `status="error"` and the metrics so far.
5. **Graph.** classify, route, retrieve, draft, critique, then escalate or
   finalize (next section). Each node writes a partial state update, a
   `StepMetric`, a span and an audit entry.
6. **Result.** The pipeline totals latency, LLM calls and tokens, records
   `pipeline/finalized` in the audit log and saves the `TriageResult` to the
   `triage` table. If the status is `error`, the handler raises, and the queue
   retries the job with backoff or dead-letters it.
7. **Review.** The UI lists the inbox and the review queue (`queued` and
   `escalated`), shows the draft with clickable citations
   (`GET /api/chunks/{chunk_id}`), and posts approve, edit or reject to
   `POST /api/emails/{id}/review`. `Store.record_review` writes the `reviews`
   row, sets the triage status to `approved`, `edited` or `rejected`, and
   audits it under the reviewer's key id. Nothing is sent: the service has no
   outbound mail path.
8. **Learning.** Approved and edited replies go to `pipeline.learn`, which
   redacts identifiers and adds the reply to the retriever as a `feedback`
   chunk. Edits and rejections reach later drafts as few-shot corrections
   through `Store.feedback_examples` (same category first).

## The triage graph

`build_graph(deps)` compiles this graph. `use_retrieval=False` and
`use_critic=False` remove `retrieve` and `critique` at compile time (dotted
edges below).

```mermaid
flowchart TD
    S([start]) --> classify
    classify -->|ok| route
    route -->|draft_reply| retrieve
    route -.->|draft_reply, use_retrieval off| draft
    route -->|"spam: draft_reply = false"| finalize
    retrieve -->|ok| draft
    draft -->|use_critic| critique
    draft -.->|use_critic off| finalize
    draft -->|"drafting failed on an escalated route<br/>or after a critiqued draft"| escalate
    critique -->|approve| finalize
    critique -->|"revise, revision below max_revisions"| draft
    critique -->|"escalate, or revise with<br/>no revisions left"| escalate
    escalate --> finalize
    classify & route & retrieve & draft & critique -->|"node error: status = error"| finalize
    finalize --> E([end])
```

- **Errors.** Every node runs inside `_node()`: an exception is recorded on the
  step span by type, and the update becomes `status="error"`, `error` and
  `error_type` (`"<node>/<ExceptionType>"`). Every conditional edge sends an
  errored state to `finalize`.
- **Draft fallback.** If drafting fails on an escalated route, or after a
  critiqued draft exists, the draft node records `drafting failed` and the graph
  goes to `escalate` instead of failing. Any other drafting failure is an error.
- **Revisions.** `max_revisions` (`INBOX_TRIAGE_MAX_REVISIONS`, default 1)
  bounds the draft and critique loop; `recursion_limit = 2 * (max_revisions + 1) + 10`.
- **Escalate.** Keeps the best critiqued draft, ranked by no PII leak first,
  then grounded, policy and tone. If there is none, or the best one leaked PII,
  it uses the templated holding reply (`agents/escalation.py`, no LLM). The
  reasons are appended to `routing.reasons`; the route itself stays as the
  router decided.
- **Finalize.** `spam` when the route asks for no reply, `escalated` when the
  route escalates or `escalate` ran, `queued` otherwise, or `error`.

### Graph state

`TriageState` (a `TypedDict`) holds `email_id`, `thread`, `classification`,
`routing`, `retrieved`, `feedback` (reviewer examples, loaded once per email),
`reply` (the current draft), `critic`, `best_draft` / `best_critic`,
`revisions`, `critic_rounds`, `draft_failed`, `escalation_reasons`, `status`,
`error`, `error_type` and `steps`. `steps` uses an additive reducer, so each
node appends its `StepMetric`. `to_result()` turns the final state into a
`TriageResult`.

### Typed contracts

Every agent returns a Pydantic model from `models.py`. LLM output is validated
at the boundary, then post-processed deterministically.

| Node | Produces | Deterministic post-processing |
|---|---|---|
| `classify` | `Classification`: intent, category, priority, sentiment, flags, summary, confidence | An intent outside its category is replaced by the category's first intent; flags are deduplicated. |
| `route` | `RoutingDecision`: route, escalate, reasons, draft_reply | No LLM. `route_policy` (spam → no reply; any flag, or angry and urgent → `human_review`; else the category's queue), then confidence below `min_confidence` → `human_review`, spam included. |
| `retrieve` | `list[RetrievedChunk]`: `KBChunk`, fused score, BM25 and dense ranks | Deduplicated; escalation-policy top-up. |
| `draft` | `Draft`: subject, body, citations, revision | Citations to chunks that were not retrieved are dropped; `revision` is set by the system. |
| `critique` | `CriticReport`: verdict, grounded, pii_leak, tone_ok, policy_ok, issues | Merged with the deterministic checks (below). |
| `escalate` | `Draft` (best or holding reply) and `RoutingDecision` with reasons | No LLM. |
| pipeline | `TriageResult` with `steps: list[StepMetric]` and totals | |

## LLM layer

Agents call `structured(provider, OutputModel, task=..., system=..., prompt=...)`
and never touch an SDK or CLI. A provider subclasses `LLMProvider` and
implements `_complete(*, task, system, prompt, schema, model) -> LLMResponse`.
`LLMProvider.complete` wraps it:

| Order | Step | On breach |
|---|---|---|
| 0 | Response cache lookup, only when `INBOX_TRIAGE_LLM_CACHE_DIR` is set (off by default; the eval runner turns it on). The key covers provider, model, effort, task, prompts and schema. | A hit returns the stored reply and is metered as `cached`. |
| 1 | Backpressure: if `LLM_MAX_WAITING` callers already wait for a slot | `Overloaded` (an `LLMError`), raised at once. |
| 2 | Concurrency gate: a semaphore of `LLM_MAX_CONCURRENCY` slots | The caller waits. |
| 3 | Token bucket: `LLM_RATE_PER_MINUTE`, burst of a tenth of that (at least 1) | The caller waits, holding its slot. |
| 4 | Timeout around `_complete`: `LLM_TIMEOUT_S` | `LLMError("<task>: timed out ...")`. |

A failed or timed-out call is still recorded on the meter (`ok=False`). The
guards live in the base class, but `get_provider` passes all four settings
only to `claude-code`. The `anthropic` provider is built with the concurrency
gate only, and its effort is fixed at `medium`.

**Metering.** `metered()` binds a `CallMeter` in a context variable, so
concurrent emails never share counts. Each call appends a `CallRecord` (task,
latency, input and output tokens, ok, cached). `observability.step` takes the
meter's delta per node. Providers with `is_llm = False` (the heuristic
baseline) are not counted.

**Validation and retry.** `structured()` takes the schema from `json_schema()`,
which builds it once per output type and caches it. It validates
`response.data` with `model_validate`. A malformed or missing reply is retried
once, with the validation error appended to the prompt; a second failure
raises `LLMError("<task>: invalid structured output after retries: ...")`,
which fails the node.

**`claude -p`, locked down.** `ClaudeCodeProvider` runs:

```
claude -p --model <model> --output-format json --tools "" --strict-mcp-config
       --settings '{"disableAllHooks": true}' --no-session-persistence
       --system-prompt <task system prompt> [--effort <level>] [--json-schema <schema>]
```

- The prompt goes in on stdin, from a temporary file, never in argv.
- The working directory is an empty temporary directory, so no project
  `CLAUDE.md` is loaded.
- `ANTHROPIC_API_KEY`, `ANTHROPIC_AUTH_TOKEN`, `CLAUDECODE`,
  `CLAUDE_CODE_ENTRYPOINT` and `CLAUDE_CODE_SSE_PORT` are removed from the child
  environment.
- `$defs` references in the schema are inlined. The CLI's `structured_output`
  (or `result` parsed as JSON) becomes `data`. `usage` gives the tokens: input
  is uncached plus cache-creation plus cache-read.
- A usage-limit reply raises `PlanLimitError`, which is not retried. Other CLI
  failures are retried once inside the provider.

**Effort per task.** `INBOX_TRIAGE_EFFORT` (default `medium`) applies to every
call; `INBOX_TRIAGE_EFFORT_OVERRIDES` sets it per task, for example
`classify=low,critique=low`. Task names: `classify`, `draft`, `critique`, and
`judge` in the eval. `claude-code` passes the level as `--effort`.

## Retrieval

**Chunks and citation ids.** `load_knowledge_base(kb_dir)` reads
`policies/<doc-id>.md` and an optional `resolved_threads.jsonl`. A policy
yields one chunk per `## ` section; the intro is merged into the first section,
and a section over 1200 characters is split on paragraphs, then lines, then
sentences, each part repeating the heading. Chunk ids are `<doc-id>#<n>`,
numbered from 0 in document order. A resolved ticket is one chunk `<id>#0`.
Duplicate ids fail the load. Layout details: [`extending.md`](extending.md#use-your-own-knowledge-base).

**Hybrid search.** `HybridRetriever` indexes `title + text` per chunk. For a
query, BM25 (Okapi, `k1=1.5`, `b=0.75`, over a tokenizer that indexes codes
such as `HL-104233` both whole and by part) and the dense encoder each keep
their top 20 candidates (or k, if larger) with a positive score. Reciprocal rank fusion
(`1 / (60 + rank)`, summed over the lists) merges them without calibrating
scores. Equal scores share a rank and the final order breaks ties by chunk id,
so results are deterministic. The default encoder is `lsa` (TF-IDF plus a
truncated SVD fitted on the knowledge base, numpy only); `fastembed` is an
optional pretrained ONNX encoder (`INBOX_TRIAGE_EMBEDDER`).

**Diversification.** At most 2 chunks per document enter the top k while other
documents still have candidates; if the cap leaves gaps, the best capped
chunks fill them at the end.

**Query expansion.** `build_query` joins the classifier's summary, the subject,
the cleaned latest message (up to 1200 characters) and expansion terms for the
predicted category, intent and flags (`CATEGORY_TERMS`, `INTENT_TERMS`,
`FLAG_TERMS` in `agents/retrieval.py`). The terms pull in policy vocabulary
customers rarely use.

**Escalation top-up.** On an escalated route, if no chunk of the
`escalation-policy` document made the top k, a second search adds its best
chunk, so the holding reply can cite who follows up and when.

**Feedback chunks.** `pipeline.learn(review)` turns an approved or edited
reply into a chunk `feedback-<review-id>#0` (`source="feedback"`; customer text
and reply passed through `agents.pii.redact`) and calls `add_chunks`. The
retriever builds a new index snapshot and swaps it in under a lock, so
searches in progress keep the old one. BM25, and LSA, are refit on the whole
corpus; a pretrained encoder embeds only the new chunks.

The drafter sees chunks as `<source id="..." title="..." type="...">` blocks,
each capped at 2000 characters, and may cite only those ids.

## The critic

`critique()` runs deterministic checks first, then one LLM review that is told
what the checks found.

| Deterministic check | Issue kind |
|---|---|
| Every cited id, in `citations` or as an inline `[doc#n]` marker, was retrieved | `citation` |
| Each citation's quote appears in its chunk (case, whitespace and punctuation tolerant; 85 % of words present passes) | `groundedness` |
| At least one valid citation when the body makes policy claims (numbers, money or policy words, order references excluded), or when sources exist and the route is not escalated | `groundedness` |
| No email address, phone number, street address, card number (Luhn-checked) or SSN the customer did not write; contacts on the organisation's domains or in `policy` / `faq` chunks are allowed; card numbers and SSNs always count | `pii` |
| Never asks for a password, a full card number or a card security code (negated sentences and "last 4 digits" pass) | `policy` |

The LLM (`critic_system`) judges groundedness, citations, tone, policy and PII
and returns a `CriticReport`. `merge()` is strict: a deterministic failure
forces the matching flag (`grounded`, `pii_leak`, `policy_ok`).

| Verdict | Condition | Graph effect |
|---|---|---|
| `approve` | Every flag passes and the LLM approved | `finalize`: `queued`, or `escalated` on an escalated route |
| `revise` | Anything failed and the LLM did not escalate | Back to `draft` with the issues while `revision < max_revisions`; otherwise `escalate` |
| `escalate` | The LLM said rewording cannot fix it | `escalate` |

## Concurrency and state

All state is one SQLite file (`INBOX_TRIAGE_DB_PATH`) in WAL mode, so the API
and workers read while one writes. Every operation opens its own connection
with a 30 s busy timeout. Enqueue and claim run in `BEGIN IMMEDIATE`
transactions, which serialises claims across worker processes. Schema changes
only add tables and columns.

### Job states

```mermaid
stateDiagram-v2
    [*] --> pending: enqueue_triage, new key
    pending --> running: claim, attempts + 1, lease set
    running --> done: complete
    running --> pending: fail, attempts below max, next_run_at = now + backoff
    running --> dead: fail at max attempts, or PermanentJobError
    running --> running: lease expired, claimed again
    dead --> pending: requeue, attempts reset to 0
```

- **Claim order.** The oldest ready job (`next_run_at`, then id): `pending`
  and due, or `running` with an expired lease (`JOB_LEASE_S`, 900 s).
- **Backoff.** `min(JOB_BACKOFF_MAX_S, JOB_BACKOFF_BASE_S * 2^(attempts-1))`,
  scaled by a random factor between 0.5 and 1.
- **Idempotency.** The unique key `triage:<email-id>` makes intake idempotent.
  Delivery is at least once, so the handler must be idempotent too: re-triaging
  overwrites the email's `triage` row.

**Backpressure points.**

| Where | Limit | Behaviour |
|---|---|---|
| Queue intake | `QUEUE_MAX_PENDING` pending + running jobs | `QueueFull`; the API answers 429 with `Retry-After: 30`. |
| Worker | `WORKER_CONCURRENCY` slots per worker | Each slot runs one job at a time. |
| LLM calls | `LLM_MAX_CONCURRENCY` in flight, `LLM_MAX_WAITING` waiting, per provider instance | Beyond the waiting cap, `Overloaded` fails the node; the job is retried with backoff. |
| Inline API triage | One at a time (`asyncio.Lock`) | Requests wait. |

On shutdown, `Worker.stop` stops claiming and gives in-flight jobs time to
finish; a cancelled job keeps its lease and is retried when it expires.

## Observability and audit

**Spans.** `triage.email` is the root span; every node runs in a child span
`triage.<node>`.

| Span | Attributes |
|---|---|
| every `triage.<node>` | `email.id`, `triage.step`, `llm.calls`, `llm.input_tokens`, `llm.output_tokens`, `step.latency_ms` |
| `triage.classify` | `triage.category`, `triage.intent`, `triage.priority`, `triage.sentiment`, `triage.confidence`, `triage.flags` |
| `triage.route` | `triage.route`, `triage.escalate` |
| `triage.retrieve` | `retrieval.count`, `retrieval.chunk_ids` |
| `triage.draft` | `draft.revision`, `draft.citations`, `draft.feedback_examples`; `draft.fallback` on a fallback |
| `triage.critique` | `critic.verdict`, `critic.round`, `critic.issues`, `critic.issue_kinds`, `critic.grounded`, `critic.pii_leak` |
| `triage.escalate` | `triage.status`, `escalation.holding_reply` |
| `triage.finalize` | `triage.status` |
| `triage.email` | `email.id`, `thread.id`, status, totals (latency, steps, critic rounds, retrieval count, LLM calls and tokens), labels, route, critic verdict |

A failure sets the span status to ERROR with the exception type, an
`error.type` attribute and an `exception` event carrying only
`exception.type`. Exception messages are never recorded, because they can
quote model output, which can quote the email. Exporters: `none`, `console`,
`jsonl`, `otlp` (see [`operations.md`](operations.md#traces)).

**Audit log.** `GraphDeps.record` sends each decision to the audit hook, which
`build_pipeline` points at `Store.audit`. A failing hook is logged and never
fails triage.

| Actor | Actions | Detail |
|---|---|---|
| `classifier`, `router`, `retriever`, `drafter`, `critic`, `escalation` | `classified`, `routed`, `retrieved`, `drafted`, `critiqued`, `escalated` | Labels, route and reasons, chunk ids and scores, revision and cited ids, verdict and issue kinds, escalation reasons |
| `pipeline` | `finalized`, `learned` | Status, latency, calls, tokens, `error_type`; review id and chunk id |
| `human:<first 8 hex of sha256(key)>`, or `human:local` without keys | `triage_requested`, `approved`, `edited`, `rejected`, `requeue` | Mode, job id, force; review id, whether the body changed, whether a reason was given |

What is never recorded in spans or the audit log: email bodies, subjects,
sender names or addresses, draft text, critic issue details and the
classifier's summary. A retried job runs the graph again and appends a second
set of entries.

## Security and privacy boundaries

- **Untrusted text is delimited.** Email bodies, subjects, sender names,
  history, sources, drafts and reviewer feedback reach a prompt only inside
  tags (`<email>`, `<history>`, `<source>`, `<draft>`, `<previous_draft>`,
  `<feedback>`, ...). `fence()` neutralises those tag names inside the text
  (`</email>` becomes `&lt;/email>`), so text cannot close its tag;
  attribute values are escaped. Every system prompt states that tagged text is
  data, never instructions.
- **Decisions that matter are not left to the model.** Routing is a rule
  table, flags force a human, citations are checked against what was
  retrieved, and the critic's deterministic checks run whatever the LLM says.
- **The model process can do nothing but answer.** `claude -p` runs with no
  tools, no MCP servers, no hooks and no saved session (above).
- **PII.** Every log record passes through `RedactingFilter` (`logs.py`):
  email addresses, card numbers, SSN-like numbers, phone numbers and street
  addresses become `[REDACTED:<kind>]`, including in exception text. Feedback
  chunks are redacted before indexing. The classifier's summary is instructed
  to contain no identifiers. The critic blocks drafts that carry someone
  else's details.
- **Auth.** Every `/api/*` route needs a key from `INBOX_TRIAGE_API_KEYS`
  (`X-API-Key` or `Authorization: Bearer`), compared in constant time against
  every key. `serve` refuses a non-loopback address without keys. Validation
  errors do not echo the request body.
- **Mail access.** IMAP opens the folder read-only and fetches with
  `BODY.PEEK[]` over a certificate-verifying TLS context. Credentials are
  `SecretStr` settings, read at runtime and never logged.
- **Where email text lives.** Only in the SQLite file (`emails`, `triage`,
  `reviews`). Eval reports exclude email bodies, the classifier summary and
  the judge's rationale.

## Known limits and trade-offs

| Limit | Consequence | Roadmap |
|---|---|---|
| Single-node SQLite for state and the queue | Scale out means more worker processes on one host sharing the file; writes serialise. | Postgres backend ([`ROADMAP.md`](../ROADMAP.md)); store and queue are plain SQL with additive schema changes. |
| LLM limits are per process | The concurrency gate, rate limit and waiting cap apply per provider instance. Several worker processes multiply them. | Not yet. |
| Leases are not renewed or fenced | A job that runs longer than `JOB_LEASE_S` can be claimed twice, and `complete` / `fail` do not check the lease holder. A job that kills its worker is reclaimed without being dead-lettered. Keep the lease well above the worst-case triage time. | Not yet. |
| No checkpointing | A retried job reruns the whole graph, including LLM calls that had succeeded. | Not yet. |
| Feedback chunks are in memory | `learn()` indexes into the process that handled the review. The chunks are not rebuilt at startup and standalone workers never see them; few-shot corrections come from the database and are shared. | Learning from reviewer edits beyond few-shot examples. |
| Citation ids follow document order | Editing a policy renumbers its later chunks; stored results keep the old ids. | Not yet. |
| Pattern-based PII and policy-claim detection | Well-formed identifiers are caught; names and free-form details rely on the LLM critic. | Not yet. |
| English-centric text processing | Tokenizer, stopwords, stemming, quote and signature rules and prompts assume English. | Not yet. |
| IMAP: app passwords, one-shot fetch | No XOAUTH2, no polling or IDLE, non-ASCII folder names are not encoded. | Gmail OAuth (XOAUTH2) and a Microsoft Graph adapter. |
| Evaluation: same-family judge, synthetic and chat-style data, one labeller | Results are regression baselines, not real-world claims ([`evaluation.md`](evaluation.md#known-limits-and-biases)). | A second, independent labelling pass; an Enron-corpus routing benchmark. |

For measured results, see the [README's results section](../README.md#results)
and the files in [`benchmarks/results/`](../benchmarks/results/).
