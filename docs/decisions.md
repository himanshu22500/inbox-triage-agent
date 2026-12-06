# Decisions

Newest first. Each entry: what was decided, why, and what it costs.

## 2026-12-07 — Small, cached LLM evaluation runs

Model usage is bounded, so the published LLM runs are small: the full graph on
a seeded 30-email sample, ablations on 15 of those emails, the classifier on
the 300-email public sample. Every run is parameterised (`--limit`,
`--concurrency`) and the README states each row's scale. `eval run` caches LLM
replies on disk (`ResponseCache`, keyed by provider, model, effort, task,
prompts and schema), so a re-run is free and an ablation pays only for the
calls that differ from the run it is compared with. Seeded samples nest, so the
15 ablation emails are a subset of the 30. Cost: small samples are noisy (one
email is about 3 points on 30), and cached rows cannot be compared on latency.

## 2026-12-07 — Macro-F1 over gold classes

Macro-F1 averages per-class F1 over the classes that occur in the gold labels.
The public set covers 4 of 10 categories; averaging over the union of gold and
predicted classes scored three never-occurring classes as 0 and reported 0.56
for a classifier with 97.7% accuracy. Mispredictions still cost the true class
its recall.

## 2026-12-07 — Hybrid retrieval stays, despite dense-only scoring higher here

On this knowledge base the retrieval benchmark has the LSA dense retriever
ahead of the BM25 + dense RRF fusion on hit@1 and MRR; weighting the fusion
toward the dense side did not beat dense-only either. Hybrid stays the default
because BM25 is what matches exact identifiers (order numbers, error codes,
plan names) that LSA folds away, and the pipeline's queries carry those plus
label-derived expansion terms. Tuning fusion weights on the eval set would be
fitting to it; revisit with a held-out split or a learned embedder.

## 2026-12-07 — First-touch resolution needs the judge, not just the critic

A draft counts as resolving the email on first touch when it would go out with
no human (critic approved, or no critic in the ablation, and not an escalated
route) and the LLM judge passes it (grounded, no policy violation, addresses
the request). The judge reads the gold knowledge-base documents as well as
what was retrieved, so the no-retrieval ablation is not judged against nothing.
The judge is the same model family as the drafter; its rubric is narrow and
factual to limit self-preference, and the README says so.

## 2026-12-07 — Durable work queue in SQLite

Triage runs through a `jobs` table in the same SQLite file: idempotency key per
email, leases (a crashed worker's job is retried after the lease), retries
with capped exponential backoff and jitter, dead letters after the last
attempt, and intake backpressure (enqueue fails at `QUEUE_MAX_PENDING`). One
file keeps operations simple for a single node; the cost is no horizontal
scale-out across hosts, which a Postgres backend (roadmap) would add.

## 2026-12-07 — API keys, not sessions

The API takes keys from `INBOX_TRIAGE_API_KEYS` (header `X-API-Key` or a bearer
token, constant-time comparison). Reviews are attributed to a short hash of
the key, so the audit log shows who approved a draft without storing secrets.
`serve` refuses a non-loopback bind without keys. SSO belongs in front of the
service (a reverse proxy), not in it.

## 2026-12-07 — Reasoning effort per task

`INBOX_TRIAGE_EFFORT` sets the default and `EFFORT_OVERRIDES` sets it per task
(classify, draft, critique, judge), passed to `claude -p --effort`. Lower
effort cuts latency on the simpler calls; the setting is part of the response
cache key and of every result file, so runs at different effort are never
mixed up.

## 2026-10-21 — Routing is a rule table over classifier labels

The classifier returns typed labels plus flags (legal threat, safety issue,
wants a human, high-value dispute, chargeback threat). `routing.route_policy`
maps them to a queue. No LLM call: the rule is auditable, deterministic and free.
The eval set's gold routes are produced by the same table
(`scripts/check_labels.py`), so routing accuracy measures how well the
classifier recovers the inputs the policy depends on.

## 2026-10-21 — LLM calls through the Claude Code CLI by default

`claude -p` with the machine's existing sign-in: no API key to manage or leak.
Calls are locked down (no tools, no MCP, hooks off, no saved session, prompt on
stdin, empty working directory, API-key env vars stripped). `--json-schema`
gives structured output; the CLI's `usage` block gives token counts. An optional
Anthropic SDK provider exists behind the same interface. Default model
`claude-opus-5-5`; Fable/Mythos models are refused in code.

## 2026-10-21 — Synthetic data for a fictional company

The knowledge base and the labelled emails are for "Hearthly", a fictional
smart-thermostat company, on reserved domains (`hearthly.example`,
`example.com`). This keeps real mail out of the repo entirely and lets labels
follow a written policy. Cost: an LLM wrote the emails, so an LLM classifier may
find them easier than real mail; the README states this limitation.

## 2026-10-21 — One provider interface, metered per email

Agents call `structured(provider, Model, task=...)`; a context-local
`CallMeter` records latency and tokens per call, so per-email LLM calls and
tokens are exact even when emails run concurrently. Concurrency is bounded per
provider (default 3) because the machine is shared.
