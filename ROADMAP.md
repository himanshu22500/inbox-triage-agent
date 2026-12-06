# Roadmap

## Scope

`inbox-triage-agent` is an open-source service that triages a support inbox:
classify, route, retrieve policy, draft a grounded reply, check it, and hand it
to a human for approval. It is built to be operated (durable queue, auth, audit
log, health checks, structured logs, traces) and to be measured (labelled eval
sets, ablations, throughput benchmarks).

## Principles

- **Measured, not claimed.** Every README number is generated from a result file
  produced by a script in this repo.
- **Typed boundaries.** Every agent returns a validated Pydantic model.
- **Rules before LLM calls** where a rule is enough (routing); bounded revisions,
  bounded concurrency, rate limits and backpressure on every model call.
- **Human in the loop.** Nothing is sent automatically; risky mail is escalated.
- **Private by default.** PII is redacted from logs; spans carry ids and labels,
  never email text; credentials are read at runtime only.

## Now

- Ingestion (.eml, mbox, IMAP), thread reconstruction, quote/signature cleanup
- Hybrid retrieval with citations; classifier → router → retrieval → drafter ⇄
  critic → approval queue / escalation (LangGraph)
- FastAPI service with API-key auth, review UI, durable queue, audit log
- Eval harness: synthetic + public labelled sets, LLM-as-judge, ablations,
  throughput benchmarks

## Next

- Larger LLM evaluation runs: the published full-graph and ablation runs cover
  30 and 15 emails; the commands scale to all 300 with `--limit`
- A second judge from another model family, to measure self-preference bias
- A held-out split for retrieval tuning (dense-only currently beats the hybrid
  fusion on this knowledge base; see `docs/decisions.md`)
- A second, independent labelling pass and inter-annotator agreement
- An Enron-corpus routing benchmark (public internal mail)
- Postgres backend for multi-node deployments (the store and queue are
  SQL-only and keep schema changes additive)
- Gmail OAuth (XOAUTH2) in the IMAP adapter; Microsoft Graph adapter
- Prompt caching of static system prompts on the API provider
- Learning from reviewer edits beyond few-shot examples
