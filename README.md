# inbox-triage-agent

A multi-agent RAG system that triages a support inbox: it **classifies** each
email, **routes** it to the right queue, **retrieves** the policy and past
resolutions that apply, **drafts a reply that cites its sources**, and has a
**critic** check the draft for groundedness, PII leakage, tone and policy before
a human approves, edits or rejects it. Every stage is scored against a labelled
evaluation set, and every number in this README comes from a script in this repo.

> **Status: building the MVP.** Nothing below has been measured yet. Every
> figure marked **target** is a goal, not a result. Measured numbers will replace
> them, each with the command, dataset and hardware that produced it.

## Why email triage is hard

- **Long, messy threads.** The question that matters is often three replies
  deep, under quoted history, forwarded headers and signatures. A model that
  reads the raw text answers the wrong message.
- **Ambiguous intent.** "I was charged twice and the thermostat still won't
  connect" is billing *and* technical support. Priority and sentiment change who
  should see it first.
- **Replies must be grounded in policy.** A fluent reply that promises a refund
  outside the refund window is worse than no reply. Every factual claim needs a
  source the reviewer can click.
- **Safety and privacy.** Legal threats, safety hazards and data-deletion requests
  must reach a human. Drafts must never leak another customer's details.
- **It has to be measurable.** Without a labelled set, "the agent seems good" is
  all you can say. This project treats evaluation as a first-class component.

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion
        A[.eml / mbox files] --> N[Normalise + thread<br/>reconstruction]
        I[IMAP / Gmail adapter<br/>credentials from .env] --> N
        N --> C[Strip quoted text<br/>and signatures]
    end

    C --> CL[Classifier<br/>intent, category,<br/>priority, sentiment]
    CL --> R{Router<br/>policy table}
    R -->|spam| S[Spam queue<br/>no reply]
    R -->|queue| RET[Retrieval agent<br/>hybrid BM25 + dense<br/>over policies + past threads]
    RET --> D[Reply drafter<br/>must cite sources]
    D --> CR{Critic / guardrails<br/>groundedness, PII,<br/>tone, policy}
    CR -->|revise| D
    CR -->|pass| Q[Approval queue]
    CR -->|unsafe or<br/>escalated| H[Human escalation]
    H --> Q
    Q -->|approve / edit / reject| FB[(Feedback store)]
    FB -.examples.-> D

    subgraph Observability
        OT[OpenTelemetry span per agent step<br/>latency, LLM calls, tokens]
    end
```

The graph runs on **LangGraph**. Each agent returns a typed **Pydantic** model,
so a malformed LLM reply fails validation instead of flowing downstream. A
**FastAPI** service and a small web UI show the inbox, the triage result, and
the draft with clickable citations, and let a reviewer approve, edit or reject.
Edits and rejections are stored and fed back to the drafter as examples.

## Design decisions

- **LLM calls go through a provider interface.** The default provider runs the
  headless Claude Code CLI (`claude -p`, model `claude-opus-5-5`) locked down:
  no tools, no MCP servers, no hooks, no saved session, prompt on stdin. No API
  key is needed. An optional Anthropic API adapter exists; nothing requires a key.
- **Routing is a rule table, not another LLM call.** The classifier produces
  typed labels and flags (legal threat, safety issue, wants a human, high-value
  dispute, chargeback threat); the router maps them to a queue with a small,
  auditable policy. Spending an LLM call where a rule is enough adds latency,
  cost and variance.
- **Hybrid retrieval with citations.** BM25 catches exact terms (order numbers,
  plan names, error codes); dense vectors catch paraphrase. Results are fused
  with reciprocal rank fusion, and every chunk carries a stable citation id.
- **The critic can say no.** It sends a draft back for one revision, or escalates
  to a human when the problem can't be fixed by rewording. PII checks combine
  deterministic pattern matching with the LLM review.
- **Offline tests, live evals.** The test suite mocks every LLM and network call
  (it runs in CI with no secrets). The eval harness runs the real models on a
  small labelled set and writes a JSON report that the README numbers come from.
- **Public or synthetic data only.** The knowledge base and the labelled emails
  are for a fictional company. No real mailbox is ever read in tests, fixtures,
  evals or logs.

## Evaluation

| Metric | Value | Status |
|---|---|---|
| Category accuracy / macro-F1 | — | target: ≥ 0.85 / ≥ 0.80 |
| Routing accuracy | — | target: ≥ 0.85 |
| Draft groundedness (LLM-as-judge) | — | target: ≥ 0.90 |
| First-touch resolution rate | — | target: ≥ 0.60 |
| Latency and LLM calls per email | — | target: ≤ 5 calls |

These are targets. They will be replaced with measured values, the command that
produced them, the dataset and the hardware.

## Roadmap

- [ ] Ingestion: `.eml` / mbox loader, IMAP adapter, thread reconstruction, cleanup
- [ ] Knowledge base and hybrid retrieval with citations
- [ ] Agent graph: classifier, router, retrieval, drafter, critic, escalation
- [ ] FastAPI service and review UI with a feedback loop
- [ ] OpenTelemetry tracing and per-email cost accounting
- [ ] Labelled evaluation set and eval harness; measured results in this README
- [ ] Later: an Enron-corpus routing benchmark, active learning from reviewer edits

## Licence

MIT (code). Dataset licence and provenance will be documented with the dataset.
