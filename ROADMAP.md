# Roadmap

## What this is for

A working, measured example of a multi-agent RAG system on a real-shaped problem:
support-inbox triage. The bar is "a reviewer can run it, read the code, and trust
the numbers", not feature count.

## Principles

- **Measured, not claimed.** Every README number is reproducible from a script.
- **Typed boundaries.** Every agent returns a validated Pydantic model.
- **Cheap where it can be.** Rules before LLM calls (routing); bounded revisions;
  bounded concurrency.
- **Human in the loop.** Nothing is sent automatically; risky mail is escalated.
- **Private by default.** Synthetic or public data only; credentials at runtime.

## MVP (in progress)

- Ingestion (.eml, mbox, IMAP), thread reconstruction, quote/signature cleanup
- Knowledge base + hybrid retrieval with citations
- Agent graph: classifier → router → retrieval → drafter ⇄ critic → queue/escalation
- FastAPI service + review UI; edits/rejections feed back as examples
- OpenTelemetry spans; per-email latency, LLM calls and tokens
- Labelled synthetic dataset + eval harness; measured README numbers

## Next

- A second, independent labelling pass and inter-annotator agreement
- An Enron-corpus routing benchmark (public data, internal-mail routing)
- Prompt caching of the static system prompts on the API provider
- Learning from reviewer edits beyond few-shot examples (retrieval of corrections)
- Streaming the UI's triage progress (server-sent events)
