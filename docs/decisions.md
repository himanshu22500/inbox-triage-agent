# Decisions

Newest first. Each entry: what was decided, why, and what it costs.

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
