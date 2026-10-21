# Contributing

The full working agreement is in [`AGENTS.md`](AGENTS.md); decisions are logged in
[`docs/decisions.md`](docs/decisions.md).

## Local setup

```bash
uv sync                      # Python 3.12, deps + dev tools
uv run pytest                # offline suite: no network, no secrets, no model
cp .env.example .env         # optional: every setting has a default
```

- Live runs use the signed-in Claude Code CLI (`claude -p`); no API key.
- `uv sync --extra embeddings` adds neural embeddings (fastembed) for retrieval.
- `uv sync --extra anthropic` adds the optional Claude API provider.

## Conventions

- Match the surrounding style; typed Pydantic models at every boundary.
- New logic ships with offline tests. Mock the LLM with `ScriptedProvider`.
- `uv run ruff check . && uv run ruff format --check .` before committing.
- Never commit real email, `.env`, databases or traces.
