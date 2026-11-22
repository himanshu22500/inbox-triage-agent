# syntax=docker/dockerfile:1.7
# Multi-stage build: dependencies resolve in a builder with uv; the runtime image
# holds only the virtualenv and runs as an unprivileged user.

ARG PYTHON_VERSION=3.12

FROM python:${PYTHON_VERSION}-slim AS builder
COPY --from=ghcr.io/astral-sh/uv:0.9.11 /uv /uvx /bin/
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never
WORKDIR /app
# Dependencies first (cached layer), then the project itself.
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project --extra anthropic --extra otlp
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-editable --extra anthropic --extra otlp

FROM python:${PYTHON_VERSION}-slim AS runtime
RUN groupadd --system --gid 10001 app \
    && useradd --system --uid 10001 --gid app --home-dir /app --shell /usr/sbin/nologin app \
    && mkdir -p /var/lib/inbox-triage /app/kb \
    && chown -R app:app /var/lib/inbox-triage /app
WORKDIR /app
COPY --from=builder --chown=app:app /app/.venv /app/.venv
ENV PATH="/app/.venv/bin:${PATH}" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    INBOX_TRIAGE_HOST=0.0.0.0 \
    INBOX_TRIAGE_PORT=8000 \
    INBOX_TRIAGE_DB_PATH=/var/lib/inbox-triage/inbox_triage.db \
    INBOX_TRIAGE_KB_DIR=/app/kb \
    INBOX_TRIAGE_LOG_FORMAT=json \
    INBOX_TRIAGE_OTEL_EXPORTER=none
USER app
EXPOSE 8000
VOLUME ["/var/lib/inbox-triage"]
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=3)"]
# SIGTERM -> uvicorn stops accepting, the worker drains in-flight jobs.
STOPSIGNAL SIGTERM
ENTRYPOINT ["inbox-triage"]
CMD ["serve"]
