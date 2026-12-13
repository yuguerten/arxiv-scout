# One image, two commands: the API (default) and `python -m app.indexing`.
# The base images exist for amd64 and arm64, so the same file builds for Fargate ARM64.

FROM python:3.11-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.9.26 /uv /bin/uv
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 UV_PYTHON_DOWNLOADS=never
WORKDIR /srv
# Only the lock files, so a code change does not reinstall the dependencies.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-default-groups --no-install-project

FROM python:3.11-slim
ENV PATH=/srv/.venv/bin:$PATH PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /srv
# .data is only used by the local storage backends.
RUN useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin agent \
    && install -d -o agent -g agent /srv/.data
COPY --from=build /srv/.venv .venv
COPY app app
USER 10001
EXPOSE 8000

# No HEALTHCHECK: the indexer does not serve HTTP. Use GET /health for the API.
# Exec form, so Uvicorn receives SIGTERM itself. It gives open streams 15 seconds, which
# leaves time to flush the traces before ECS kills the container after 30 seconds.
# One worker, because the runs in progress are tracked in the memory of the process.
CMD ["uvicorn", "--factory", "app.api.main:create_app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--no-access-log", "--timeout-graceful-shutdown", "15"]
