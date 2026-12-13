"""HTTP API of the research agent.

Run it with `uvicorn --factory app.api.main:create_app`.
"""

from __future__ import annotations

import asyncio
import hmac
import json
import secrets
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from typing import Annotated
from uuid import UUID

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.sse import KEEPALIVE_COMMENT, format_sse_event
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel, StringConstraints

from app.api.runs import (
    EventQueue,
    ResearchRuns,
    ThreadNotFoundError,
    ThreadNotWaitingError,
    ThreadView,
    TooManyRunsError,
)
from app.config import Settings, get_settings
from app.observability import Tracing, configure_logging

HEARTBEAT_SECONDS = 15.0  # an AWS load balancer cuts a silent connection after 60 s
MAX_BODY_BYTES = 32 * 1024
PAGE = Path(__file__).with_name("index.html").read_text(encoding="utf-8")

UserText = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)
]


class ResearchRequest(BaseModel):
    question: UserText


class AnswerRequest(BaseModel):
    answer: UserText


bearer = HTTPBearer(auto_error=False)


def get_runs(request: Request) -> ResearchRuns:
    return request.app.state.runs


Runs = Annotated[ResearchRuns, Depends(get_runs)]


def create_app(
    settings: Settings | None = None, graph: CompiledStateGraph | None = None
) -> FastAPI:
    """Build the API. Tests inject a graph; otherwise `app.factory` opens the real one."""
    settings = settings or get_settings()
    token = settings.api_auth_token
    expected = token.get_secret_value().strip().encode() if token else b""
    if not expected and settings.app_env != "local":
        raise RuntimeError("API_AUTH_TOKEN is required when APP_ENV is not local")
    configure_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        async with AsyncExitStack() as stack:
            tracing = Tracing(settings)
            stack.push_async_callback(asyncio.to_thread, tracing.close)
            opened = graph
            if opened is None:
                from app.factory import open_app_graph

                opened = await stack.enter_async_context(open_app_graph(settings))
            app.state.runs = ResearchRuns(opened, tracing)
            # Closed in reverse order: runs, then graph, then the last traces.
            stack.push_async_callback(app.state.runs.close)
            yield

    app = FastAPI(
        title="Literature research agent",
        lifespan=lifespan,
        max_body_size=MAX_BODY_BYTES,
        # The docs page loads scripts from a CDN: keep it off the public demo.
        openapi_url="/openapi.json" if settings.app_env == "local" else None,
        # FastAPI's own spans would become the hidden parents of the Langfuse traces.
        telemetry={"tracing": False, "metrics": False, "logs": False},
    )

    def check_token(
        credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
    ) -> None:
        if not expected:
            return
        given = credentials.credentials.encode() if credentials else b""
        if not hmac.compare_digest(given, expected):
            raise HTTPException(
                401, "Missing or wrong token", {"WWW-Authenticate": "Bearer"}
            )

    protected = [Depends(check_token)]

    @app.post("/research", dependencies=protected, response_class=StreamingResponse)
    async def start_research(body: ResearchRequest, runs: Runs) -> StreamingResponse:
        return _stream(runs.start(body.question))

    @app.post(
        "/research/{thread_id}/answer",
        dependencies=protected,
        response_class=StreamingResponse,
    )
    async def answer_question(
        thread_id: UUID, body: AnswerRequest, runs: Runs
    ) -> StreamingResponse:
        return _stream(await runs.answer(str(thread_id), body.answer))

    @app.get("/research/{thread_id}", dependencies=protected)
    async def read_research(thread_id: UUID, runs: Runs) -> ThreadView:
        return await runs.view(str(thread_id))

    @app.get("/health")
    async def health() -> dict[str, str]:
        """For the load balancer: says only that this process answers."""
        return {"status": "ok"}

    @app.get("/", include_in_schema=False)
    async def page() -> HTMLResponse:
        nonce = secrets.token_urlsafe(16)
        policy = (
            f"default-src 'none'; script-src 'nonce-{nonce}'; "
            f"style-src 'nonce-{nonce}'; connect-src 'self'; "
            "base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
        )
        headers = {
            "Content-Security-Policy": policy,
            "Cache-Control": "no-store",
            "Referrer-Policy": "no-referrer",
        }
        return HTMLResponse(PAGE.replace("{{nonce}}", nonce), headers=headers)

    @app.exception_handler(ThreadNotFoundError)
    async def not_found(request: Request, exc: ThreadNotFoundError) -> JSONResponse:
        return JSONResponse({"detail": "Unknown thread"}, 404)

    @app.exception_handler(ThreadNotWaitingError)
    async def not_waiting(request: Request, exc: ThreadNotWaitingError) -> JSONResponse:
        return JSONResponse({"detail": "This thread is not waiting for an answer"}, 409)

    @app.exception_handler(TooManyRunsError)
    async def too_many(request: Request, exc: TooManyRunsError) -> JSONResponse:
        detail = "Too many researches are running. Try again in a minute."
        return JSONResponse({"detail": detail}, 429, {"Retry-After": "60"})

    return app


def _stream(events: EventQueue) -> StreamingResponse:
    headers = {"Cache-Control": "no-store", "X-Accel-Buffering": "no"}
    return StreamingResponse(
        _encode(events), media_type="text/event-stream", headers=headers
    )


async def _encode(events: EventQueue) -> AsyncIterator[bytes]:
    """Turn events into SSE text, with a comment when nothing happens for a while."""
    while True:
        try:
            event = await asyncio.wait_for(events.get(), HEARTBEAT_SECONDS)
        except TimeoutError:
            yield KEEPALIVE_COMMENT
            continue
        yield format_sse_event(event=event.name, data_str=json.dumps(event.data))
        if event.is_last:
            return
