"""Runs the graph in the background and reports what happens.

A run does not depend on the HTTP connection that started it. If the client
disconnects, the run continues and its result is available with
`GET /research/{thread_id}`. Cancelling would waste the LLM calls already paid for
and leave the thread stuck between two steps.

One process runs a thread from start to finish. If the process stops in the middle, the
thread shows as `failed`; a thread waiting for an answer is not affected. If the run
fails while using an answer, the thread keeps waiting and the answer can be sent again
(LangGraph has saved the first one and uses that).
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import Any, Literal
from uuid import uuid4

from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command
from pydantic import BaseModel, Field

from app.graph.state import Citation
from app.observability import Tracing

logger = logging.getLogger(__name__)

MAX_CONCURRENT_RUNS = 3  # per process; each run spends LLM quota
# A stuck run must not keep its slot forever; research agents need some time.
RUN_TIMEOUT_SECONDS = 40 * 60

PROGRESS_MESSAGES = {
    "clarify": "Understood the question",
    "scout": "Took a first look at the papers",
    "brief": "Wrote the research brief",
    "supervise": "Chose what to research next",
    "research": "Researchers searched and read papers",
    "write": "Wrote the report",
}
COUNTED_FIELDS = ("scouted", "pending", "candidates", "kept", "citations")
QuestionType = Literal["clarification", "brief"]


class ThreadNotFoundError(Exception):
    """No run was ever saved under this id."""


class ThreadNotWaitingError(Exception):
    """The thread is running or finished, so it takes no answer."""


class TooManyRunsError(Exception):
    """All the run slots of this process are taken."""


class ThreadView(BaseModel):
    """What a client can know about a thread, read from its last checkpoint."""

    thread_id: str
    status: Literal["running", "waiting", "complete", "incomplete", "failed"]
    question: str | None = None  # the question or the brief, when waiting
    question_type: QuestionType | None = None  # "brief": approve or correct it
    report: str | None = None
    citations: list[Citation] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


@dataclass(frozen=True)
class Event:
    name: Literal["started", "progress", "clarification", "report", "error"]
    data: dict[str, Any]

    @property
    def is_last(self) -> bool:
        return self.name in ("clarification", "report", "error")


EventQueue = asyncio.Queue[Event]


class ResearchRuns:
    """Starts, resumes and describes the runs of one compiled graph."""

    def __init__(self, graph: CompiledStateGraph, tracing: Tracing) -> None:
        self._graph = graph
        self._tracing = tracing
        self._active: set[str] = set()
        self._tasks: set[asyncio.Task[None]] = set()

    def start(self, question: str) -> EventQueue:
        thread_id = str(uuid4())
        self._reserve(thread_id)
        return self._launch(thread_id, {"question": question})

    async def answer(self, thread_id: str, answer: str) -> EventQueue:
        # Reserve before the first await: two answers sent together must not both run.
        self._reserve(thread_id)
        try:
            view = await self._read(thread_id)
            if view.status != "waiting":
                raise ThreadNotWaitingError
        except BaseException:
            self._active.discard(thread_id)
            raise
        return self._launch(thread_id, Command(resume=answer))

    async def view(self, thread_id: str) -> ThreadView:
        if thread_id in self._active:
            return ThreadView(thread_id=thread_id, status="running")
        return await self._read(thread_id)

    async def close(self) -> None:
        """Stop the runs at shutdown. Their threads will show as `failed`."""
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)

    def _reserve(self, thread_id: str) -> None:
        if thread_id in self._active:
            raise ThreadNotWaitingError
        if len(self._active) >= MAX_CONCURRENT_RUNS:
            raise TooManyRunsError
        self._active.add(thread_id)

    def _launch(self, thread_id: str, graph_input: Any) -> EventQueue:
        events: EventQueue = asyncio.Queue()
        events.put_nowait(Event("started", {"thread_id": thread_id}))
        task = asyncio.create_task(self._run(thread_id, graph_input, events))
        # asyncio only keeps a weak reference to tasks.
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        # Also covers a task cancelled before its first step.
        task.add_done_callback(lambda _: self._active.discard(thread_id))
        return events

    async def _run(self, thread_id: str, graph_input: Any, events: EventQueue) -> None:
        started_at = time.monotonic()
        last = _error_event("The server stopped during the research.")
        try:
            async with asyncio.timeout(RUN_TIMEOUT_SECONDS):
                async for update in self._graph.astream(
                    graph_input,
                    self._tracing.run_config(thread_id),
                    stream_mode="updates",
                ):
                    for node, values in update.items():
                        if node in PROGRESS_MESSAGES:
                            events.put_nowait(_progress_event(node, values or {}))
                last = _last_event(await self._read(thread_id))
        except Exception:
            logger.exception("Run failed", extra={"fields": {"thread_id": thread_id}})
            last = _error_event("The research failed. Please try again.")
        finally:
            seconds = round(time.monotonic() - started_at, 1)
            fields = {"thread_id": thread_id, "result": last.name, "seconds": seconds}
            logger.info("Run ended", extra={"fields": fields})
            # Free the thread first: a client may answer as soon as it reads the event.
            self._active.discard(thread_id)
            events.put_nowait(last)

    async def _read(self, thread_id: str) -> ThreadView:
        config = {"configurable": {"thread_id": thread_id}}
        snapshot = await self._graph.aget_state(config)
        if snapshot.created_at is None:
            raise ThreadNotFoundError
        if snapshot.interrupts:
            value = snapshot.interrupts[0].value
            return ThreadView(
                thread_id=thread_id,
                status="waiting",
                question=value["question"],
                question_type=value.get("type", "clarification"),
            )
        if snapshot.next:  # steps are left but nothing runs them
            return ThreadView(thread_id=thread_id, status="failed")
        values = snapshot.values
        return ThreadView(
            thread_id=thread_id,
            # Never claim "complete" unless the graph said so.
            status="complete" if values.get("status") == "complete" else "incomplete",
            report=values.get("report"),
            citations=values.get("citations", []),
            warnings=values.get("warnings", []),
        )


def _progress_event(node: str, values: dict[str, Any]) -> Event:
    counts = {name: len(values[name]) for name in COUNTED_FIELDS if values.get(name)}
    if "round" in values:
        counts["round"] = values["round"]
    return Event(
        "progress", {"node": node, "message": PROGRESS_MESSAGES[node], "counts": counts}
    )


def _last_event(view: ThreadView) -> Event:
    if view.status == "waiting":
        # A brief to confirm is sent as a question too: the answer resumes both.
        data = {"question": view.question, "type": view.question_type}
        return Event("clarification", data)
    if view.status == "failed":
        return _error_event("The research stopped before the end.")
    return Event(
        "report",
        view.model_dump(
            mode="json", include={"status", "report", "citations", "warnings"}
        ),
    )


def _error_event(message: str) -> Event:
    return Event("error", {"message": message})
