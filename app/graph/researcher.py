"""A researcher: a tool-calling agent that works on one assignment.

The model decides which tools to call and when to stop. Code keeps it safe:
- it can only keep a paper that a tool really returned, inside the period;
- the same call twice gets "already done" instead of a second search;
- old tool results are cleared to save tokens, and code adds short notes of what
  was searched, seen and kept, so the model does not lose track;
- tool calls, model calls and time are limited.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from langchain.agents import create_agent
from langchain.agents.middleware import (
    AgentMiddleware,
    ClearToolUsesEdit,
    ContextEditingMiddleware,
    ModelCallLimitMiddleware,
    ModelFallbackMiddleware,
    ModelRequest,
    ModelResponse,
    ToolCallLimitMiddleware,
    ToolCallRequest,
)
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool, tool
from langgraph.types import Command

from app.config import Settings
from app.graph import prompts
from app.graph.prompts import as_data
from app.graph.state import KeptPaper, ResearchBrief, ResearchTask
from app.models import PaperCandidate, Passage, Period
from app.research.paper_tools import paper_from_json
from app.tools.arxiv import without_version

logger = logging.getLogger(__name__)

AGENT_TOOLS = ("keep_paper", "finish")
BUDGET_SPENT = (
    "Search budget spent: no more searches. Keep the papers you need with "
    "keep_paper, then call finish."
)
READS_SPENT = (
    "Reading budget spent: no more read_paper calls. Judge the other papers "
    "from their abstracts, keep the ones that help, then finish."
)
KEEP_REMINDER = (
    "\n\nReminder from the system: {calls} tool calls and no paper kept yet. "
    "Call keep_paper now for every paper above or before that helps (you can "
    "change its relevance later), then go on."
)
# Room left after the search budget for keep_paper and finish calls.
AFTER_BUDGET_CALLS = 15
# After this many calls without a kept paper, every result carries a reminder.
REMIND_AFTER_CALLS = 6
# Every model call resends the whole conversation, and all calls share the API's
# tokens per minute. Above this size, old tool results are replaced by a short note;
# the last ones stay, and so do keep_paper and finish.
CLEAR_RESULTS_ABOVE_TOKENS = 12_000
RESULTS_KEPT = 3
CLEARED = "[old result removed to save space; the papers you kept are safe]"
# Notes list at most this many seen papers, the latest first: each costs ~20 tokens.
NOTES_MAX_SEEN = 80
NOTES_TITLE_CHARS = 70
ALREADY_DONE = (
    "You already made this exact call. Change the terms or the tool, or keep papers "
    "and finish."
)


@dataclass
class Notebook:
    """What one researcher has seen and chosen. Lives for one assignment."""

    topic: str
    period: Period
    seen: dict[str, PaperCandidate] = field(default_factory=dict)
    kept: dict[str, KeptPaper] = field(default_factory=dict)
    passages: dict[str, list[Passage]] = field(default_factory=dict)
    calls: set[str] = field(default_factory=set)
    searches: list[str] = field(default_factory=list)
    tool_calls: int = 0
    summary: str = ""
    finished: bool = False

    def record(self, result: dict[str, Any]) -> None:
        for item in result.get("papers") or []:
            paper = paper_from_json(item)
            if paper is not None:
                key = without_version(paper.arxiv_id)
                known = self.seen.get(key)
                if known is None or (known.citation_count is None):
                    self.seen[key] = paper.model_copy(update={"arxiv_id": key})
        for item in result.get("passages") or []:
            try:
                key = without_version(str(item["arxiv_id"]))
                passage = Passage(
                    arxiv_id=key,
                    title=str(item.get("title", "")),
                    text=str(item["text"]),
                    index=int(item.get("passage", 0)),
                )
            except (KeyError, ValueError, TypeError):
                continue
            known = self.passages.setdefault(key, [])
            if all(p.index != passage.index for p in known):
                known.append(passage)

    def notes(self) -> str:
        """A short record of the research so far, written by code for the model."""
        lines = [
            "Your notes, written by the system (older tool results were removed "
            "to save space; these notes keep track of them):",
            f"Calls already made ({len(self.searches)}):",
            *(f"- {s}" for s in self.searches),
            f"Papers kept ({len(self.kept)}):",
            *(f"- {k.arxiv_id} ({k.relevance})" for k in self.kept.values()),
        ]
        others = [p for key, p in self.seen.items() if key not in self.kept]
        shown = others[::-1][:NOTES_MAX_SEEN]
        lines.append(f"Papers seen and not kept ({len(others)}, latest first):")
        for paper in shown:
            year = paper.published_at.year if paper.published_at else "?"
            lines.append(
                f"- {paper.arxiv_id} ({year}) {paper.title[:NOTES_TITLE_CHARS]}"
            )
        if len(others) > len(shown):
            lines.append(f"- and {len(others) - len(shown)} older ones")
        lines.append(
            "You can keep any of these by ID. Do not search again for what is here."
        )
        return "\n".join(lines)


def result_text(content: Any) -> str:
    """Tool results come as a string or as a list of content blocks."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in content
        )
    return str(content)


def parse_result(content: Any) -> dict[str, Any]:
    try:
        value = json.loads(result_text(content))
    except (ValueError, TypeError):
        return {}
    return value if isinstance(value, dict) else {}


class NotebookMiddleware(AgentMiddleware):
    """Records the papers each tool returns, refuses repeated calls, and keeps
    the search budget. keep_paper and finish never count against it, so a
    researcher that runs out of searches can still keep papers and sum up."""

    def __init__(
        self, notebook: Notebook, search_budget: int, read_budget: int
    ) -> None:
        super().__init__()
        self.notebook = notebook
        self.search_budget = search_budget
        self.read_budget = read_budget
        self.reads = 0

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        call = request.tool_call
        if call["name"] in AGENT_TOOLS:
            return await handler(request)
        key = call["name"] + json.dumps(call.get("args", {}), sort_keys=True).lower()
        if key in self.notebook.calls:
            return ToolMessage(ALREADY_DONE, tool_call_id=call["id"], name=call["name"])
        if self.notebook.tool_calls >= self.search_budget:
            return ToolMessage(BUDGET_SPENT, tool_call_id=call["id"], name=call["name"])
        if call["name"] == "read_paper":
            if self.reads >= self.read_budget:
                return ToolMessage(
                    READS_SPENT, tool_call_id=call["id"], name=call["name"]
                )
            self.reads += 1
        self.notebook.calls.add(key)
        self.notebook.searches.append(
            call["name"] + " " + json.dumps(call.get("args", {}), ensure_ascii=False)
        )
        self.notebook.tool_calls += 1
        result = await handler(request)
        if not isinstance(result, ToolMessage):
            return result
        self.notebook.record(parse_result(result.content))
        calls = self.notebook.tool_calls
        if not self.notebook.kept and calls >= REMIND_AFTER_CALLS:
            reminder = KEEP_REMINDER.format(calls=calls)
            result = result.model_copy(
                update={"content": result_text(result.content) + reminder}
            )
        return result


class NotesMiddleware(AgentMiddleware):
    """Once old tool results are cleared, adds the notebook's notes at the end of
    what the model gets. At the end, so the start of the request, which the API
    caches, stays the same. Must come after ContextEditingMiddleware."""

    def __init__(self, notebook: Notebook) -> None:
        super().__init__()
        self.notebook = notebook

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse | AIMessage:
        cleared = any(
            isinstance(m, ToolMessage) and m.content == CLEARED
            for m in request.messages
        )
        if not cleared:
            return await handler(request)
        notes = HumanMessage(self.notebook.notes())
        return await handler(request.override(messages=[*request.messages, notes]))


def notebook_tools(notebook: Notebook) -> list[BaseTool]:
    @tool
    def keep_paper(
        arxiv_id: str,
        relevance: Literal["direct", "partial", "background"],
        reason: str,
        evidence: str,
    ) -> str:
        """Keep a paper for the report.

        relevance: "direct" when it answers the assignment, "partial" when it
        covers part of it, "background" for foundations. reason: one sentence.
        evidence: the words of the abstract or passage that show it.
        """
        key = without_version(arxiv_id.strip())
        paper = notebook.seen.get(key)
        if paper is None:
            return (
                f"Not kept: {key} was not returned by any tool in this research. "
                "Find it with a search or lookup_titles first."
            )
        if paper.published_at not in notebook.period:
            return (
                f"Not kept: {key} was published on {paper.published_at}, outside "
                f"the period ({notebook.period})."
            )
        notebook.kept[key] = KeptPaper(
            arxiv_id=key,
            relevance=relevance,
            reason=reason,
            evidence=evidence[:600],
            topic=notebook.topic,
        )
        return f"Kept {key}: {paper.title}. {len(notebook.kept)} papers kept."

    @tool(return_direct=True)
    def finish(summary: str) -> str:
        """End the research. summary: what the kept papers show for the
        assignment, citing arXiv IDs, and what could not be found."""
        notebook.summary = summary
        notebook.finished = True
        return "Research finished."

    return [keep_paper, finish]


@dataclass
class ResearchOutcome:
    task: ResearchTask
    seen: dict[str, PaperCandidate]
    kept: dict[str, KeptPaper]
    passages: dict[str, list[Passage]]


async def run_researcher(
    model: BaseChatModel,
    fallback: BaseChatModel | None,
    paper_tools: Sequence[BaseTool],
    brief: ResearchBrief,
    task: ResearchTask,
    settings: Settings,
    config: RunnableConfig | None = None,
    label: str = "researcher",
    already_kept: Sequence[str] = (),
) -> ResearchOutcome:
    notebook = Notebook(topic=task.topic, period=brief.period)
    middleware: list[AgentMiddleware] = [
        NotebookMiddleware(
            notebook,
            settings.researcher_max_tool_calls,
            settings.researcher_max_reads,
        ),
        # Backstop only: the budget above is what normally ends the searching.
        ToolCallLimitMiddleware(
            run_limit=settings.researcher_max_tool_calls + AFTER_BUDGET_CALLS,
            exit_behavior="end",
        ),
        ModelCallLimitMiddleware(
            run_limit=settings.researcher_max_model_calls, exit_behavior="end"
        ),
        ContextEditingMiddleware(
            edits=[
                ClearToolUsesEdit(
                    trigger=CLEAR_RESULTS_ABOVE_TOKENS,
                    keep=RESULTS_KEPT,
                    exclude_tools=AGENT_TOOLS,
                    placeholder=CLEARED,
                )
            ]
        ),
        NotesMiddleware(notebook),
    ]
    if fallback is not None:
        middleware.append(ModelFallbackMiddleware(fallback))
    agent = create_agent(
        model,
        [*paper_tools, *notebook_tools(notebook)],
        system_prompt=prompts.RESEARCHER,
        middleware=middleware,
        name=label,
    )
    assignment = {"topic": task.topic, "instructions": task.instructions}
    message = "\n\n".join(
        [
            as_data("brief", brief.as_text()),
            as_data("assignment", assignment),
            as_data("period", _period_args(brief.period)),
            as_data("already_kept_by_other_researchers", list(already_kept)),
            as_data(
                "budget",
                {
                    "searches": settings.researcher_max_tool_calls,
                    "full_text_reads": settings.researcher_max_reads,
                },
            ),
        ]
    )
    run_config: RunnableConfig = {
        **(config or {}),
        "run_name": label,
        # A safety net only: the call limits above end the run first. One model call
        # is about 5 graph steps (model, tools and the middleware hooks).
        "recursion_limit": 10 * settings.researcher_max_model_calls + 20,
    }
    metadata = dict((config or {}).get("metadata") or {})
    metadata["researcher"] = label
    run_config["metadata"] = metadata

    started = time.monotonic()
    stop_reason = "finished"
    try:
        await asyncio.wait_for(
            agent.ainvoke({"messages": [HumanMessage(message)]}, run_config),
            settings.researcher_timeout_seconds,
        )
        if not notebook.finished:
            stop_reason = "limit reached"
    except TimeoutError:
        stop_reason = "time limit"
    except Exception as error:  # a broken researcher must not stop the others
        logger.exception("Researcher failed on %r", task.topic)
        stop_reason = f"failed: {type(error).__name__}"
    logger.info(
        "Researcher %s: %s after %.0fs, %d tool calls, %d kept",
        label,
        stop_reason,
        time.monotonic() - started,
        notebook.tool_calls,
        len(notebook.kept),
    )
    summary = notebook.summary or _fallback_summary(notebook)
    done = task.model_copy(
        update={
            "summary": summary,
            "kept": list(notebook.kept),
            "tool_calls": notebook.tool_calls,
            "stop_reason": stop_reason,
        }
    )
    return ResearchOutcome(done, notebook.seen, notebook.kept, notebook.passages)


def _period_args(period: Period) -> dict[str, str | None]:
    return {
        "start_date": period.start.isoformat() if period.start else None,
        "end_date": period.end.isoformat() if period.end else None,
    }


def _fallback_summary(notebook: Notebook) -> str:
    if not notebook.kept:
        return "Stopped before finishing; no paper kept."
    lines = [
        f"- {paper.arxiv_id} ({paper.relevance}): {paper.reason}"
        for paper in notebook.kept.values()
    ]
    return "Stopped before finishing. Kept:\n" + "\n".join(lines)
