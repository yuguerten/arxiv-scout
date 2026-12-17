"""Talk to the research agent in the terminal and watch it work.

    uv run python -m app.cli               # interactive: type your questions
    uv run python -m app.cli "a question"  # one question, then exit

It runs the same graph as the web page, with Weaviate as the library and Langfuse
tracing. Under each question it draws a live tree, like a Langfuse trace: every
graph step, every model call (model, tokens, time) and every tool call of the
research agents (arguments, papers found, time), then what the step decided.
Lines from a researcher start with its label, such as [R1.2], in its own color.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import time
import uuid
import warnings
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import UUID

from langchain_core.callbacks import AsyncCallbackHandler
from langchain_core.messages import BaseMessage
from langchain_core.outputs import LLMResult
from langgraph.types import Command
from rich.console import Console
from rich.markdown import Markdown
from rich.padding import Padding
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table
from rich.text import Text

from app.config import Settings, get_settings
from app.factory import open_app_graph
from app.graph.researcher import parse_result, result_text
from app.observability import NOISY_LOGGERS, Tracing

# Steps of the graph shown in the tree. `start` only sets defaults; `ask` and
# `confirm` are shown as the agent's question instead.
SHOWN_NODES = {
    "clarify": "understand the question",
    "scout": "first look at the papers",
    "brief": "write the research brief",
    "supervise": "choose what to research",
    "research": "researchers search and read",
    "write": "write the report",
}
PREVIEW_CHARS = 3000
ARGS_CHARS = 60
ARROW = "\u276f"  # heavy right angle bracket, as in many shells
PLACEHOLDER = "Ask a research question, e.g. How do RAG systems detect hallucinations?"
# One color per researcher, so that parallel researchers can be told apart.
LABEL_COLORS = (
    "bright_cyan",
    "bright_magenta",
    "bright_green",
    "bright_blue",
    "orange1",
    "orchid",
    "turquoise2",
    "gold1",
)
QUESTION_TITLES = {
    "clarification": "Agent asks",
    "brief": "Research brief — reply OK or correct it",
}
ANSWER_HINTS = {
    "clarification": "Your answer (Enter to skip)",
    "brief": "OK to start, or what to change",
}


@dataclass
class Totals:
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    tool_calls: int = 0
    kwh: float = 0.0
    kg_co2: float = 0.0


@dataclass
class LlmCall:
    started: float
    model: str
    node: str
    label: str = ""  # the researcher's label, if a researcher made the call
    messages: list[BaseMessage] = field(default_factory=list)


@dataclass
class ToolCall:
    started: float
    name: str
    args: dict[str, Any]
    label: str = ""


class View:
    """Draws one run as a tree. Every method runs on the event loop."""

    def __init__(self, console: Console, settings: Settings) -> None:
        self.console = console
        self.settings = settings
        self.details = False
        self.status: Any = None
        self.reset()

    def reset(self) -> None:
        self.started = time.monotonic()
        self.totals = Totals()
        self.node_started = 0.0
        self.titles: dict[str, str] = {}
        self.colors: dict[str, str] = {}
        self.rounds_done = 0
        self.tasks_shown = 0
        self.warnings_shown = 0

    # Steps -------------------------------------------------------------

    def node_start(self, node: str) -> None:
        self.node_started = time.monotonic()
        clock = self.node_started - self.started
        self.console.print()
        self.console.print(
            Text.assemble(
                ("◆ ", "bold cyan"),
                (node.upper(), "bold cyan"),
                (f"  {SHOWN_NODES[node]}", "cyan"),
                (f"   at {clock:.1f}s", "dim"),
            )
        )
        self.spin(f"{node}: working")

    def node_end(self, node: str, values: dict[str, Any]) -> None:
        summary = getattr(self, f"_summary_{node}", None)
        if summary is not None:
            summary(values)
        self._warnings(values)
        seconds = time.monotonic() - self.node_started
        self.console.print(Text(f"└─ {node} done in {seconds:.1f}s", style="dim"))
        self.spin("next step")

    def line(self, text: Text | str, label: str = "") -> None:
        body = Text(text) if isinstance(text, str) else text
        self.console.print(Text("│ ", style="dim") + self.tag(label) + body)

    def tag(self, label: str) -> Text:
        """`[R1.2] ` in the researcher's color, or nothing outside a researcher."""
        if not label:
            return Text()
        short = label.split()[0]
        if short not in self.colors:
            self.colors[short] = LABEL_COLORS[len(self.colors) % len(LABEL_COLORS)]
        return Text(f"[{short}] ", style=f"bold {self.colors[short]}")

    def spin(self, message: str) -> None:
        if self.status is not None:
            self.status.update(Text(message, style="dim"))

    def researcher_start(self, label: str) -> None:
        topic = label.split(maxsplit=1)[1] if " " in label else label
        self.line(Text.assemble(("▸ researcher on ", "bold"), topic), label)

    # Model calls -------------------------------------------------------

    def llm_start(self, call: LlmCall) -> None:
        who = call.label.split()[0] if call.label else call.node
        self.spin(f"{who}: waiting for {call.model}")

    def llm_end(self, call: LlmCall, response: LLMResult) -> None:
        seconds = time.monotonic() - call.started
        generation = response.generations[0][0]
        message = getattr(generation, "message", None)
        usage = getattr(message, "usage_metadata", None) or {}
        metadata = getattr(message, "response_metadata", None) or {}
        model = metadata.get("model_name") or call.model
        token_usage = (response.llm_output or {}).get("token_usage") or {}
        impacts = token_usage.get("impacts") or {}
        tokens_in = usage.get("input_tokens", 0)
        tokens_out = usage.get("output_tokens", 0)
        totals = self.totals
        totals.llm_calls += 1
        totals.input_tokens += tokens_in
        totals.output_tokens += tokens_out
        totals.kwh += impacts.get("kWh") or 0.0
        totals.kg_co2 += impacts.get("kgCO2eq") or 0.0
        self.line(
            Text.assemble(
                ("● LLM              ", "bold magenta"),
                (model, "magenta"),
                f"   {tokens_in:,} → {tokens_out:,} tokens",
                (f"   {seconds:.1f}s", "dim"),
            ),
            call.label,
        )
        if self.details:
            for item in call.messages:
                self._show_text(f"input · {item.type}", str(item.content), "blue")
            self._show_text("output", generation.text, "magenta")

    def llm_error(self, call: LlmCall, error: BaseException) -> None:
        self.line(
            Text.assemble(
                ("✗ LLM              ", "bold red"),
                (call.model, "red"),
                (f"   failed: {type(error).__name__}", "red"),
                ("   the fallback model is tried next", "dim"),
            ),
            call.label,
        )

    def _show_text(self, title: str, text: str, color: str) -> None:
        text = _pretty_json(text)
        if len(text) > PREVIEW_CHARS:
            hidden = len(text) - PREVIEW_CHARS
            text = text[:PREVIEW_CHARS] + f"\n… {hidden:,} more characters in Langfuse"
        self.console.print(
            Panel(
                Text(text),
                title=title,
                title_align="left",
                border_style=color,
                padding=(0, 1),
            )
        )

    # Tool calls --------------------------------------------------------

    def tool_start(self, call: ToolCall) -> None:
        who = call.label.split()[0] if call.label else "agent"
        self.spin(f"{who}: {call.name}")

    def tool_end(self, call: ToolCall, output: Any) -> None:
        self.totals.tool_calls += 1
        seconds = time.monotonic() - call.started
        text = result_text(getattr(output, "content", output))
        if call.name == "keep_paper":
            self._keep_line(call, text)
            return
        if call.name == "finish":
            self.line(Text("■ finished", style="bold green"), call.label)
            return
        result, ok = _short_result(text)
        self._tool_line(call, result, seconds, ok)

    def tool_error(self, call: ToolCall, error: BaseException) -> None:
        self.totals.tool_calls += 1
        seconds = time.monotonic() - call.started
        self._tool_line(call, f"error: {type(error).__name__}", seconds, ok=False)

    def _tool_line(self, call: ToolCall, result: str, seconds: float, ok: bool) -> None:
        style = "yellow" if ok else "red"
        self.line(
            Text.assemble(
                ("● ", f"bold {style}"),
                (f"{call.name:<17}", f"bold {style}"),
                _short_args(call.args),
                " → ",
                (result, "" if ok else "red"),
                (f"   {seconds:.1f}s", "dim"),
            ),
            call.label,
        )

    def _keep_line(self, call: ToolCall, text: str) -> None:
        if text.startswith("Kept"):
            arxiv_id = call.args.get("arxiv_id", "?")
            relevance = call.args.get("relevance", "?")
            body = Text(f"✓ keep {arxiv_id} ({relevance})", style="green")
        else:
            body = Text(f"✗ {_short(text, 120)}", style="yellow")
        self.line(body, call.label)

    # What each step decided -------------------------------------------

    def _summary_clarify(self, values: dict[str, Any]) -> None:
        period = values.get("period")
        self.line(
            Text.assemble(("→ question  ", "green"), values.get("refined_question", ""))
        )
        self.line(
            Text.assemble(
                ("→ period    ", "green"),
                str(period) if period else "any date",
                ("   prefer recent ", "green"),
                "yes" if values.get("prefer_recent") else "no",
            )
        )

    def _summary_scout(self, values: dict[str, Any]) -> None:
        scouted = values.get("scouted", [])
        self.line(Text(f"→ {len(scouted)} papers found in a first look", "green"))
        if not scouted:
            return
        table = _table("arXiv", "date", "cites", "title")
        for paper in scouted:
            self.titles[paper.arxiv_id] = paper.title
            cites = "?" if paper.citation_count is None else f"{paper.citation_count:,}"
            table.add_row(
                paper.arxiv_id,
                str(paper.published_at),
                cites,
                _short(paper.title, 80),
            )
        self.console.print(Padding(table, (0, 0, 0, 2)))

    def _summary_brief(self, values: dict[str, Any]) -> None:
        brief = values.get("brief")
        if brief is None:
            self.line(Text("→ no brief written", style="yellow"))
            return
        self.console.print(
            Padding(
                Panel(
                    Text(brief.as_text()),
                    title="Research brief",
                    title_align="left",
                    border_style="green",
                    padding=(0, 1),
                ),
                (0, 0, 0, 2),
            )
        )

    def _summary_supervise(self, values: dict[str, Any]) -> None:
        pending = values.get("pending", [])
        if values.get("supervisor_done") or not pending:
            self.line(Text("→ research complete: go to the report", style="green"))
            return
        number = self.rounds_done + 1
        self.line(Text(f"→ round {number}: {len(pending)} topics assigned", "green"))
        for index, task in enumerate(pending, start=1):
            self.line(
                Text.assemble(("  ", ""), (f"R{number}.{index}  ", "green"), task.topic)
            )

    def _summary_research(self, values: dict[str, Any]) -> None:
        number = values.get("round", self.rounds_done + 1)
        self.rounds_done = number
        log = values.get("research_log", [])
        new = log[self.tasks_shown :]
        self.tasks_shown = len(log)
        if new:
            table = _table("", "topic", "stopped", "tools", "kept")
            for index, task in enumerate(new, start=1):
                label = f"R{number}.{index}"
                table.add_row(
                    self.tag(label),
                    _short(task.topic, 50),
                    task.stop_reason or "?",
                    str(task.tool_calls),
                    ", ".join(task.kept) or "-",
                )
            self.console.print(Padding(table, (0, 0, 0, 2)))
        kept = values.get("kept", {})
        new_papers = (values.get("new_papers_per_round") or [0])[-1]
        new_kept = (values.get("new_kept_per_round") or [0])[-1]
        self.line(
            Text(
                f"→ {len(kept)} papers kept in total ({new_kept} new), "
                f"{new_papers} new papers seen this round",
                "green",
            )
        )

    def _summary_write(self, values: dict[str, Any]) -> None:
        cited = len(values.get("citations", []))
        ranked = len(values.get("approved", []))
        self.line(
            Text(
                f"→ status {values.get('status', '?')}, {ranked} papers given to the "
                f"writer, {cited} cited",
                "green",
            )
        )

    def _warnings(self, values: dict[str, Any]) -> None:
        found = values.get("warnings")
        if found is None:
            return
        for warning in found[self.warnings_shown :]:
            self.line(Text(f"⚠ {warning}", style="yellow"))
        self.warnings_shown = max(self.warnings_shown, len(found))


class Recorder(AsyncCallbackHandler):
    """Gets LangChain's events for graph steps, model calls and tool calls."""

    def __init__(self, view: View) -> None:
        self.view = view
        self.calls: dict[UUID, LlmCall] = {}
        self.tools: dict[UUID, ToolCall] = {}

    async def on_chain_start(
        self,
        serialized: dict[str, Any] | None,
        inputs: Any,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        name = kwargs.get("name")
        label = (metadata or {}).get("researcher")
        if label:
            # Inside a researcher: only its own start is shown, not its steps.
            if name == label:
                self.view.researcher_start(label)
            return
        is_step = any(tag.startswith("graph:step:") for tag in tags or [])
        if is_step and name in SHOWN_NODES:
            self.view.node_start(name)

    async def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[BaseMessage]],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        metadata = metadata or {}
        call = LlmCall(
            started=time.monotonic(),
            model=metadata.get("ls_model_name") or "model",
            node=metadata.get("langgraph_node") or "",
            label=metadata.get("researcher") or "",
            messages=messages[0] if messages else [],
        )
        self.calls[run_id] = call
        self.view.llm_start(call)

    async def on_llm_end(self, response: LLMResult, *, run_id: UUID, **_: Any) -> None:
        call = self.calls.pop(run_id, None)
        if call is not None:
            self.view.llm_end(call, response)

    async def on_llm_error(
        self, error: BaseException, *, run_id: UUID, **_: Any
    ) -> None:
        call = self.calls.pop(run_id, None)
        if call is not None:
            self.view.llm_error(call, error)

    async def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        inputs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        name = (serialized or {}).get("name") or kwargs.get("name") or "tool"
        args = inputs if isinstance(inputs, dict) else parse_result(input_str)
        call = ToolCall(
            started=time.monotonic(),
            name=name,
            args=args,
            label=(metadata or {}).get("researcher") or "",
        )
        self.tools[run_id] = call
        self.view.tool_start(call)

    async def on_tool_end(self, output: Any, *, run_id: UUID, **_: Any) -> None:
        call = self.tools.pop(run_id, None)
        if call is not None:
            self.view.tool_end(call, output)

    async def on_tool_error(
        self, error: BaseException, *, run_id: UUID, **_: Any
    ) -> None:
        call = self.tools.pop(run_id, None)
        if call is not None:
            self.view.tool_error(call, error)


def question_panel(value: dict[str, Any]) -> Panel:
    """The agent's pause: a question, or the research brief to approve."""
    kind = value.get("type", "clarification")
    return Panel(
        Text(str(value.get("question", ""))),
        title=QUESTION_TITLES.get(kind, QUESTION_TITLES["clarification"]),
        title_align="left",
        border_style="bold blue",
        padding=(0, 1),
    )


def _short_args(args: dict[str, Any]) -> str:
    """The arguments that say what a paper tool looked for."""
    parts = []
    for key in ("arxiv_id", "query", "question"):
        if args.get(key):
            value = str(args[key])
            parts.append(value if key == "arxiv_id" else f'"{value}"')
    if args.get("titles"):
        parts.append(f"{len(args['titles'])} titles")
    start, end = args.get("start_date"), args.get("end_date")
    if start and end:
        parts.append(f"{start} to {end}")
    elif start or end:
        parts.append(f"from {start}" if start else f"until {end}")
    return _short(" ".join(parts), ARGS_CHARS) if parts else "-"


def _short_result(text: str) -> tuple[str, bool]:
    """What a paper tool returned, in a few words, and whether it worked."""
    result = parse_result(text)
    if not result:
        return _short(text, 80) or "no result", True
    if result.get("error"):
        return f"error: {_short(str(result['error']), 80)}", False
    parts = []
    if "papers" in result:
        parts.append(f"{len(result['papers'] or [])} papers")
    if "passages" in result:
        parts.append(f"{len(result['passages'] or [])} passages")
    if result.get("warning"):
        parts.append(f"warning: {_short(str(result['warning']), 110)}")
    elif result.get("note"):
        parts.append(f"note: {_short(str(result['note']), 60)}")
    return ", ".join(parts) or "nothing", True


def _table(*columns: str) -> Table:
    table = Table(*columns, box=None, padding=(0, 1), header_style="dim")
    table.columns[-1].overflow = "fold"
    return table


def _short(text: str, width: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= width else text[: width - 1] + "…"


def _pretty_json(text: str) -> str:
    try:
        return json.dumps(json.loads(text), indent=2, ensure_ascii=False)
    except (ValueError, TypeError):
        return text


def _check_services(settings: Settings, tracing: Any) -> list[str]:
    problems = []
    if settings.library_backend != "weaviate":
        problems.append("LIBRARY_BACKEND must be weaviate in .env")
    if not settings.weaviate_url:
        problems.append("WEAVIATE_URL is missing in .env")
    if not tracing.enabled:
        problems.append("Langfuse keys are missing or wrong in .env")
    return problems


def _setup_logging(settings: Settings, verbose: bool) -> Path:
    """Logs go to a file, so that they never cut through the tree or the prompt."""
    path = Path(settings.data_dir) / "logs" / "cli.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    handlers: list[logging.Handler] = [logging.FileHandler(path, encoding="utf-8")]
    if verbose:
        handlers.append(logging.StreamHandler(sys.stderr))
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=handlers,
        force=True,
    )
    for name in NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)
    return path


def _save(question: str, report: str, settings: Settings) -> Path:
    folder = Path(settings.data_dir) / "reports"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{datetime.now():%Y%m%d-%H%M%S}.md"
    path.write_text(f"# {question}\n\n{report}\n", encoding="utf-8")
    return path


class Input:
    """A prompt with a grey placeholder, or plain `input` outside a terminal."""

    def __init__(self) -> None:
        self._session: Any = None
        if sys.stdin.isatty():
            from prompt_toolkit import PromptSession

            self._session = PromptSession()

    async def ask(self, label: str, placeholder: str) -> str | None:
        """The text typed, or None when the user leaves (Ctrl+D)."""
        try:
            if self._session is None:
                line = await asyncio.to_thread(input, f"{label} {ARROW} ")
                return line.strip()
            from prompt_toolkit.formatted_text import FormattedText

            text = await self._session.prompt_async(
                FormattedText([("ansigreen bold", f"{label} {ARROW} ")]),
                placeholder=FormattedText([("#777777", placeholder)]),
            )
            return text.strip()
        except EOFError:
            return None


HELP = """[bold]Commands[/bold]
  /details   show or hide the full prompt and answer of every model call
  /help      this help
  /quit      leave (or Ctrl+D)
Anything else is a research question."""


class Session:
    def __init__(
        self,
        settings: Settings,
        graph: Any,
        tracing: Tracing,
        view: View,
    ) -> None:
        self.settings = settings
        self.graph = graph
        self.tracing = tracing
        self.view = view
        self.console = view.console
        self.recorder = Recorder(view)
        self.input = Input()

    async def research(self, question: str) -> None:
        view, console = self.view, self.console
        view.reset()
        console.print(Rule(question))
        thread_id = str(uuid.uuid4())
        config = self.tracing.run_config(thread_id)
        config["callbacks"] = [*config["callbacks"], self.recorder]
        graph_input: Any = {"question": question}
        final: dict[str, Any] = {}

        while True:
            waiting_for: dict[str, Any] | None = None
            with console.status(Text("starting", style="dim")) as status:
                view.status = status
                try:
                    async for update in self.graph.astream(
                        graph_input, config, stream_mode="updates"
                    ):
                        for node, values in update.items():
                            if node == "__interrupt__":
                                waiting_for = values[0].value
                            elif node in SHOWN_NODES:
                                view.node_end(node, values or {})
                                if node == "write":
                                    final = values
                finally:
                    view.status = None
            if waiting_for is None:
                break
            console.print()
            console.print(question_panel(waiting_for))
            kind = waiting_for.get("type", "clarification")
            hint = ANSWER_HINTS.get(kind, ANSWER_HINTS["clarification"])
            answer = await self.input.ask("You", hint)
            graph_input = Command(resume=answer or "")

        self._finish(question, thread_id, final)

    def _finish(self, question: str, thread_id: str, final: dict[str, Any]) -> None:
        console, totals = self.console, self.view.totals
        report = final.get("report", "")
        if report:
            console.print()
            console.print(
                Panel(
                    Markdown(report),
                    title=f"Report · {final.get('status', '?')}",
                    title_align="left",
                    border_style="green",
                    padding=(1, 2),
                )
            )
        seconds = time.monotonic() - self.view.started
        line = (
            f"{seconds:.0f}s · {totals.llm_calls} model calls · "
            f"{totals.input_tokens:,} → {totals.output_tokens:,} tokens · "
            f"{totals.tool_calls} tool calls"
        )
        if totals.kwh:
            line += f" · {totals.kwh * 1000:.1f} Wh · {totals.kg_co2 * 1000:.2f} g CO₂"
        console.print(Text(line, style="dim"))
        url = self.tracing.last_trace_url()
        if url:
            project = url.split("/traces/")[0]
            session_url = f"{project}/sessions/{thread_id}"
            console.print(Text.assemble(("Langfuse  ", "dim"), session_url))
        if report:
            path = _save(question, report, self.settings)
            console.print(Text.assemble(("Saved     ", "dim"), str(path)))

    def banner(self) -> None:
        settings = self.settings
        rows = Table.grid(padding=(0, 2))
        rows.add_row(
            Text("model", style="dim"),
            f"{settings.llm_model}  (fallback {settings.llm_fallback_model})",
        )
        rows.add_row(
            Text("tools", style="dim"),
            "MCP server papers: arXiv, OpenAlex, Weaviate library",
        )
        rows.add_row(Text("tracing", style="dim"), "Langfuse")
        rows.add_row(
            Text("graph", style="dim"),
            "clarify ⇄ ask → scout → brief ⇄ you → supervisor ⇄ researchers → write",
        )
        self.console.print(
            Panel(
                rows,
                title="[bold]Literature research agent[/bold]",
                subtitle="/help for commands",
                title_align="left",
                border_style="cyan",
                padding=(0, 1),
            )
        )

    async def loop(self) -> None:
        while True:
            self.console.print()
            try:
                text = await self.input.ask("You", PLACEHOLDER)
            except KeyboardInterrupt:
                continue
            if text is None or text in {"/quit", "/exit"}:
                return
            if not text:
                continue
            if text == "/help":
                self.console.print(HELP)
            elif text == "/details":
                self.view.details = not self.view.details
                state = "on" if self.view.details else "off"
                self.console.print(Text(f"Full prompts and answers: {state}", "dim"))
            elif text.startswith("/"):
                self.console.print(Text("Unknown command. Type /help.", "yellow"))
            else:
                await self.research(text)


async def run(question: str | None, verbose: bool, details: bool) -> int:
    settings = get_settings()
    log_path = _setup_logging(settings, verbose)
    console = Console(highlight=False)
    tracing = Tracing(settings)
    problems = _check_services(settings, tracing)
    if problems:
        for problem in problems:
            console.print(Text.assemble(("Cannot start: ", "red"), problem))
        return 2
    view = View(console, settings)
    view.details = details
    try:
        async with open_app_graph(settings) as graph:
            session = Session(settings, graph, tracing, view)
            session.banner()
            if question:
                await session.research(question)
            else:
                await session.loop()
            console.print(Text("Finishing: adding the last papers to Weaviate…", "dim"))
    finally:
        await asyncio.to_thread(tracing.close)
    mcp_log = Path(settings.data_dir) / "logs" / "mcp.log"
    console.print(Text(f"Logs: {log_path} · MCP server: {mcp_log}", style="dim"))
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("question", nargs="*", help="ask one question, then exit")
    parser.add_argument(
        "-d", "--details", action="store_true", help="show full prompts and answers"
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="print the logs here too"
    )
    args = parser.parse_args()
    # The LLM client leaves its connections open at exit: harmless, but noisy.
    warnings.filterwarnings("ignore", category=ResourceWarning)
    question = " ".join(args.question).strip() or None
    try:
        sys.exit(asyncio.run(run(question, args.verbose, args.details)))
    except KeyboardInterrupt:
        sys.exit("\nStopped.")


if __name__ == "__main__":
    main()
