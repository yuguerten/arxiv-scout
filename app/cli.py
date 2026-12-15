"""Talk to the research agent in the terminal and watch it work.

    uv run python -m app.cli               # interactive: type your questions
    uv run python -m app.cli "a question"  # one question, then exit

It runs the same graph as the web page, with Weaviate as the library and Langfuse
tracing. Under each question it draws a live tree, like a Langfuse trace: every
graph step, every model call (model, tokens, time) and every call to arXiv,
Weaviate and Semantic Scholar, then what the step decided.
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
from collections.abc import Callable
from dataclasses import dataclass, field, replace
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
from app.observability import NOISY_LOGGERS, Tracing
from app.ports import Deps

# Steps of the graph shown in the tree. `start` only sets defaults; `ask` is
# shown as the agent's question instead.
SHOWN_NODES = {
    "clarify": "understand the question",
    "plan": "choose searches",
    "search": "find papers",
    "grade": "judge and rank papers",
    "write": "write the report",
}
PREVIEW_CHARS = 3000
ARROW = "\u276f"  # heavy right angle bracket, as in many shells
PLACEHOLDER = "Ask a research question, e.g. How do RAG systems detect hallucinations?"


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
    messages: list[BaseMessage] = field(default_factory=list)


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
        self.seen_papers: set[str] = set()
        self.seen_grades: set[str] = set()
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

    def line(self, text: Text | str) -> None:
        body = Text(text) if isinstance(text, str) else text
        self.console.print(Text("│ ", style="dim") + body)

    def spin(self, message: str) -> None:
        if self.status is not None:
            self.status.update(Text(message, style="dim"))

    # Model calls -------------------------------------------------------

    def llm_start(self, call: LlmCall) -> None:
        self.spin(f"{call.node}: waiting for {call.model}")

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
            )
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
            )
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

    # Outside services --------------------------------------------------

    def tool(self, service: str, text: str, seconds: float, ok: bool = True) -> None:
        self.totals.tool_calls += 1
        style = "yellow" if ok else "red"
        self.line(
            Text.assemble(
                ("● ", f"bold {style}"),
                (f"{service:<17}", f"bold {style}"),
                (text, "" if ok else "red"),
                (f"   {seconds:.1f}s", "dim"),
            )
        )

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

    def _summary_plan(self, values: dict[str, Any]) -> None:
        queries = values.get("queries", [])
        titles = values.get("titles", [])
        if not queries and not titles:
            self.line(Text("→ nothing new to try: go to the report", style="green"))
            return
        self.line(Text(f"→ round {values.get('round', '?')}", style="green"))
        for query in queries:
            self.line(Text.assemble(("  query  ", "green"), query))
        for title in titles:
            self.line(Text.assemble(("  title  ", "green"), title))

    def _summary_search(self, values: dict[str, Any]) -> None:
        candidates = values.get("candidates", {})
        passages = values.get("passages", {})
        well_known = set(values.get("well_known", []))
        new = [key for key in candidates if key not in self.seen_papers]
        self.line(Text(f"→ {len(new)} new papers, {len(candidates)} in total", "green"))
        if not new:
            return
        table = _table("arXiv", "date", "cites", "found by", "title")
        for key in new:
            paper = candidates[key]
            self.seen_papers.add(key)
            self.titles[key] = paper.title
            if key in passages:
                found_by = "library"
            elif key in well_known:
                found_by = "known title"
            else:
                found_by = "arXiv"
            cites = "?" if paper.citation_count is None else f"{paper.citation_count:,}"
            table.add_row(
                key, str(paper.published_at), cites, found_by, _short(paper.title, 70)
            )
        self.console.print(Padding(table, (0, 0, 0, 2)))

    def _summary_grade(self, values: dict[str, Any]) -> None:
        grades = values.get("grades", {})
        new = [key for key in grades if key not in self.seen_grades]
        if new:
            table = _table("", "score", "title", "reason")
            for key in sorted(new, key=lambda k: -grades[k].score):
                grade = grades[key]
                self.seen_grades.add(key)
                mark = Text("✓", "green") if grade.relevant else Text("✗", "red")
                table.add_row(
                    mark,
                    f"{grade.score:.2f}",
                    _short(self.titles.get(key, key), 50),
                    _short(grade.reason, 70),
                )
            self.console.print(Padding(table, (0, 0, 0, 2)))
        approved = values.get("approved", [])
        settings = self.settings
        self.line(
            Text(
                f"→ kept {len(approved)} of {settings.max_papers} wanted "
                f"(runs {settings.min_rounds} to {settings.max_rounds} rounds)",
                "green",
            )
        )
        if approved:
            table = _table("#", "final", "relevance", "cites", "title")
            for number, paper in enumerate(approved, start=1):
                cites = paper.citation_count
                table.add_row(
                    str(number),
                    f"{paper.final_score:.2f}",
                    f"{paper.relevance_score:.2f}",
                    "?" if cites is None else f"{cites:,}",
                    _short(paper.title, 70),
                )
            self.console.print(Padding(table, (0, 0, 0, 2)))
        for gap in values.get("gaps", []):
            self.line(Text.assemble(("  missing  ", "green"), gap))

    def _summary_write(self, values: dict[str, Any]) -> None:
        cited = len(values.get("citations", []))
        self.line(
            Text(f"→ status {values.get('status', '?')}, {cited} papers cited", "green")
        )

    def _warnings(self, values: dict[str, Any]) -> None:
        found = values.get("warnings")
        if found is None:
            return
        for warning in found[self.warnings_shown :]:
            self.line(Text(f"⚠ {warning}", style="yellow"))
        self.warnings_shown = max(self.warnings_shown, len(found))


class Recorder(AsyncCallbackHandler):
    """Gets LangChain's events for graph steps and model calls."""

    def __init__(self, view: View) -> None:
        self.view = view
        self.calls: dict[UUID, LlmCall] = {}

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


class Spy:
    """Stands in for a part of the agent and reports the calls it watches."""

    def __init__(
        self,
        target: Any,
        view: View,
        service: str,
        describe: dict[str, Callable[[tuple, Any], str]],
    ) -> None:
        self._target = target
        self._view = view
        self._service = service
        self._describe = describe

    def __getattr__(self, name: str) -> Any:
        attribute = getattr(self._target, name)
        describe = self._describe.get(name)
        if describe is None:
            return attribute

        async def watched(*args: Any, **kwargs: Any) -> Any:
            started = time.monotonic()
            try:
                result = await attribute(*args, **kwargs)
            except Exception as error:
                seconds = time.monotonic() - started
                text = f"failed: {type(error).__name__}"
                self._view.tool(self._service, text, seconds, ok=False)
                raise
            seconds = time.monotonic() - started
            self._view.tool(self._service, describe(args, result), seconds)
            return result

        return watched


def watch(view: View) -> Callable[[Deps], Deps]:
    """Wrap the outside services so that each call shows in the tree."""

    def wrap(deps: Deps) -> Deps:
        return replace(
            deps,
            papers=Spy(
                deps.papers,
                view,
                "arXiv",
                {
                    "search": lambda a, r: f'search "{a[0]}" → {len(r)} papers',
                    "find_titles": lambda a, r: (
                        f"look up {len(a[0])} titles → {len(r)} exist"
                    ),
                },
            ),
            library=Spy(
                deps.library,
                view,
                "Weaviate",
                {
                    "search": lambda a, r: (
                        f'hybrid search "{a[0]}" → {len(r)} passages '
                        f"from {len({p.arxiv_id for p in r})} papers"
                    ),
                },
            ),
            citations=Spy(
                deps.citations,
                view,
                "Semantic Scholar",
                {
                    "enrich": lambda a, r: (
                        f"citation counts for {len(a[0])} papers → "
                        f"{sum(p.citation_count is not None for p in r)} found"
                    ),
                },
            ),
            indexer=Spy(
                deps.indexer,
                view,
                "Indexer",
                {
                    "submit": lambda a, r: (
                        f"{len(a[0])} new papers go into Weaviate in the background"
                    ),
                },
            ),
        )

    return wrap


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
            waiting_for = None
            with console.status(Text("starting", style="dim")) as status:
                view.status = status
                try:
                    async for update in self.graph.astream(
                        graph_input, config, stream_mode="updates"
                    ):
                        for node, values in update.items():
                            if node == "__interrupt__":
                                waiting_for = values[0].value["question"]
                            elif node in SHOWN_NODES:
                                view.node_end(node, values or {})
                                if node == "write":
                                    final = values
                finally:
                    view.status = None
            if waiting_for is None:
                break
            console.print()
            console.print(
                Panel(
                    Text(waiting_for),
                    title="Agent asks",
                    title_align="left",
                    border_style="bold blue",
                    padding=(0, 1),
                )
            )
            answer = await self.input.ask("You", "Your answer (Enter to skip)")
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
            f"{totals.tool_calls} service calls"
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
        rows.add_row(Text("library", style="dim"), "Weaviate")
        rows.add_row(Text("tracing", style="dim"), "Langfuse")
        rows.add_row(
            Text("graph", style="dim"),
            "clarify ⇄ ask → plan → search → grade → plan again or write",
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
        async with open_app_graph(settings, wrap=watch(view)) as graph:
            session = Session(settings, graph, tracing, view)
            session.banner()
            if question:
                await session.research(question)
            else:
                await session.loop()
            console.print(Text("Finishing: adding the last papers to Weaviate…", "dim"))
    finally:
        await asyncio.to_thread(tracing.close)
    console.print(Text(f"Logs: {log_path}", style="dim"))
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
