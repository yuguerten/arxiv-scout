"""Run one research in the terminal and watch every step.

    uv run python -m app.cli "your question"
    uv run python -m app.cli              # asks for the question

It runs the same graph as the API, with Weaviate as the library and Langfuse
tracing, and prints what each step decided: queries, papers found, grades,
the kept papers and the report.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
import time
import uuid
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any

from langgraph.types import Command

from app.config import Settings, get_settings
from app.factory import open_app_graph
from app.observability import NOISY_LOGGERS, Tracing

LINE = "─" * 72


class Printer:
    """Turns graph updates into readable lines. Remembers what it already showed."""

    def __init__(self, started: float) -> None:
        self.started = started
        self.seen_papers: set[str] = set()
        self.seen_grades: set[str] = set()
        self.warnings_shown = 0
        self.titles: dict[str, str] = {}

    def step(self, name: str) -> None:
        seconds = time.monotonic() - self.started
        print(f"\n{LINE}\n[{seconds:6.1f}s] {name}\n{LINE}")

    def show(self, node: str, values: dict[str, Any]) -> None:
        handler = getattr(self, f"_{node}", None)
        if handler is not None:
            handler(values)
        self._warnings(values)

    def _clarify(self, values: dict[str, Any]) -> None:
        self.step("CLARIFY · the model restates the question")
        print(f"Refined question: {values.get('refined_question', '')}")
        period = values.get("period")
        print(f"Period:           {period if period else 'any date'}")
        print(f"Prefer recent:    {values.get('prefer_recent', False)}")

    def _ask(self, values: dict[str, Any]) -> None:
        answered = values.get("clarifications", [])
        if answered:
            print(f"Your answer is recorded: {answered[-1].answer}")

    def _plan(self, values: dict[str, Any]) -> None:
        self.step(f"PLAN · round {values.get('round', '?')}")
        queries = values.get("queries", [])
        titles = values.get("titles", [])
        if not queries and not titles:
            print("No new query to try: going to the report.")
        for query in queries:
            print(f"  query:      {query}")
        for title in titles:
            print(f"  well-known: {title}")

    def _search(self, values: dict[str, Any]) -> None:
        self.step("SEARCH · arXiv, Weaviate library, Semantic Scholar")
        candidates = values.get("candidates", {})
        passages = values.get("passages", {})
        new = [key for key in candidates if key not in self.seen_papers]
        print(f"{len(new)} new papers ({len(candidates)} in total so far)")
        for key in new:
            paper = candidates[key]
            self.seen_papers.add(key)
            self.titles[key] = paper.title
            cites = "?" if paper.citation_count is None else paper.citation_count
            source = " · from library" if key in passages else ""
            print(
                f"  {key:<12} {paper.published_at}  cites {cites:>5}  "
                f"{_short(paper.title, 60)}{source}"
            )

    def _grade(self, values: dict[str, Any]) -> None:
        self.step("GRADE · code rules, model score, ranking")
        grades = values.get("grades", {})
        for key, grade in grades.items():
            if key in self.seen_grades:
                continue
            self.seen_grades.add(key)
            mark = "✓" if grade.relevant else "✗"
            title = _short(self.titles.get(key, key), 45)
            print(
                f"  {mark} {grade.score:.2f}  {title:<45}  {_short(grade.reason, 60)}"
            )
        approved = values.get("approved", [])
        print(f"\nKept after ranking: {len(approved)}")
        for number, paper in enumerate(approved, start=1):
            print(
                f"  [{number}] final {paper.final_score:.2f}  {_short(paper.title, 60)}"
            )
        gaps = values.get("gaps", [])
        if gaps:
            print("Still missing (feeds the next plan):")
            for gap in gaps:
                print(f"  - {gap}")

    def _write(self, values: dict[str, Any]) -> None:
        self.step(f"WRITE · status {values.get('status', '?')}")
        print(values.get("report", ""))

    def _warnings(self, values: dict[str, Any]) -> None:
        warnings = values.get("warnings")
        if warnings is None:
            return
        for warning in warnings[self.warnings_shown :]:
            print(f"  ! warning: {warning}")
        self.warnings_shown = max(self.warnings_shown, len(warnings))


def _short(text: str, width: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= width else text[: width - 1] + "…"


def _check_services(settings: Settings, tracing: Tracing) -> list[str]:
    problems = []
    if settings.library_backend != "weaviate":
        problems.append("LIBRARY_BACKEND must be weaviate in .env")
    if not settings.weaviate_url:
        problems.append("WEAVIATE_URL is missing in .env")
    if not tracing.enabled:
        problems.append("Langfuse keys are missing or wrong in .env")
    return problems


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.INFO if verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stderr,
        force=True,
    )
    for name in NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)


async def run(question: str, verbose: bool) -> int:
    settings = get_settings()
    _setup_logging(verbose)
    tracing = Tracing(settings)
    problems = _check_services(settings, tracing)
    if problems:
        for problem in problems:
            print(f"Cannot start: {problem}", file=sys.stderr)
        return 2

    thread_id = str(uuid.uuid4())
    config = tracing.run_config(thread_id)
    print(f"Model:    {settings.llm_model} (fallback {settings.llm_fallback_model})")
    print("Library:  Weaviate")
    print(f"Tracing:  Langfuse, session {thread_id}")
    print(f"Question: {question}")

    printer = Printer(time.monotonic())
    graph_input: Any = {"question": question}
    final: dict[str, Any] = {}
    try:
        async with open_app_graph(settings) as graph:
            while True:
                waiting_for = None
                async for update in graph.astream(
                    graph_input, config, stream_mode="updates"
                ):
                    for node, values in update.items():
                        if node == "__interrupt__":
                            waiting_for = values[0].value["question"]
                            continue
                        printer.show(node, values or {})
                        if node == "write":
                            final = values
                if waiting_for is None:
                    break
                printer.step("ASK · the graph is paused until you answer")
                print(waiting_for)
                answer = await asyncio.to_thread(input, "\nYour answer > ")
                graph_input = Command(resume=answer)
            print(f"\n{LINE}\nPapers are being indexed into Weaviate before exit…")
    finally:
        url = tracing.last_trace_url()
        await asyncio.to_thread(tracing.close)

    seconds = time.monotonic() - printer.started
    print(f"\nDone in {seconds:.0f} s.")
    if url:
        print(f"Langfuse trace:   {url}")
        project = url.split("/traces/")[0]
        print(f"Langfuse session: {project}/sessions/{thread_id}")
    if final.get("report"):
        path = _save(question, final["report"], settings)
        print(f"Report saved:     {path}")
    return 0


def _save(question: str, report: str, settings: Settings) -> Path:
    folder = Path(settings.data_dir) / "reports"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{datetime.now():%Y%m%d-%H%M%S}.md"
    path.write_text(f"# {question}\n\n{report}\n", encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("question", nargs="*", help="the research question")
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="show INFO logs too"
    )
    args = parser.parse_args()
    # The LLM client leaves its connections open at exit: harmless, but noisy.
    warnings.filterwarnings("ignore", category=ResourceWarning)
    question = " ".join(args.question).strip()
    if not question:
        question = input("Your research question > ").strip()
    if not question:
        sys.exit("No question given.")
    try:
        sys.exit(asyncio.run(run(question, args.verbose)))
    except KeyboardInterrupt:
        sys.exit("\nStopped.")


if __name__ == "__main__":
    main()
