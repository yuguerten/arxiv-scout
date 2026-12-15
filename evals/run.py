"""Run the agent on the evaluation questions: `python -m evals.run --help`.

Exit codes: 0 fine, 1 the agent got worse or every question failed, 2 the
comparison or the run could not be done.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import tempfile
import time
import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from langchain_core.callbacks import UsageMetadataCallbackHandler
from langgraph.types import Command

from app.config import Settings
from app.graph.state import Citation, ResearchTask
from app.models import PaperCandidate
from evals.gate import BaselineMismatch, compare
from evals.metrics import (
    Run,
    Summary,
    citation_problems,
    mentions_rate_limit,
    summarise,
)
from evals.questions import SPLITS, Question, base_id, load_questions
from evals.report import to_markdown

HERE = Path(__file__).parent
BASELINE_FILE = HERE / "baseline.json"
# The limits are shared by all runs: DeepSeek 50 requests and 246k tokens a minute,
# arXiv one request every 3 seconds. More runs at once would only wait or fail.
CONCURRENCY = 2
# A run asks questions, shows its brief, then up to 3 rounds of 3 researchers that
# may each work for 7 minutes. 40 minutes leaves room for slow APIs.
TIMEOUT_SECONDS = 2400.0
MAX_PAUSES = 10  # an agent that keeps asking is stuck
NO_MORE_ANSWERS = "I have no other preference. Please go ahead."
BRIEF_APPROVAL = "OK"
# Throwaway storage, for the app and for its MCP server alike.
EVAL_STORAGE = {
    "checkpoint_backend": "memory",
    "paper_store_backend": "local",
    "library_backend": "memory",
    "indexer_backend": "off",
}


class Pauses:
    """What the agent asked during one run, and what it was told."""

    def __init__(self) -> None:
        self.questions: list[str] = []  # clarifying questions
        self.briefs: list[str] = []  # briefs shown for confirmation

    def __len__(self) -> int:
        return len(self.questions) + len(self.briefs)


async def ask(
    graph: Any, question: Question, config: dict[str, Any]
) -> tuple[dict[str, Any], Pauses]:
    """Run the graph to its end, answering every pause.

    A clarifying question gets the next written answer. A brief to confirm gets
    "OK" and does not use up a written answer.
    """
    pauses = Pauses()
    answers = iter(question.clarification_answers)
    state = await graph.ainvoke({"question": question.question}, config=config)
    while waiting := state.get("__interrupt__"):
        if len(pauses) == MAX_PAUSES:
            raise RuntimeError(f"still asking questions after {MAX_PAUSES} answers")
        value = waiting[0].value
        value = value if isinstance(value, dict) else {"question": str(value)}
        text = str(value.get("question", ""))
        if value.get("type") == "brief":
            pauses.briefs.append(text)
            answer = BRIEF_APPROVAL
        else:
            pauses.questions.append(text)
            answer = next(answers, NO_MORE_ANSWERS)
        state = await graph.ainvoke(Command(resume=answer), config=config)
    return state, pauses


async def run_question(
    graph: Any, question: Question, timeout: float = TIMEOUT_SECONDS
) -> Run:
    """One question to one `Run`. Never raises: a crash is a result too."""
    run = Run(question_id=question.id, question=question.question)
    usage = UsageMetadataCallbackHandler()
    config = {
        "configurable": {"thread_id": f"eval-{question.id}-{uuid.uuid4().hex}"},
        "callbacks": [usage],
    }
    started = time.monotonic()
    try:
        state, pauses = await asyncio.wait_for(ask(graph, question, config), timeout)
        run.clarifying_questions = pauses.questions
        run.briefs = pauses.briefs
        run.status = state.get("status")
        run.report = state.get("report") or ""
        if run.status not in {"complete", "incomplete"} or not run.report.strip():
            raise RuntimeError(f"stopped without a report (status: {run.status})")

        approved = [PaperCandidate.model_validate(p) for p in state.get("approved", [])]
        citations = [Citation.model_validate(c) for c in state.get("citations", [])]
        run.final_papers = {base_id(paper.arxiv_id): paper.title for paper in approved}
        run.candidate_ids = sorted({base_id(i) for i in state.get("candidates", {})})
        run.new_papers_per_round = state.get("new_papers_per_round", [])
        run.citation_count = len(citations)
        run.citation_problems = citation_problems(
            run.report, citations, set(run.final_papers)
        )
        run.warnings = state.get("warnings", [])
        run.kept_ids = sorted({base_id(i) for i in state.get("kept", {})})
        if "research_log" in state:
            log = [ResearchTask.model_validate(t) for t in state["research_log"]]
            run.research_tasks = len(log)
            run.researcher_tool_calls = sum(task.tool_calls for task in log)
    except TimeoutError:
        run.error = f"TimeoutError: no result after {timeout:.0f} seconds"
    except Exception as error:
        run.error = f"{type(error).__name__}: {error}"
    run.seconds = round(time.monotonic() - started, 1)
    if usage.usage_metadata:
        counts = usage.usage_metadata.values()
        run.input_tokens = sum(count["input_tokens"] for count in counts)
        run.output_tokens = sum(count["output_tokens"] for count in counts)
    return run


async def run_all(
    graph: Any, questions: Sequence[Question], concurrency: int = CONCURRENCY
) -> list[Run]:
    slots = asyncio.Semaphore(concurrency)

    async def one(question: Question) -> Run:
        async with slots:
            run = await run_question(graph, question)
        print(f"{question.id}: {run.error or run.status} ({run.seconds:.0f}s)")
        return run

    return await asyncio.gather(*(one(question) for question in questions))


async def run_real_graph(questions: Sequence[Question], concurrency: int) -> list[Run]:
    """Run the app's own graph on throwaway local storage.

    An evaluation must not write to production, and must not find papers that an
    earlier evaluation left in the library.
    """
    from app.factory import open_app_graph

    with tempfile.TemporaryDirectory(prefix="evals-") as data_dir:
        storage = {**EVAL_STORAGE, "data_dir": data_dir}
        # The MCP server is another process that reads the environment and `.env`:
        # environment variables win over `.env`, so it gets the same storage.
        with environment({name.upper(): value for name, value in storage.items()}):
            async with open_app_graph(Settings(**storage)) as graph:
                return await run_all(graph, questions, concurrency)


@contextmanager
def environment(values: dict[str, str]) -> Iterator[None]:
    """Set environment variables, and put the old values back afterwards."""
    old = {name: os.environ.get(name) for name in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for name, value in old.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def select(
    questions: list[Question],
    ids: str | None,
    limit: int | None,
    split: str = "all",
) -> list[Question]:
    if split != "all":
        questions = [question for question in questions if question.split == split]
        if not questions:
            raise ValueError(f"no question in the {split} split")
    if ids:
        wanted = [value.strip() for value in ids.split(",") if value.strip()]
        by_id = {question.id: question for question in questions}
        if unknown := [value for value in wanted if value not in by_id]:
            raise ValueError(f"unknown question ids: {', '.join(unknown)}")
        questions = [by_id[value] for value in dict.fromkeys(wanted)]
    return questions[:limit]


def load_runs(path: Path) -> list[Run]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return [Run.model_validate(run) for run in payload["runs"]]


def save(
    out: Path, questions: Sequence[Question], runs: Sequence[Run], summary: Summary
) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    now = datetime.now(UTC)
    path = out / f"{now:%Y%m%d-%H%M%S-%f}.json"
    payload = {
        "created_at": now.isoformat(),
        "summary": summary.model_dump(),
        "runs": [run.model_dump() for run in runs],
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", "utf-8")
    path.with_suffix(".md").write_text(to_markdown(questions, runs, summary), "utf-8")
    return path


def gate(
    questions: Sequence[Question],
    runs: Sequence[Run],
    baseline: Path,
    allow_missing: bool,
) -> int:
    if not baseline.exists():
        print(f"GATE: no baseline at {baseline}. Nothing was compared.")
        return 0 if allow_missing else 2
    try:
        drops = compare(questions, runs, load_runs(baseline))
    except BaselineMismatch as error:
        print(f"GATE: the baseline has no run of these exact questions: {error}")
        return 2
    limited = sum(mentions_rate_limit(run.error or "") for run in runs)
    if drops and limited:
        print(f"GATE: cannot tell. {limited} runs hit a rate limit; run it again.")
        return 2
    print("GATE: " + ("worse than the baseline" if drops else "passed"))
    for drop in drops:
        print(f"  {drop}")
    return 1 if drops else 0


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m evals.run")
    parser.add_argument("--limit", type=positive_int, help="only the first N questions")
    parser.add_argument("--ids", help="only these question ids, comma-separated")
    parser.add_argument(
        "--split",
        choices=["all", *SPLITS],
        default="all",
        help="only the questions of this split (default: all)",
    )
    parser.add_argument("--concurrency", type=positive_int, default=CONCURRENCY)
    parser.add_argument("--out", type=Path, default=HERE / "results")
    parser.add_argument(
        "--rescore", type=Path, help="score a saved JSON again, without running"
    )
    parser.add_argument(
        "--gate", action="store_true", help="fail if worse than evals/baseline.json"
    )
    parser.add_argument(
        "--allow-missing-baseline",
        action="store_true",
        help="with --gate: exit 0 when there is no baseline yet",
    )
    return parser.parse_args(argv)


def main(
    argv: Sequence[str] | None = None,
    graph: Any = None,
    baseline: Path = BASELINE_FILE,
) -> int:
    args = parse_args(argv)
    try:
        questions = select(load_questions(), args.ids, args.limit, args.split)
        if args.gate and not baseline.exists() and not args.allow_missing_baseline:
            # Say so before paying for a full run that cannot be compared.
            return gate(questions, [], baseline, allow_missing=False)
        if args.rescore:
            ids = {question.id for question in questions}
            runs = [run for run in load_runs(args.rescore) if run.question_id in ids]
        elif graph is not None:
            runs = asyncio.run(run_all(graph, questions, args.concurrency))
        else:
            runs = asyncio.run(run_real_graph(questions, args.concurrency))
    except Exception as error:
        print(f"Could not run: {type(error).__name__}: {error}", file=sys.stderr)
        return 2

    summary = summarise(questions, runs)
    path = save(args.out, questions, runs, summary)
    print(path.with_suffix(".md").read_text(encoding="utf-8"))
    print(f"Saved {path}")
    if all(run.error for run in runs):
        print("Every question failed.", file=sys.stderr)
        return 1
    if args.gate:
        return gate(questions, runs, baseline, args.allow_missing_baseline)
    return 0


if __name__ == "__main__":
    sys.exit(main())
