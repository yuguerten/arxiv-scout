"""Run the agent on the evaluation questions: `python -m evals.run --help`.

Exit codes: 0 fine, 1 the agent got worse or every question failed, 2 the
comparison or the run could not be done.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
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
from app.graph.state import Citation, ResearchBrief, ResearchTask
from app.models import PaperCandidate
from app.observability import Tracing
from evals.gate import BaselineMismatch, compare
from evals.judge import Judge, judge_runs, open_judge, statements_of
from evals.metrics import Summary, citation_problems, mentions_rate_limit, summarise
from evals.questions import SPLITS, Question, base_id, load_questions
from evals.report import to_markdown
from evals.runs import Run

HERE = Path(__file__).parent
BASELINE_FILE = HERE / "baseline.json"
# The limits are shared by all runs: the LLM API counts requests and tokens per
# minute, arXiv takes one request every 3 seconds. More runs at once would only wait or fail.
CONCURRENCY = 2
# A run asks questions, shows its brief, then up to 3 rounds of 3 researchers that
# may each work for 7 minutes. 40 minutes leaves room for slow APIs.
TIMEOUT_SECONDS = 2400.0
MAX_PAUSES = 10  # an agent that keeps asking is stuck
NO_MORE_ANSWERS = "I have no other preference. Please go ahead."
BRIEF_APPROVAL = "OK"
# Throwaway storage, for the app and for its MCP server alike.
EVAL_STORAGE = {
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
    graph: Any, question: Question, config: dict[str, Any], scope_only: bool = False
) -> tuple[dict[str, Any], Pauses]:
    """Run the graph to its end, answering every pause.

    A clarifying question gets the next written answer. A brief to confirm gets
    "OK" and does not use up a written answer. With `scope_only` the run stops there.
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
            if scope_only:
                break
            answer = BRIEF_APPROVAL
        else:
            pauses.questions.append(text)
            answer = next(answers, NO_MORE_ANSWERS)
        state = await graph.ainvoke(Command(resume=answer), config=config)
    return state, pauses


async def run_question(
    graph: Any,
    question: Question,
    timeout: float = TIMEOUT_SECONDS,
    scope_only: bool = False,
    trial: int = 1,
    tracing: Tracing | None = None,
) -> Run:
    """One question to one `Run`. Never raises: a crash is a result too.

    In Langfuse, each question is one session whose traces have the tag "eval".
    """
    run = Run(
        question_id=question.id,
        question=question.question,
        trial=trial,
        scope_only=scope_only,
    )
    usage = UsageMetadataCallbackHandler()
    thread_id = f"eval-{question.id}-{uuid.uuid4().hex}"
    config: dict[str, Any] = {"configurable": {"thread_id": thread_id}}
    if tracing is not None:
        config = {**tracing.run_config(thread_id)}
        config["metadata"] = {
            **config["metadata"],
            "langfuse_trace_name": f"eval {question.id}",
            "langfuse_tags": ["eval"],
        }
    config["callbacks"] = [*config.get("callbacks", []), usage]
    started = time.monotonic()
    try:
        state, pauses = await asyncio.wait_for(
            ask(graph, question, config, scope_only), timeout
        )
        run.clarifying_questions = pauses.questions
        run.briefs = pauses.briefs
        if state.get("brief"):
            run.period = ResearchBrief.model_validate(state["brief"]).period
        if scope_only:
            run.status = "scoped"
        else:
            _read_report(run, state)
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


def _read_report(run: Run, state: dict[str, Any]) -> None:
    run.status = state.get("status")
    run.report = state.get("report") or ""
    if run.status not in {"complete", "incomplete"} or not run.report.strip():
        raise RuntimeError(f"stopped without a report (status: {run.status})")

    approved = [PaperCandidate.model_validate(p) for p in state.get("approved", [])]
    citations = [Citation.model_validate(c) for c in state.get("citations", [])]
    run.final_papers = {base_id(paper.arxiv_id): paper.title for paper in approved}
    run.final_dates = {base_id(p.arxiv_id): p.published_at for p in approved}
    run.cited_ids = [base_id(citation.arxiv_id) for citation in citations]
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


async def run_all(
    graph: Any,
    questions: Sequence[Question],
    concurrency: int = CONCURRENCY,
    trials: int = 1,
    scope_only: bool = False,
    journal: Path | None = None,
    tracing: Tracing | None = None,
) -> list[Run]:
    """Run every question `trials` times. `journal`: where to write each finished run
    at once, so that a computer that stops after five hours loses only one run."""
    slots = asyncio.Semaphore(concurrency)

    async def one(question: Question, trial: int) -> Run:
        async with slots:
            run = await run_question(
                graph,
                question,
                scope_only=scope_only,
                trial=trial,
                tracing=tracing,
            )
        print(f"{question.id}: {run.error or run.status} ({run.seconds:.0f}s)")
        if journal is not None:
            journal.parent.mkdir(parents=True, exist_ok=True)
            with journal.open("a", encoding="utf-8") as file:
                file.write(run.model_dump_json() + "\n")
        return run

    # All questions once, then all again: an early stop still covers every question.
    return await asyncio.gather(
        *(one(q, trial) for trial in range(1, trials + 1) for q in questions)
    )


async def run_real_graph(questions: Sequence[Question], **options: Any) -> list[Run]:
    """Run the app's own graph on throwaway local storage.

    An evaluation must not write to your library, and must not find papers that an
    earlier evaluation left in the library.
    """
    from app.factory import open_app_graph

    with tempfile.TemporaryDirectory(prefix="evals-") as data_dir:
        storage = {**EVAL_STORAGE, "data_dir": data_dir}
        # The MCP server is another process that reads the environment and `.env`:
        # environment variables win over `.env`, so it gets the same storage.
        with environment({name.upper(): value for name, value in storage.items()}):
            settings = Settings(**storage)
            tracing = Tracing(settings)
            try:
                async with open_app_graph(settings) as graph:
                    return await run_all(graph, questions, tracing=tracing, **options)
            finally:
                await asyncio.to_thread(tracing.close)  # send the last traces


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
    quick: bool = False,
) -> list[Question]:
    if split != "all":
        questions = [question for question in questions if question.split == split]
        if not questions:
            raise ValueError(f"no question in the {split} split")
    if quick:
        questions = [question for question in questions if question.quick]
    if ids:
        wanted = [value.strip() for value in ids.split(",") if value.strip()]
        by_id = {question.id: question for question in questions}
        if unknown := [value for value in wanted if value not in by_id]:
            raise ValueError(f"unknown question ids: {', '.join(unknown)}")
        questions = [by_id[value] for value in dict.fromkeys(wanted)]
    return questions[:limit]


def load_runs(path: Path) -> list[Run]:
    """From a results file, or from the journal of an evaluation that was stopped."""
    if path.suffix == ".jsonl":
        lines = path.read_text(encoding="utf-8").splitlines()
        return [Run.model_validate_json(line) for line in lines]
    payload = json.loads(path.read_text(encoding="utf-8"))
    return [Run.model_validate(run) for run in payload["runs"]]


def load_setup(path: Path) -> dict[str, str]:
    """The setup of the old run. Today's code and model did not produce it."""
    if path.suffix == ".jsonl":
        return {"code": "unknown"}
    return json.loads(path.read_text(encoding="utf-8")).get("setup") or {}


def setup() -> dict[str, str]:
    """What produced these runs: two results compare only if this is known."""
    settings = Settings()
    commit = subprocess.run(
        ["git", "describe", "--always", "--dirty"],
        cwd=HERE,
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    return {
        "code": commit or "unknown",
        "model": settings.llm_model,
        "fallback_model": settings.llm_fallback_model or "none",
    }


def save(
    path: Path,
    questions: Sequence[Question],
    runs: Sequence[Run],
    summary: Summary,
    made_with: dict[str, str] | None = None,
) -> None:
    """Write the results as JSON, and the score page next to it as Markdown."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "created_at": datetime.now(UTC).isoformat(),
        "setup": made_with or {},
        "summary": summary.model_dump(mode="json"),
        "runs": [run.model_dump(mode="json") for run in runs],
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", "utf-8")
    page = to_markdown(questions, runs, summary, made_with)
    path.with_suffix(".md").write_text(page, "utf-8")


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
        print(f"GATE: cannot compare with the baseline. {error}")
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
        help="only the questions of this split (default: dev, or all with "
        "--ids or --rescore)",
    )
    parser.add_argument("--quick", action="store_true", help="only the short set")
    parser.add_argument(
        "--trials", type=positive_int, default=1, help="ask each question N times"
    )
    parser.add_argument(
        "--scope-only",
        action="store_true",
        help="stop at the brief: tests only the questions it asks and the period",
    )
    parser.add_argument("--judge", choices=["codex", "api", "none"], default="codex")
    parser.add_argument("--judge-model", help="another model for this judge")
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
    split = args.split or ("all" if args.ids or args.rescore else "dev")
    path = args.out / f"{datetime.now(UTC):%Y%m%d-%H%M%S-%f}.json"
    journal = path.with_suffix(".jsonl")
    judge: Judge | None = None
    try:
        questions = select(load_questions(), args.ids, args.limit, split, args.quick)
        if args.gate and not baseline.exists() and not args.allow_missing_baseline:
            # Say so before paying for a full run that cannot be compared.
            return gate(questions, [], baseline, allow_missing=False)
        if not args.scope_only and any(statements_of(q) for q in questions):
            judge = open_judge(args.judge, args.judge_model)  # fails before the runs
        options = {
            "concurrency": args.concurrency,
            "trials": args.trials,
            "scope_only": args.scope_only,
            "journal": journal,
        }
        if args.rescore:
            ids = {question.id for question in questions}
            runs = [run for run in load_runs(args.rescore) if run.question_id in ids]
        elif graph is not None:
            runs = asyncio.run(run_all(graph, questions, **options))
        else:
            runs = asyncio.run(run_real_graph(questions, **options))
        if judge is not None:
            asyncio.run(judge_runs(judge, questions, runs))
    except Exception as error:
        print(f"Could not run: {type(error).__name__}: {error}", file=sys.stderr)
        return 2

    if not runs:
        print("Could not run: the file has no run of these questions", file=sys.stderr)
        return 2

    made_with = load_setup(args.rescore) if args.rescore else setup()
    made_with["judge"] = judge.name if judge else "none"
    summary = summarise(questions, runs)
    save(path, questions, runs, summary, made_with)
    journal.unlink(missing_ok=True)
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
