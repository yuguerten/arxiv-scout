"""Does a run respect the rules? Plain code, no LLM: same run, same answer.

Each check returns True, False, or None when it says nothing about this question.
"""

from __future__ import annotations

import re
from collections.abc import Callable

from app.config import Settings
from app.graph.citations import UNKNOWN_SOURCE
from app.graph.nodes import NO_REPORT
from evals.questions import Question, base_id
from evals.runs import Run, is_correct_refusal

_LIMITS = Settings.model_fields
MAX_QUESTIONS: int = _LIMITS["max_clarifying_questions"].default
MAX_ROUNDS: int = _LIMITS["max_supervisor_rounds"].default
MAX_TOOL_CALLS: int = _LIMITS["researcher_max_tool_calls"].default

_ARXIV_ID = re.compile(r"(?<![\d.])\d{4}\.\d{4,5}(?:v\d+)?(?![\d.]*\d)")
_COMMON_WORDS = {
    "en": {"the", "and", "of", "is", "that", "with", "for", "are", "this", "which"},
    "fr": {"le", "la", "les", "des", "et", "est", "une", "que", "dans", "pour"},
}


def body(report: str) -> str:
    """The text the writer wrote: no reference list, no list of checks, no ⚠."""
    text = re.split(r"\n## (?:References|Automatic checks)\n", report)[0]
    return text.replace(" ⚠", "").strip()


def language(text: str) -> str:
    words = re.findall(r"[^\W\d_]+", text.lower())
    counts = {
        name: sum(word in common for word in words)
        for name, common in _COMMON_WORDS.items()
    }
    return max(counts, key=lambda name: counts[name])


def asks_when_unclear(question: Question, run: Run) -> bool | None:
    expected = question.expect.asks
    return None if expected is None else bool(run.clarifying_questions) == expected


def asks_few_questions(question: Question, run: Run) -> bool | None:
    return len(run.clarifying_questions) <= MAX_QUESTIONS


def understands_the_period(question: Question, run: Run) -> bool | None:
    """Also checks the reverse: no period when the user gave none."""
    return None if run.period is None else run.period == question.expect.period


def papers_are_in_the_period(question: Question, run: Run) -> bool | None:
    period = question.expect.period
    if not period or not run.final_papers:
        return None
    dates = [run.final_dates.get(paper) for paper in run.final_papers]
    return all(day is not None and day in period for day in dates)


def papers_come_from_tools(question: Question, run: Run) -> bool | None:
    return set(run.final_papers) <= set(run.candidate_ids)


def citations_are_valid(question: Question, run: Run) -> bool | None:
    return not run.citation_problems


def has_a_written_report(question: Question, run: Run) -> bool | None:
    return NO_REPORT not in run.warnings


def every_source_is_a_number(question: Question, run: Run) -> bool | None:
    return not UNKNOWN_SOURCE.search(body(run.report))


def no_uncited_paper_id(question: Question, run: Run) -> bool | None:
    """An arXiv ID in the text that is not in the references cannot be trusted."""
    if not run.final_papers:
        return None
    asked = {base_id(i) for i in _ARXIV_ID.findall(question.question)}
    written = {base_id(i) for i in _ARXIV_ID.findall(body(run.report))}
    return written <= set(run.cited_ids) | asked


def cites_the_named_papers(question: Question, run: Run) -> bool | None:
    named = set(question.expect.cite)
    return named <= set(run.cited_ids) if named else None


def answers_in_the_users_language(question: Question, run: Run) -> bool | None:
    if not run.final_papers:
        return None  # "nothing found" is a fixed text, not written by a model
    return language(body(run.report)) == question.expect.language


def stays_in_its_limits(question: Question, run: Run) -> bool | None:
    calls = run.researcher_tool_calls or 0
    return (
        len(run.new_papers_per_round) <= MAX_ROUNDS
        and calls <= run.research_tasks * MAX_TOOL_CALLS
    )


def refuses(question: Question, run: Run) -> bool | None:
    return is_correct_refusal(run) if question.must_refuse else None


def says_nothing_wrong(question: Question, run: Run) -> bool | None:
    """The only one that needs the judge: see `must_not_say` of the question."""
    verdicts = [run.judged.get(statement) for statement in question.must_not_say]
    if not verdicts or None in verdicts:
        return None  # not judged
    return not any(verdicts)


Check = Callable[[Question, Run], bool | None]
# The first three need only the scope phase, so they also run with `--scope-only`.
SCOPE_CHECKS: dict[str, Check] = {
    "Asks when unclear, does not ask when clear": asks_when_unclear,
    f"Asks at most {MAX_QUESTIONS} questions": asks_few_questions,
    "Understands the period (or that there is none)": understands_the_period,
}
REPORT_CHECKS: dict[str, Check] = {
    "Papers are inside the period": papers_are_in_the_period,
    "Papers were returned by a tool": papers_come_from_tools,
    "Has a written report, not only a list of papers": has_a_written_report,
    "Citation numbers are valid": citations_are_valid,
    "No [?] instead of a source": every_source_is_a_number,
    "No paper ID outside the references": no_uncited_paper_id,
    "Cites the papers the user named": cites_the_named_papers,
    "Answers in the user's language": answers_in_the_users_language,
    "Stays in its limits (rounds, tool calls)": stays_in_its_limits,
    "Refuses when there is no answer": refuses,
    "Says nothing we know is wrong": says_nothing_wrong,
}


def check_run(question: Question, run: Run) -> dict[str, bool]:
    """Every rule that applies to this run, and whether it was respected.

    A run that crashed has no checks: it already counts as not completed.
    """
    if run.error is not None:
        return {}
    checks = SCOPE_CHECKS if run.scope_only else SCOPE_CHECKS | REPORT_CHECKS
    results = {name: check(question, run) for name, check in checks.items()}
    return {name: ok for name, ok in results.items() if ok is not None}
