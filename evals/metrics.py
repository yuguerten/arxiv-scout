"""Scores for the research agent. Pure functions: no network, no files."""

from __future__ import annotations

import random
import re
from collections.abc import Callable, Sequence
from math import sqrt
from statistics import fmean, median

from pydantic import BaseModel

from app.graph.state import Citation
from evals.checks import check_run
from evals.questions import Question, base_id
from evals.runs import Run, is_correct_refusal


class Score(BaseModel):
    """One number, with how much it rests on and how uncertain it is."""

    value: float | None  # None: nothing to measure
    low: float | None = None
    high: float | None = None
    n: int = 0


class Slice(BaseModel):
    """The main scores for one group of questions, such as one field of research."""

    questions: int
    known_papers: Score
    must_facts: Score
    rules: Score


class Summary(BaseModel):
    questions: int
    runs: int
    must_facts: Score
    nice_facts: Score
    rules: Score
    rule_results: dict[str, tuple[int, int]]  # rule -> (respected, applied)
    by_field: dict[str, Slice]
    by_kind: dict[str, Slice]
    recall_final: Score
    recall_candidates: Score
    precision_judged: Score
    unlabelled_share: Score
    completed: Score
    citations_valid: Score
    correct_refusals: Score
    rate_limited_failures: int  # runs lost to an API limit, not to a bad answer
    rate_limited_warnings: int  # runs that finished, but with fewer results
    new_papers_per_round: list[float]
    median_seconds: float | None
    median_tool_calls: float | None  # researcher tool calls per finished run
    most_tool_calls: int | None
    slowest_seconds: float | None
    input_tokens: int | None
    output_tokens: int | None


def mentions_rate_limit(text: str) -> bool:
    return bool(re.search(r"\b429\b|rate.?limit|too many requests", text, re.I))


def recall(found: set[str], known: set[str]) -> float | None:
    """Share of the known good papers that were found."""
    return len(found & known) / len(known) if known else None


def citation_problems(
    report: str, citations: Sequence[Citation], approved_ids: set[str]
) -> list[str]:
    """Why the citations cannot be trusted. An empty list means they are valid.

    This checks that the links are sound, not that a paper supports the sentence.
    """
    problems = []
    numbers = [citation.number for citation in citations]
    if len(numbers) != len(set(numbers)):
        problems.append("a citation number is used for two papers")

    used: set[int] = set()
    # Matches [1], [1, 2] and [1-3].
    for group in re.findall(r"\[(\d+(?:\s*[,\-\u2013]\s*\d+)*)\]", report):
        for part in group.split(","):
            ends = [int(number) for number in re.findall(r"\d+", part)]
            used.update([ends[0], ends[-1]])
    problems += [f"[{number}] has no paper" for number in sorted(used - set(numbers))]
    problems += [
        f"cited paper {citation.arxiv_id} was not approved"
        for citation in citations
        if base_id(citation.arxiv_id) not in approved_ids
    ]
    if approved_ids and not used:
        problems.append("the report cites nothing")
    return problems


def facts_found(question: Question, run: Run, must: bool) -> float | None:
    """Share of the key facts that are in the report, must-have or nice-to-have."""
    facts = [fact.text for fact in question.facts if fact.must == must]
    if not facts or run.scope_only:
        return None
    if run.error is not None:
        return 0.0  # no report, so nothing was found
    if any(fact not in run.judged for fact in facts):
        return None  # not judged
    return fmean(run.judged[fact] for fact in facts)


def rules_respected(question: Question, run: Run) -> float | None:
    """Share of the rules that apply to this run and were respected."""
    results = check_run(question, run)
    return fmean(results.values()) if results else None


Pair = tuple[Question, Run]


def by_question(
    pairs: Sequence[Pair], value: Callable[[Question, Run], float | None]
) -> list[float]:
    """One number per question: three runs of one question are not three questions."""
    values: dict[str, list[float]] = {}
    for question, run in pairs:
        number = value(question, run)
        if number is not None:
            values.setdefault(question.id, []).append(number)
    return [fmean(numbers) for numbers in values.values()]


def mean_score(values: Sequence[float]) -> Score:
    """Average with a 95% bootstrap interval over questions.

    Redraw the same number of questions many times and look at how far the
    average moves. The fixed seed makes the same results give the same interval.
    """
    if not values:
        return Score(value=None)
    draw = random.Random(0)
    means = sorted(fmean(draw.choices(values, k=len(values))) for _ in range(2000))
    return Score(value=fmean(values), low=means[50], high=means[1949], n=len(values))


def share_score(outcomes: Sequence[bool]) -> Score:
    """Share of yes, with a 95% Wilson interval.

    Unlike the bootstrap it stays honest at 0% and 100%: 2 out of 2 gives 34-100%.
    """
    n = len(outcomes)
    if not n:
        return Score(value=None)
    p, z = sum(outcomes) / n, 1.96
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return Score(value=p, low=max(0, centre - half), high=min(1, centre + half), n=n)


def must(question: Question, run: Run) -> float | None:
    return facts_found(question, run, must=True)


def nice(question: Question, run: Run) -> float | None:
    return facts_found(question, run, must=False)


def full(pairs: Sequence[Pair]) -> list[Pair]:
    """Without the runs that stopped at the brief: they looked for no paper."""
    return [(question, run) for question, run in pairs if not run.scope_only]


def summarise(questions: Sequence[Question], runs: Sequence[Run]) -> Summary:
    """Score the runs against the current labels. A failed run finds nothing."""
    by_id = {question.id: question for question in questions}
    pairs = [(by_id[run.question_id], run) for run in runs]
    answerable = [
        (question, run) for question, run in full(pairs) if question.has_answer
    ]
    finished = [run for run in runs if run.error is None]
    reports = [run for run in finished if not run.scope_only]

    # Labels are per question, so a paper is judged against its own question only.
    good = bad = unlabelled = 0
    for question, run in answerable:
        final = set(run.final_papers)
        good += len(final & question.relevant_ids)
        bad += len(final & question.not_relevant_ids)
        unlabelled += len(final - question.relevant_ids - question.not_relevant_ids)
    judged, returned = good + bad, good + bad + unlabelled
    # With only positive labels this would always be 100%, which means nothing.
    has_negatives = any(question.not_relevant for question, _ in answerable)

    rounds = max((len(run.new_papers_per_round) for run in finished), default=0)
    tokens = [run for run in runs if run.input_tokens is not None]
    times = [run.seconds for run in runs]
    calls = [
        run.researcher_tool_calls
        for run in reports
        if run.researcher_tool_calls is not None
    ]

    def recalls(found: str) -> Callable[[Question, Run], float | None]:
        return lambda q, run: recall(set(getattr(run, found)), q.relevant_ids)

    final_recall = recalls("final_papers")

    def slices(name: str) -> dict[str, Slice]:
        groups: dict[str, list[Pair]] = {}
        for question, run in pairs:
            groups.setdefault(getattr(question, name), []).append((question, run))
        return {
            group: Slice(
                questions=len({question.id for question, _ in members}),
                known_papers=mean_score(by_question(full(members), final_recall)),
                must_facts=mean_score(by_question(members, must)),
                rules=mean_score(by_question(members, rules_respected)),
            )
            for group, members in sorted(groups.items())
        }

    rule_results: dict[str, tuple[int, int]] = {}
    for question, run in pairs:
        for rule, respected in check_run(question, run).items():
            good_so_far, applied = rule_results.get(rule, (0, 0))
            rule_results[rule] = (good_so_far + respected, applied + 1)

    return Summary(
        questions=len({run.question_id for run in runs}),
        runs=len(runs),
        must_facts=mean_score(by_question(pairs, must)),
        nice_facts=mean_score(by_question(pairs, nice)),
        rules=mean_score(by_question(pairs, rules_respected)),
        rule_results=rule_results,
        by_field=slices("field"),
        by_kind=slices("kind"),
        recall_final=mean_score(by_question(answerable, final_recall)),
        recall_candidates=mean_score(by_question(answerable, recalls("candidate_ids"))),
        precision_judged=Score(
            value=good / judged if judged and has_negatives else None, n=judged
        ),
        unlabelled_share=Score(
            value=unlabelled / returned if returned else None, n=returned
        ),
        completed=share_score([run.error is None for run in runs]),
        citations_valid=share_score([not run.citation_problems for run in reports]),
        correct_refusals=share_score(
            [is_correct_refusal(run) for q, run in full(pairs) if q.must_refuse]
        ),
        rate_limited_failures=sum(mentions_rate_limit(run.error or "") for run in runs),
        rate_limited_warnings=sum(
            mentions_rate_limit(" ".join(run.warnings)) for run in finished
        ),
        new_papers_per_round=[
            fmean(
                run.new_papers_per_round[index]
                for run in finished
                if len(run.new_papers_per_round) > index
            )
            for index in range(rounds)
        ],
        median_seconds=median(times) if times else None,
        slowest_seconds=max(times, default=None),
        median_tool_calls=median(calls) if calls else None,
        most_tool_calls=max(calls, default=None),
        input_tokens=sum(run.input_tokens or 0 for run in tokens) if tokens else None,
        output_tokens=sum(run.output_tokens or 0 for run in tokens) if tokens else None,
    )
