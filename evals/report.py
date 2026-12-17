"""The score page: where the agent is good, where it is weak, and what went wrong."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from evals.checks import check_run
from evals.metrics import Score, Slice, Summary, facts_found
from evals.questions import Question
from evals.runs import Run, is_correct_refusal


def percent(score: Score) -> str:
    return "-" if score.value is None else f"{score.value:.0%}"


def interval(score: Score) -> str:
    if score.low is None or score.high is None:
        return ""
    return f"{score.low:.0%} to {score.high:.0%}"


def one_line(text: str, limit: int = 200) -> str:
    return " ".join(text.replace("|", "/").split())[:limit]


def to_markdown(
    questions: Sequence[Question],
    runs: Sequence[Run],
    summary: Summary,
    made_with: Mapping[str, str] | None = None,
) -> str:
    by_id = {question.id: question for question in questions}
    return "\n".join(
        [
            *_scores(by_id, runs, summary, made_with or {}),
            *_slices("By field", summary.by_field),
            *_slices("By kind of question", summary.by_kind),
            *_rules(summary),
            *_questions(by_id, runs),
            *_what_went_wrong(by_id, runs),
            *_papers_to_label(by_id, runs),
            "",
        ]
    )


def _scores(
    by_id: Mapping[str, Question],
    runs: Sequence[Run],
    summary: Summary,
    made_with: Mapping[str, str],
) -> list[str]:
    rows = [
        ("Must-have facts in the report", summary.must_facts, "questions"),
        ("Nice-to-have facts in the report", summary.nice_facts, "questions"),
        ("Rules respected", summary.rules, "questions"),
        ("Known papers found, in the final list", summary.recall_final, "questions"),
        (
            "Known papers found, among all candidates",
            summary.recall_candidates,
            "questions",
        ),
        ("Precision over judged papers", summary.precision_judged, "judged papers"),
        ("Final papers without a label", summary.unlabelled_share, "final papers"),
        ("Runs completed", summary.completed, "runs"),
        ("Reports with valid citations", summary.citations_valid, "finished runs"),
        ("Correct refusals", summary.correct_refusals, "runs"),
    ]
    title = f"# Evaluation of {summary.questions} questions"
    if summary.runs > summary.questions:
        title += f", {summary.runs} runs"
    lines = [title, ""]
    if made_with:
        details = ", ".join(f"{name}: {value}" for name, value in made_with.items())
        lines += [details, ""]
    lines += ["| Measure | Result | 95% range | Based on |", "|---|---|---|---|"]
    lines += [
        f"| {name} | {percent(score)} | {interval(score)} | {score.n} {unit} |"
        for name, score, unit in rows
    ]

    per_round = ", ".join(f"{value:.1f}" for value in summary.new_papers_per_round)
    lines += ["", f"- New papers per round (average): {per_round or 'none'}"]
    if summary.median_seconds is not None and summary.slowest_seconds is not None:
        lines.append(
            f"- Time per question: median {summary.median_seconds:.0f}s, "
            f"slowest {summary.slowest_seconds:.0f}s"
        )
    if summary.median_tool_calls is not None:
        lines.append(
            f"- Researcher tool calls per run: median {summary.median_tool_calls:.0f}, "
            f"most {summary.most_tool_calls}"
        )
    lines.append(
        f"- Rate limits: {summary.rate_limited_failures} runs failed because of one "
        f"(they count as failures above), {summary.rate_limited_warnings} finished "
        "with a warning about one"
    )
    if summary.input_tokens is None:
        lines.append("- Tokens: not reported by the model provider")
    else:
        lines.append(
            f"- Tokens reported by the provider: {summary.input_tokens:,} in, "
            f"{summary.output_tokens:,} out"
        )
    if ungraded := sum(bool(run.judge_error) for run in runs):
        lines.append(
            f"- **The judge failed on {ungraded} reports.** They have no score for the "
            "facts. Use `--rescore` to grade only these."
        )
    unreviewed = len(
        {run.question_id for run in runs if not by_id[run.question_id].reviewed}
    )
    if unreviewed:
        lines.append(
            f"- **{unreviewed} of {summary.questions} questions have draft labels that "
            "no person has reviewed.**"
        )
    return lines


def _slices(title: str, groups: Mapping[str, Slice]) -> list[str]:
    lines = [
        "",
        f"## {title}",
        "",
        "Small groups: look for big differences only.",
        "",
        "| Group | Questions | Must-have facts | Rules respected | Known papers found |",
        "|---|---|---|---|---|",
    ]
    return lines + [
        f"| {name} | {group.questions} | {percent(group.must_facts)} "
        f"| {percent(group.rules)} | {percent(group.known_papers)} |"
        for name, group in groups.items()
    ]


def _rules(summary: Summary) -> list[str]:
    lines = ["", "## Rules", "", "| Rule | Respected |", "|---|---|"]
    return lines + [
        f"| {rule} | {good} of {applied} runs |"
        for rule, (good, applied) in summary.rule_results.items()
    ]


def _questions(by_id: Mapping[str, Question], runs: Sequence[Run]) -> list[str]:
    lines = [
        "",
        "## Each question",
        "",
        "| Question | Agent status | Must-have facts | Rules | Known papers found "
        "| Tool calls | Time | Problem |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for run in _in_order(runs):
        question = by_id[run.question_id]
        share = facts_found(question, run, must=True)
        total = sum(fact.must for fact in question.facts)
        facts = "-" if share is None else f"{round(share * total)} of {total}"
        rules = check_run(question, run)
        if question.must_refuse:
            papers = "refused" if is_correct_refusal(run) else "did not refuse"
        elif question.has_answer:
            known = question.relevant_ids
            papers = f"{len(set(run.final_papers) & known)} of {len(known)}"
        else:
            papers = "-"
        problem = run.error or run.judge_error or "; ".join(run.citation_problems)
        calls = "" if run.researcher_tool_calls is None else run.researcher_tool_calls
        lines.append(
            f"| {_name(run, runs)} | {run.status or 'failed'} | {facts} "
            f"| {sum(rules.values())} of {len(rules)} | {papers} | {calls} "
            f"| {run.seconds:.0f}s | {one_line(problem)} |"
        )
    return lines


def _what_went_wrong(by_id: Mapping[str, Question], runs: Sequence[Run]) -> list[str]:
    lines = []
    for run in _in_order(runs):
        question = by_id[run.question_id]
        rules = check_run(question, run)
        broken = [f"  - rule: {rule}" for rule, ok in rules.items() if not ok]
        missing = [
            f"  - missing fact: {fact.text}"
            for fact in question.facts
            if fact.must and run.judged.get(fact.text) is False
        ]
        wrong = [
            f"  - says something wrong: {statement}"
            for statement in question.must_not_say
            if run.judged.get(statement)
        ]
        if broken or missing or wrong:
            lines += [f"- `{_name(run, runs)}`", *broken, *wrong, *missing]
    return ["", "## What went wrong", "", *(lines or ["Nothing."])]


def _papers_to_label(by_id: Mapping[str, Question], runs: Sequence[Run]) -> list[str]:
    papers = {}
    for run in _in_order(runs):
        question = by_id[run.question_id]
        labelled = question.relevant_ids | question.not_relevant_ids
        for arxiv_id, title in run.final_papers.items():
            if question.has_answer and arxiv_id not in labelled:
                papers[f"- `{question.id}` {arxiv_id}: {title}"] = None
    if not papers:
        return []
    return [
        "",
        "## Papers to label",
        "",
        "Nobody has judged these yet. They may be good answers.",
        "",
        *papers,
    ]


def _in_order(runs: Sequence[Run]) -> list[Run]:
    """The trials of one question together."""
    first = {}
    for position, run in enumerate(runs):
        first.setdefault(run.question_id, position)
    return sorted(runs, key=lambda run: (first[run.question_id], run.trial))


def _name(run: Run, runs: Sequence[Run]) -> str:
    repeated = any(other.trial > 1 for other in runs)
    return f"{run.question_id} #{run.trial}" if repeated else run.question_id
