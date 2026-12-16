"""Turn scores into a short Markdown page."""

from __future__ import annotations

from collections.abc import Sequence

from evals.metrics import Run, Score, Summary, is_correct_refusal
from evals.questions import Question


def percent(score: Score) -> str:
    return "not measurable" if score.value is None else f"{score.value:.0%}"


def interval(score: Score) -> str:
    if score.low is None or score.high is None:
        return ""
    return f"{score.low:.0%} to {score.high:.0%}"


def to_markdown(
    questions: Sequence[Question], runs: Sequence[Run], summary: Summary
) -> str:
    by_id = {question.id: question for question in questions}
    unreviewed = sum(not by_id[run.question_id].reviewed for run in runs)
    rows = [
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
        (
            "Correct refusals, no-answer questions",
            summary.correct_refusals,
            "questions",
        ),
    ]
    lines = [
        f"# Evaluation of {summary.questions} questions",
        "",
        "| Measure | Result | 95% range | Based on |",
        "|---|---|---|---|",
    ]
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
    if unreviewed:
        lines.append(
            f"- **{unreviewed} of {len(runs)} questions have draft labels that nobody "
            "has reviewed.**"
        )

    lines += [
        "",
        "## Each question",
        "",
        "| Question | Agent status | Known papers found | Kept | Candidates "
        "| Tool calls | Time | Problem |",
        "|---|---|---|---|---|---|---|---|",
    ]
    to_review = []
    for run in runs:
        question = by_id[run.question_id]
        final = set(run.final_papers)
        if question.has_answer:
            known = question.relevant_ids
            found = f"{len(final & known)} of {len(known)}"
            labelled = known | question.not_relevant_ids
            to_review += [
                f"- `{question.id}` {arxiv_id}: {title}"
                for arxiv_id, title in run.final_papers.items()
                if arxiv_id not in labelled
            ]
        else:
            found = "refused" if is_correct_refusal(run) else "did not refuse"
        problem = run.error or "; ".join(run.citation_problems)
        problem = " ".join(problem.replace("|", "/").split())[:200]
        calls = "" if run.researcher_tool_calls is None else run.researcher_tool_calls
        lines.append(
            f"| {question.id} | {run.status or 'failed'} | {found} "
            f"| {len(run.kept_ids)} | {len(run.candidate_ids)} | {calls} "
            f"| {run.seconds:.0f}s | {problem} |"
        )
    if to_review:
        lines += [
            "",
            "## Papers to label",
            "",
            "Nobody has judged these yet. They may be good answers.",
            "",
            *to_review,
        ]
    return "\n".join(lines) + "\n"
