"""Decide whether a release is worse than the baseline."""

from __future__ import annotations

from collections.abc import Sequence

from evals.metrics import Run, Summary, summarise
from evals.questions import Question

# The largest drop we accept. These are starting values, not measurements.
# Recall: suppose each of ~5 known papers per question is found by a coin flip, the
# noisiest case. Over 22 questions, two runs of the same agent then differ by about
# 0.07 (standard deviation), so 0.15 blocks an unchanged agent about 1 time in 90.
# The price: a true drop of 10 points is usually missed, one of 25 is usually caught.
# Completed and citations: up to 2 more bad runs out of 24 pass, 3 do not.
# Refusals: with 2 questions, one flip is noise; losing both is not.
TOLERANCES = {
    "recall_final": 0.15,
    "recall_candidates": 0.15,
    "completed": 0.10,
    "citations_valid": 0.10,
    "correct_refusals": 0.50,
}


class BaselineMismatch(Exception):
    """The baseline did not answer the same questions."""


def find_drops(current: Summary, baseline: Summary) -> list[str]:
    drops = []
    for name, tolerance in TOLERANCES.items():
        before = getattr(baseline, name).value
        now = getattr(current, name).value
        if before is None:
            continue
        if now is None:
            drops.append(f"{name}: {before:.0%} before, nothing to measure now")
        elif before - now > tolerance + 1e-9:
            drops.append(
                f"{name}: {before:.0%} -> {now:.0%} (allowed: {tolerance:.0%})"
            )
    return drops


def compare(
    questions: Sequence[Question], runs: Sequence[Run], baseline_runs: Sequence[Run]
) -> list[str]:
    """Score both with today's labels, on the same questions, and list real drops."""
    asked = {run.question_id: run.question for run in baseline_runs}
    changed = [r.question_id for r in runs if asked.get(r.question_id) != r.question]
    if changed:
        raise BaselineMismatch(", ".join(changed))
    ids = {run.question_id for run in runs}
    same_questions = [run for run in baseline_runs if run.question_id in ids]
    return find_drops(summarise(questions, runs), summarise(questions, same_questions))
