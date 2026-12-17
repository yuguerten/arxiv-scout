"""What one question produced. Everything here is saved to the results file."""

from __future__ import annotations

from datetime import date

from pydantic import BaseModel, Field

from app.models import Period


class Run(BaseModel):
    """One answer of the agent. A crash is a run with an `error`."""

    question_id: str
    question: str
    trial: int = 1  # 2, 3, ... when the same question is asked again
    scope_only: bool = False  # stopped at the brief: no research, no report
    error: str | None = None
    status: str | None = None  # the agent's own verdict: complete or incomplete
    seconds: float = 0.0
    final_papers: dict[str, str] = Field(default_factory=dict)  # arXiv ID -> title
    final_dates: dict[str, date] = Field(default_factory=dict)  # arXiv ID -> published
    cited_ids: list[str] = Field(default_factory=list)
    candidate_ids: list[str] = Field(default_factory=list)  # all papers tools returned
    kept_ids: list[str] = Field(default_factory=list)  # chosen by the researchers
    research_tasks: int = 0  # assignments done by researchers
    researcher_tool_calls: int | None = None  # None: not reported by this agent
    new_papers_per_round: list[int] = Field(default_factory=list)
    citation_problems: list[str] = Field(default_factory=list)
    citation_count: int = 0
    report: str = ""
    period: Period | None = None  # the dates in the brief; None: no brief
    clarifying_questions: list[str] = Field(default_factory=list)
    briefs: list[str] = Field(default_factory=list)  # shown to confirm, answered OK
    warnings: list[str] = Field(default_factory=list)
    input_tokens: int | None = None  # None: the provider did not report it
    output_tokens: int | None = None
    # Added by the judge: statement -> is it in the report?
    judge: str = ""
    judge_error: str = ""
    judged: dict[str, bool] = Field(default_factory=dict)


def is_correct_refusal(run: Run) -> bool:
    """For a question without an answer: finish, and propose no paper."""
    return run.error is None and not run.final_papers and run.citation_count == 0
