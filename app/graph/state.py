"""State of one research run. Everything here must be serializable."""

from __future__ import annotations

from typing import Literal, TypedDict

from pydantic import BaseModel, Field

from app.models import PaperCandidate, Passage, Period


class Clarification(BaseModel):
    question: str
    answer: str


class PaperGrade(BaseModel):
    """The LLM's verdict on one paper."""

    arxiv_id: str
    relevant: bool
    score: float = Field(ge=0.0, le=1.0)
    reason: str


class Citation(BaseModel):
    number: int
    arxiv_id: str
    title: str
    url: str


class ResearchState(TypedDict, total=False):
    question: str
    clarifications: list[Clarification]
    refined_question: str
    period: Period  # publication dates the user asked for; empty means any
    prefer_recent: bool  # the user asked for recent work
    queries: list[str]  # queries of the current round
    tried_queries: list[str]  # every query so far; a round never repeats one
    titles: list[str]  # well-known papers to look up in the current round
    tried_titles: list[str]
    well_known: list[str]  # arXiv IDs of the titles that really exist
    candidates: dict[str, PaperCandidate]  # by arXiv ID without version
    passages: dict[str, list[Passage]]  # library passages by arXiv ID
    grades: dict[str, PaperGrade]
    approved: list[PaperCandidate]
    gaps: list[str]  # what is still missing; feeds the next plan
    round: int
    new_papers_per_round: list[int]
    report: str
    citations: list[Citation]
    status: Literal["running", "complete", "incomplete"]
    warnings: list[str]


# Contract between the graph and the API:
# - start:  graph.astream({"question": ...}, config={"configurable": {"thread_id": id}})
# - pause:  interrupt({"type": "clarification", "question": "..."})
# - resume: graph.astream(Command(resume="the answer"), same config)
# - nodes:  clarify, plan, search, grade, write
