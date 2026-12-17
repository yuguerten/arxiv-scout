"""State of one research run. Everything here must be serializable."""

from __future__ import annotations

from typing import Literal, TypedDict

from pydantic import BaseModel, Field

from app.models import PaperCandidate, Passage, Period


class Clarification(BaseModel):
    question: str
    answer: str


class AnchorPaper(BaseModel):
    arxiv_id: str
    title: str
    why: str = ""


class ResearchBrief(BaseModel):
    """What the user wants, agreed with them before the research starts."""

    topic: str = Field(description="one sentence: what the research is about")
    setting: str = Field(description="the field and kind of system, in plain words")
    answer_type: str = Field(
        description="what kind of answer: evidence, comparison, overview, ..."
    )
    key_terms: list[str] = Field(
        default_factory=list,
        description="the field's own terms and synonyms, as found in the papers",
    )
    anchor_papers: list[AnchorPaper] = Field(
        default_factory=list,
        description="central papers from the scouting results or named by the user",
    )
    subtopics: list[str] = Field(
        default_factory=list, description="1 to 4 parts of the question to research"
    )
    exclusions: list[str] = Field(
        default_factory=list, description="what is out of scope"
    )
    period: Period = Field(default_factory=Period)
    prefer_recent: bool = False

    def as_text(self) -> str:
        anchors = "; ".join(f"{a.title} ({a.arxiv_id})" for a in self.anchor_papers)
        lines = [
            f"Topic: {self.topic}",
            f"Setting: {self.setting}",
            f"Answer wanted: {self.answer_type}",
            f"Key terms: {', '.join(self.key_terms) or '-'}",
            f"Anchor papers: {anchors or '-'}",
            "Subtopics: " + (" | ".join(self.subtopics) or "-"),
            f"Out of scope: {', '.join(self.exclusions) or '-'}",
            f"Period: {self.period if self.period else 'any date'}"
            + (", recent work preferred" if self.prefer_recent else ""),
        ]
        return "\n".join(lines)


class KeptPaper(BaseModel):
    """A paper a researcher chose, with why and the text that shows it."""

    arxiv_id: str
    relevance: Literal["direct", "partial", "background"]
    reason: str
    evidence: str = ""  # words from the abstract or a passage
    topic: str = ""  # the research task that kept it


class ResearchTask(BaseModel):
    """One assignment of the supervisor to a researcher, and its outcome."""

    topic: str
    instructions: str = ""
    summary: str = ""
    kept: list[str] = Field(default_factory=list)
    tool_calls: int = 0
    stop_reason: str = ""


class Citation(BaseModel):
    number: int
    arxiv_id: str
    title: str
    url: str


class Finding(BaseModel):
    """A sentence of the report that a guardrail could not confirm."""

    check: Literal["quote", "claim"]
    sentence: str  # exactly as in the report
    problem: str
    detail: str = ""  # the quote, or the reason the judge gave


class ResearchState(TypedDict, total=False):
    question: str
    clarifications: list[Clarification]
    refined_question: str
    period: Period  # publication dates the user asked for; empty means any
    prefer_recent: bool
    scouted: list[PaperCandidate]  # quick first look, before the brief
    brief: ResearchBrief | None
    brief_feedback: str  # the user's correction of the brief, if any
    brief_revisions: int
    brief_confirmed: bool
    round: int  # supervisor rounds done
    pending: list[ResearchTask]  # what the supervisor just assigned
    research_log: list[ResearchTask]  # finished assignments
    supervisor_done: bool
    candidates: dict[str, PaperCandidate]  # every paper a tool returned, by ID
    kept: dict[str, KeptPaper]  # papers the researchers chose, by ID
    passages: dict[str, list[Passage]]  # full-text passages read, by ID
    new_papers_per_round: list[int]  # papers the tools returned for the first time
    new_kept_per_round: list[int]  # papers kept for the first time
    approved: list[PaperCandidate]  # kept papers, ranked, sent to the writer
    report: str
    citations: list[Citation]
    status: Literal["running", "complete", "incomplete"]
    warnings: list[str]


# Contract between the graph and the API:
# - start:  graph.astream({"question": ...}, config={"configurable": {"thread_id": id}})
# - pause:  interrupt({"type": "clarification" | "brief", "question": "..."})
# - resume: graph.astream(Command(resume="the answer"), same config)
# - nodes:  clarify, scout, brief, supervise, research, write
