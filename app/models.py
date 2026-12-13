from __future__ import annotations

from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, Field, model_validator


class Period(BaseModel):
    """Publication dates the user asked for. Both ends are included."""

    start: date | None = None
    end: date | None = None

    @model_validator(mode="after")
    def _in_order(self) -> Period:
        if self.start and self.end and self.start > self.end:
            raise ValueError("start must not be after end")
        return self

    def __contains__(self, day: date) -> bool:
        return (self.start or date.min) <= day <= (self.end or date.max)

    def __bool__(self) -> bool:
        return bool(self.start or self.end)

    def __str__(self) -> str:
        return f"{self.start or 'any date'} to {self.end or 'today'}"


class PaperCandidate(BaseModel):
    """Paper metadata plus deterministic ranking and critic fields."""

    arxiv_id: str
    title: str
    abstract: str = ""
    authors: list[str] = Field(default_factory=list)
    arxiv_url: str
    pdf_url: str | None = None
    published_at: date
    updated_at: date | None = None
    doi: str | None = None

    semantic_scholar_id: str | None = None
    citation_count: int | None = None
    influential_citation_count: int | None = None
    citation_source: str | None = None
    citation_retrieved_at: datetime | None = None

    relevance_score: float = 0.0
    citation_score: float = 0.0
    recency_score: float = 0.0
    metadata_score: float = 0.0
    final_score: float = 0.0

    critic_status: Literal["pending", "approved", "rejected"] = "pending"
    critic_reasons: list[str] = Field(default_factory=list)


class Passage(BaseModel):
    """A piece of a saved paper, as found in the library."""

    arxiv_id: str
    title: str
    text: str
    index: int = 0
    url: str = ""
    published_at: date | None = None
    score: float = 0.0
