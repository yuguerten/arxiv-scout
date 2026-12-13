"""Deterministic ranking of papers."""

from __future__ import annotations

import math
from collections.abc import Collection, Iterable, Mapping, Sequence
from datetime import date, timedelta

from app.models import PaperCandidate


def _normalise(values: Iterable[float]) -> list[float]:
    values = list(values)
    if not values:
        return []
    low, high = min(values), max(values)
    if math.isclose(low, high):
        return [1.0 for _ in values]
    return [(value - low) / (high - low) for value in values]


def recent_papers(
    papers: Sequence[PaperCandidate], as_of: date, recent_days: int
) -> list[PaperCandidate]:
    """Keep only the papers published in the last `recent_days` days."""

    lower_bound = as_of - timedelta(days=recent_days)
    return [paper for paper in papers if lower_bound <= paper.published_at <= as_of]


def rank_papers(
    papers: Sequence[PaperCandidate],
    relevance: Mapping[str, float],
    as_of: date,
    *,
    prefer_recent: bool = False,
    well_known: Collection[str] = (),
) -> list[PaperCandidate]:
    """Sort papers by relevance first, then by importance, or by date when asked.

    Importance is the number of citations, plus a bonus for the papers the LLM named
    as well known: citation counts are often missing. Dividing citations by age, or
    adding points for a new paper, buries the original work on a topic, so both only
    apply with `prefer_recent`.

    `relevance` holds the LLM's score by arXiv ID. It used to be the number of
    words shared with the query, which buried good papers that use other words.
    """

    citation_values: list[float] = []
    freshness_values: list[float] = []
    for paper in papers:
        age_years = max((as_of - paper.published_at).days / 365.25, 0.25)
        citations = max(paper.citation_count or 0, 0)
        citation_values.append(
            math.log1p(citations) / (age_years if prefer_recent else 1.0)
        )
        freshness_values.append(1.0 / (1.0 + age_years))

    ranked: list[PaperCandidate] = []
    for paper, citation, freshness in zip(
        papers,
        _normalise(citation_values),
        _normalise(freshness_values),
        strict=True,
    ):
        relevance_score = relevance[paper.arxiv_id]
        extra = freshness if prefer_recent else float(paper.arxiv_id in well_known)
        known = (paper.abstract, paper.authors, paper.pdf_url, paper.citation_source)
        metadata = sum(bool(value) for value in known) / len(known)
        ranked.append(
            paper.model_copy(
                update={
                    "relevance_score": relevance_score,
                    "citation_score": citation,
                    "recency_score": freshness,
                    "metadata_score": metadata,
                    "final_score": (
                        0.55 * relevance_score
                        + 0.20 * citation
                        + 0.15 * extra
                        + 0.10 * metadata
                    ),
                }
            )
        )
    return sorted(ranked, key=lambda paper: paper.final_score, reverse=True)
