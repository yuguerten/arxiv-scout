"""Deterministic ranking of papers."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from datetime import date, timedelta

from app.models import PaperCandidate


def recent_papers(
    papers: Sequence[PaperCandidate], as_of: date, recent_days: int
) -> list[PaperCandidate]:
    """Keep only the papers published in the last `recent_days` days."""

    lower_bound = as_of - timedelta(days=recent_days)
    return [paper for paper in papers if lower_bound <= paper.published_at <= as_of]


def best_papers(
    ranked: Sequence[PaperCandidate], limit: int, extra: int = 3
) -> list[PaperCandidate]:
    """The first `limit` papers, and up to `extra` more with the last one's score.

    Without the extra places, chance would choose between equally good papers.
    """

    if len(ranked) <= limit:
        return list(ranked)
    last = ranked[limit - 1].relevance_score
    ties = [p for p in ranked[limit : limit + extra] if p.relevance_score == last]
    return [*ranked[:limit], *ties]


def rank_papers(
    papers: Sequence[PaperCandidate],
    scores: Mapping[str, float],
    *,
    named: Collection[str] = (),
    prefer_recent: bool = False,
) -> list[PaperCandidate]:
    """Sort papers by how well they answer the question. Fame plays no part.

    `scores` holds the answer score by arXiv ID, from 0 to 1. The papers the user
    `named` come first, whatever their score. With `prefer_recent`, the newest of
    two papers with the same score wins. Citation counts are left out on purpose:
    they pushed papers that answer the question behind well-known ones.
    """

    ranked = [
        paper.model_copy(update={"relevance_score": scores[paper.arxiv_id]})
        for paper in papers
    ]

    def key(paper: PaperCandidate) -> tuple[bool, float, int]:
        newest = -paper.published_at.toordinal() if prefer_recent else 0
        return paper.arxiv_id not in named, -paper.relevance_score, newest

    return sorted(ranked, key=key)
