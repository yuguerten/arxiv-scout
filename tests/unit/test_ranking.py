from datetime import date

from app.tools.ranking import rank_papers, recent_papers
from tests.fakes import make_paper

TODAY = date(2026, 1, 1)


def test_recent_filter_excludes_old_papers() -> None:
    papers = [
        make_paper("new", published_at=date(2025, 1, 1)),
        make_paper("old", published_at=date(2023, 1, 1)),
    ]

    result = recent_papers(papers, as_of=TODAY, recent_days=730)

    assert [paper.arxiv_id for paper in result] == ["new"]


def test_relevance_matters_more_than_citations() -> None:
    papers = [
        make_paper("popular", citation_count=5000),
        make_paper("relevant", citation_count=1),
    ]

    result = rank_papers(papers, {"popular": 0.4, "relevant": 0.9}, as_of=TODAY)

    assert [paper.arxiv_id for paper in result] == ["relevant", "popular"]
    assert result[0].relevance_score == 0.9
    assert all(0.0 <= paper.final_score <= 1.0 for paper in result)


def test_citations_decide_between_equally_relevant_papers() -> None:
    papers = [make_paper("a", citation_count=1), make_paper("b", citation_count=50)]

    result = rank_papers(papers, {"a": 0.8, "b": 0.8}, as_of=TODAY)

    assert [paper.arxiv_id for paper in result] == ["b", "a"]


def test_ranking_nothing_returns_nothing() -> None:
    assert rank_papers([], {}, as_of=TODAY) == []
