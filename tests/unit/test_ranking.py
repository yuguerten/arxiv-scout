from datetime import date

from app.tools.ranking import best_papers, rank_papers, recent_papers
from tests.fakes import make_paper

TODAY = date(2026, 1, 1)


def test_recent_filter_excludes_old_papers() -> None:
    papers = [
        make_paper("new", published_at=date(2025, 1, 1)),
        make_paper("old", published_at=date(2023, 1, 1)),
    ]

    result = recent_papers(papers, as_of=TODAY, recent_days=730)

    assert [paper.arxiv_id for paper in result] == ["new"]


def order(papers: list, scores: dict, **options) -> list[str]:
    return [paper.arxiv_id for paper in rank_papers(papers, scores, **options)]


def test_citations_never_change_the_order() -> None:
    papers = [
        make_paper("answers", citation_count=0),
        make_paper("famous", citation_count=200_000),
        make_paper("unknown", citation_count=None),
    ]

    assert order(papers, {"answers": 0.61, "famous": 0.6, "unknown": 0.62}) == [
        "unknown",
        "answers",
        "famous",
    ]
    # Even a tie is not decided by citations: the order they came in stays.
    assert order(papers, dict.fromkeys(("answers", "famous", "unknown"), 0.5)) == [
        "answers",
        "famous",
        "unknown",
    ]


def test_papers_the_user_named_come_first() -> None:
    papers = [make_paper("best"), make_paper("named")]

    assert order(papers, {"best": 0.9, "named": 0.3}, named={"named"}) == [
        "named",
        "best",
    ]


def test_newest_wins_a_tie_only_when_recent_work_is_asked() -> None:
    papers = [
        make_paper("old", published_at=date(2021, 6, 1)),
        make_paper("new", published_at=date(2025, 12, 1)),
    ]
    scores = {"old": 0.9, "new": 0.9}

    assert order(papers, scores) == ["old", "new"]
    assert order(papers, scores, prefer_recent=True) == ["new", "old"]


def test_ranking_nothing_returns_nothing() -> None:
    assert rank_papers([], {}) == []


def test_papers_tied_with_the_last_one_are_not_cut() -> None:
    scores = {"a": 0.9, "b": 0.7, "c": 0.7, "d": 0.7, "e": 0.6}
    ranked = rank_papers([make_paper(key) for key in scores], scores)

    assert [p.arxiv_id for p in best_papers(ranked, 2)] == ["a", "b", "c", "d"]
    assert [p.arxiv_id for p in best_papers(ranked, 2, extra=1)] == ["a", "b", "c"]
    assert [p.arxiv_id for p in best_papers(ranked, 1)] == ["a"]
    assert len(best_papers(ranked, 10)) == 5
