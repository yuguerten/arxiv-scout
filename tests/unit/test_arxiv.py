import asyncio
from datetime import date

import httpx
import pytest

from app.config import Settings
from app.models import Period
from app.tools.arxiv import (
    ArxivSource,
    build_arxiv_query,
    parse_arxiv_feed,
    without_version,
)


def test_without_version() -> None:
    assert without_version("2607.28611v1") == "2607.28611"
    assert without_version("math/0211159") == "math/0211159"


def test_build_arxiv_query_splits_natural_language_terms() -> None:
    query = build_arxiv_query("protein folding algorithms")

    assert 'ti:"protein folding algorithms"' in query
    assert 'abs:"protein folding algorithms"' in query
    assert "ti:protein" in query
    assert "abs:folding" in query


def test_parse_arxiv_feed_normalizes_metadata() -> None:
    payload = """<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <entry>
        <id>http://arxiv.org/abs/2401.12345v2</id>
        <title>  A   Research Paper  </title>
        <summary> An abstract with   whitespace. </summary>
        <published>2024-01-15T00:00:00Z</published>
        <updated>2024-02-01T00:00:00Z</updated>
        <author><name>Jane Doe</name></author>
        <link title="pdf" href="https://arxiv.org/pdf/2401.12345" />
      </entry>
    </feed>"""

    papers = parse_arxiv_feed(payload)

    assert len(papers) == 1
    assert papers[0].arxiv_id == "2401.12345v2"
    assert papers[0].title == "A Research Paper"
    assert papers[0].abstract == "An abstract with whitespace."
    assert papers[0].authors == ["Jane Doe"]


def test_build_arxiv_query_can_match_any_word() -> None:
    query = build_arxiv_query("protein folding, enzymes", any_word=True)

    assert " AND " not in query
    assert "ti:protein" in query and "ti:enzyme" in query


def test_build_arxiv_query_ignores_year_tokens() -> None:
    query = build_arxiv_query(
        "scaling laws training large language models 2024-08-13 to 2026-08-13"
    )

    assert "2024" not in query
    assert "2026" not in query


def test_build_arxiv_query_preserves_planned_phrases() -> None:
    query = build_arxiv_query(
        '"urban heat" AND "cardiovascular mortality" AND "longitudinal studies"'
    )

    assert 'ti:"urban heat"' in query
    assert 'abs:"cardiovascular mortality"' in query
    assert 'ti:"longitudinal studies"' in query
    assert query.count(" AND ") >= 2


def test_build_arxiv_query_adds_generic_singular_fallbacks() -> None:
    query = build_arxiv_query('"graph neural networks"')

    assert "ti:networks" in query
    assert "ti:network" in query


def test_build_arxiv_query_keeps_mixed_case_names_whole() -> None:
    assert "ti:lora" in build_arxiv_query("LoRA training")


async def test_three_different_queries_make_three_requests(monkeypatch) -> None:
    """Regression: the old tool replaced each query with a stored one, and its
    cache answered, so three rounds made one real search."""

    sent: list[dict] = []

    async def fake_request(client, method, url, **kwargs):
        sent.append(kwargs["params"])
        return httpx.Response(
            200,
            request=httpx.Request(method, url),
            text='<feed xmlns="http://www.w3.org/2005/Atom" />',
        )

    monkeypatch.setattr("app.tools.arxiv.request_with_retries", fake_request)
    monkeypatch.setattr("app.tools.arxiv._MIN_INTERVAL_SECONDS", 0.0)
    source = ArxivSource(Settings(_env_file=None))
    queries = ["graph networks", "protein folding", "urban heat"]

    for query in queries:
        await source.search(query)

    assert [params["search_query"] for params in sent] == [
        build_arxiv_query(query) for query in queries
    ]
    assert sent[0]["sortBy"] == "relevance"
    assert sent[0]["max_results"] == 10


@pytest.mark.parametrize(("enforced", "expected"), [(False, 1), (True, 0)])
async def test_recent_filter_is_optional(monkeypatch, enforced, expected) -> None:
    async def fake_request(client, method, url, **kwargs):
        text = """<feed xmlns="http://www.w3.org/2005/Atom"><entry>
          <id>http://arxiv.org/abs/1001.00001v1</id><title>Old</title>
          <published>2010-01-01T00:00:00Z</published></entry></feed>"""
        return httpx.Response(200, request=httpx.Request(method, url), text=text)

    monkeypatch.setattr("app.tools.arxiv.request_with_retries", fake_request)
    source = ArxivSource(Settings(_env_file=None, enforce_recent_filter=enforced))

    assert len(await source.search("old topic")) == expected


async def test_find_titles_uses_one_request_and_keeps_only_real_matches(
    monkeypatch,
) -> None:
    sent: list[str] = []

    async def fake_request(client, method, url, **kwargs):
        sent.append(kwargs["params"]["search_query"])
        titles = [
            "Toolformer: Language Models Can Teach Themselves to Use Tools",
            "Consistency Models",
            "Phased Consistency Models",
        ]
        entries = "".join(
            f"<entry><id>http://arxiv.org/abs/2301.0000{n}v1</id><title>{title}</title>"
            "<published>2023-01-01T00:00:00Z</published></entry>"
            for n, title in enumerate(titles)
        )
        text = f'<feed xmlns="http://www.w3.org/2005/Atom">{entries}</feed>'
        return httpx.Response(200, request=httpx.Request(method, url), text=text)

    monkeypatch.setattr("app.tools.arxiv.request_with_retries", fake_request)
    source = ArxivSource(Settings(_env_file=None))

    papers = await source.find_titles(["Toolformer", "Consistency models", "Invented"])

    assert [paper.title.split(":")[0] for paper in papers] == [
        "Toolformer",
        "Consistency Models",
    ]
    assert sent == ['ti:"consistency models" OR ti:"invented" OR ti:"toolformer"']
    assert await source.find_titles([]) == []
    assert len(sent) == 1


async def test_search_sends_the_period_to_arxiv(monkeypatch) -> None:
    sent: list[str] = []

    async def fake_request(client, method, url, **kwargs):
        sent.append(kwargs["params"]["search_query"])
        text = '<feed xmlns="http://www.w3.org/2005/Atom"></feed>'
        return httpx.Response(200, request=httpx.Request(method, url), text=text)

    monkeypatch.setattr("app.tools.arxiv.request_with_retries", fake_request)
    source = ArxivSource(Settings(_env_file=None))

    await source.search("graphs", period=Period(end=date(2022, 12, 31)))
    await source.search("graphs", period=Period())

    assert sent[0].endswith(" AND submittedDate:[199101010000 TO 202212312359]")
    assert "submittedDate" not in sent[1]


def entry(arxiv_id: str) -> str:
    return (
        f"<entry><id>http://arxiv.org/abs/{arxiv_id}v1</id><title>T {arxiv_id}</title>"
        "<summary>S</summary><published>2024-01-15T00:00:00Z</published>"
        "<updated>2024-01-15T00:00:00Z</updated></entry>"
    )


@pytest.fixture
def lookups(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """The IDs of each request sent to arXiv. The first one fails if asked to."""

    sent: list[list[str]] = []

    async def fake_request(client, method, url, **kwargs):
        ids = kwargs["params"].get("id_list", "").split(",")
        sent.append(ids)
        await asyncio.sleep(0.01)
        status = 500 if "fails" in ids else 200
        known = "".join(entry(i) for i in ids if i.startswith("24"))
        return httpx.Response(
            status,
            request=httpx.Request(method, url),
            text=f'<feed xmlns="http://www.w3.org/2005/Atom">{known}</feed>',
        )

    monkeypatch.setattr("app.tools.arxiv.request_with_retries", fake_request)
    monkeypatch.setattr("app.tools.arxiv._MIN_INTERVAL_SECONDS", 0.0)
    return sent


async def test_a_paper_already_seen_costs_no_request(lookups) -> None:
    source = ArxivSource(Settings(_env_file=None))

    await source.get_papers(["2401.00001"])
    papers = await source.get_papers(["2401.00001v2", "2401.00002"])

    assert lookups == [["2401.00001"], ["2401.00002"]]
    assert [without_version(p.arxiv_id) for p in papers] == ["2401.00001", "2401.00002"]


async def test_lookups_that_wait_together_share_one_request(lookups) -> None:
    source = ArxivSource(Settings(_env_file=None))

    results = await asyncio.gather(
        source.search("a search in front of them"),
        source.get_papers(["2401.00001", "2401.00002"]),
        source.get_papers(["2401.00002", "2401.00003"]),
        source.get_papers(["9999.00000"]),
    )

    assert len(lookups) == 2
    assert lookups[1] == ["2401.00001", "2401.00002", "2401.00003", "9999.00000"]
    assert [len(papers) for papers in results[1:]] == [2, 2, 0]


async def test_a_failed_lookup_does_not_block_the_next_one(lookups) -> None:
    source = ArxivSource(Settings(_env_file=None))

    with pytest.raises(httpx.HTTPStatusError):
        await source.get_papers(["fails"])

    assert len(await source.get_papers(["2401.00001"])) == 1


async def test_a_cancelled_caller_does_not_cancel_the_others(lookups) -> None:
    source = ArxivSource(Settings(_env_file=None))
    first = asyncio.create_task(source.get_papers(["2401.00001"]))
    second = asyncio.create_task(source.get_papers(["2401.00002"]))
    await asyncio.sleep(0)
    first.cancel()

    assert len(await second) == 1
