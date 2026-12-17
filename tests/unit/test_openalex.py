"""OpenAlex client against a mock transport: no network."""

import asyncio
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta

import httpx
import pytest

from app.config import Settings
from app.models import Period
from app.tools.openalex import (
    OpenAlexBudgetSpent,
    OpenAlexError,
    OpenAlexSource,
    _abstract,
    arxiv_id_of,
)
from tests.fakes import make_paper

Handler = Callable[[httpx.Request], httpx.Response]


def work(arxiv_id: str | None, **changes: object) -> dict:
    values: dict = {
        "id": f"https://openalex.org/W{arxiv_id or 'none'}",
        "display_name": f"Work {arxiv_id}",
        "publication_date": "2024-03-05",
        "cited_by_count": 12,
        "ids": {"doi": f"https://doi.org/10.48550/arXiv.{arxiv_id}"}
        if arxiv_id
        else {"doi": "https://doi.org/10.1109/other"},
        "authorships": [{"author": {"display_name": "Ada"}}],
        "abstract_inverted_index": {"Hello": [0], "world": [1]},
    }
    return values | changes


@pytest.fixture
def requests(monkeypatch: pytest.MonkeyPatch) -> Callable[[Handler], list]:
    """Send every OpenAlex request to `handler`; return the requests seen."""

    def install(handler: Handler) -> list[httpx.Request]:
        seen: list[httpx.Request] = []
        real_client = httpx.AsyncClient

        def record(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            return handler(request)

        def client(**kwargs: object) -> httpx.AsyncClient:
            return real_client(transport=httpx.MockTransport(record), **kwargs)

        monkeypatch.setattr(httpx, "AsyncClient", client)
        return seen

    return install


def source(**changes: object) -> OpenAlexSource:
    return OpenAlexSource(Settings(_env_file=None, **changes))


def test_arxiv_id_from_the_doi() -> None:
    assert arxiv_id_of(work("2401.00001")) == "2401.00001"


def test_arxiv_id_from_a_location_url() -> None:
    located = work(
        None,
        locations=[
            {"landing_page_url": "https://ieeexplore.ieee.org/1", "pdf_url": None},
            {"landing_page_url": None, "pdf_url": "https://arxiv.org/pdf/2401.00002v3"},
        ],
    )

    assert arxiv_id_of(located) == "2401.00002"
    assert arxiv_id_of(work(None)) is None
    assert arxiv_id_of({}) is None


def test_abstract_is_rebuilt_from_the_inverted_index() -> None:
    inverted = {"Hello": [0], "world": [1, 3], "again": [2]}

    assert _abstract(inverted) == "Hello world again world"
    assert _abstract(None) == ""


async def test_search_skips_works_without_arxiv_version(requests) -> None:
    seen = requests(
        lambda _: httpx.Response(
            200, json={"results": [work("2401.00001"), work(None)]}
        )
    )

    papers, skipped = await source().search(
        "vlm", 5, Period(start=date(2024, 1, 1), end=date(2024, 12, 31))
    )

    assert skipped == 1
    [paper] = papers
    assert paper.arxiv_id == "2401.00001"
    assert paper.title == "Work 2401.00001"
    assert paper.abstract == "Hello world"
    assert paper.published_at == date(2024, 3, 5)
    assert paper.citation_count == 12
    assert paper.doi == "10.48550/arXiv.2401.00001"
    assert paper.authors == ["Ada"]
    params = seen[0].url.params
    assert seen[0].url.path == "/works"
    assert (params["search"], params["per_page"]) == ("vlm", "5")
    assert params["filter"] == (
        "from_publication_date:2024-01-01,to_publication_date:2024-12-31"
    )
    assert "api_key" not in params


async def test_api_key_is_sent_when_set(requests) -> None:
    seen = requests(lambda _: httpx.Response(200, json={"results": []}))

    await source(openalex_api_key="test-key").search("vlm")

    assert seen[0].url.params["api_key"] == "test-key"


async def test_citing_builds_the_cites_filter(requests) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.startswith("/works/doi:"):
            return httpx.Response(200, json={"id": "https://openalex.org/W42"})
        return httpx.Response(
            200, json={"results": [work("2402.00001")], "meta": {"count": 31}}
        )

    seen = requests(handler)

    papers, skipped, total = await source().citing(
        "2401.00001v2", period=Period(start=date(2024, 1, 1))
    )
    await source().citing("2401.00001", query="robots")

    assert seen[0].url.path == "/works/doi:10.48550/arXiv.2401.00001"
    assert [p.arxiv_id for p in papers] == ["2402.00001"]
    assert (skipped, total) == (0, 31)
    by_citations, by_query = seen[1].url.params, seen[3].url.params
    assert by_citations["filter"] == "cites:W42,from_publication_date:2024-01-01"
    assert by_citations["sort"] == "cited_by_count:desc"
    assert "search" not in by_citations
    assert by_query["filter"] == "cites:W42"
    assert by_query["search"] == "robots"
    assert "sort" not in by_query


async def test_references_are_sorted_by_citations(requests) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.startswith("/works/doi:"):
            refs = ["https://openalex.org/W1", "https://openalex.org/W2"]
            return httpx.Response(200, json={"referenced_works": refs})
        results = [
            work("2001.00001", cited_by_count=3),
            work("2001.00002", cited_by_count=90),
            work(None),
        ]
        return httpx.Response(200, json={"results": results})

    seen = requests(handler)

    papers, skipped = await source().references("2401.00001")

    assert [p.arxiv_id for p in papers] == ["2001.00002", "2001.00001"]
    assert skipped == 1
    assert seen[1].url.params["filter"] == "openalex_id:W1|W2"


async def test_not_found_is_an_openalex_error(requests) -> None:
    requests(lambda _: httpx.Response(404, json={"error": "not found"}))

    with pytest.raises(OpenAlexError, match=r"2401\.00001 is not in OpenAlex"):
        await source().citing("2401.00001")
    with pytest.raises(OpenAlexError, match="not found"):
        await source().search("vlm")


async def test_rate_limit_names_the_api_key(requests) -> None:
    seen = requests(lambda _: httpx.Response(429, headers={"retry-after": "0"}))

    with pytest.raises(OpenAlexError, match="OPENALEX_API_KEY") as error:
        await source().search("vlm")

    assert "429" in str(error.value)
    assert len(seen) == 3  # retried before giving up


async def test_enrich_keeps_papers_openalex_does_not_know(requests) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if "2401.00001" in request.url.path:
            return httpx.Response(200, json={"cited_by_count": 8})
        return httpx.Response(404)

    requests(handler)
    known, unknown = make_paper("2401.00001"), make_paper("2401.00002")

    enriched = await source().enrich([known, unknown])

    assert enriched[0].citation_count == 8
    assert enriched[0].citation_source == "openalex"
    assert enriched[1] == unknown


async def test_rate_limit_on_a_paper_is_not_reported_as_unknown(requests) -> None:
    requests(lambda _: httpx.Response(429, headers={"retry-after": "0"}))

    with pytest.raises(OpenAlexError) as error:
        await source().citing("2401.00001")

    assert "OPENALEX_API_KEY" in str(error.value)
    assert "is not in OpenAlex" not in str(error.value)


@pytest.mark.parametrize(
    "refusal",
    [
        {"json": {"reason": "daily_budget"}, "headers": {"retry-after": "0"}},
        {"headers": {"retry-after": "52000"}},
    ],
)
async def test_spent_budget_stops_every_request_at_once(requests, refusal) -> None:
    seen = requests(lambda _: httpx.Response(429, **refusal))
    openalex = source()

    results = await asyncio.gather(
        *(openalex.search(f"q{i}") for i in range(4)), return_exceptions=True
    )

    assert all(isinstance(r, OpenAlexBudgetSpent) for r in results)
    assert len(seen) == 1  # no retry, and the queued requests were not sent


async def test_openalex_is_used_again_after_the_reset(requests) -> None:
    seen = requests(lambda _: httpx.Response(200, json={"results": []}))
    openalex = source()
    openalex._spent_until = datetime.now(UTC) - timedelta(seconds=1)

    await openalex.search("vlm")

    assert len(seen) == 1


async def test_researchers_search_at_the_same_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    running = most = 0

    async def slow_reply(client, method, url, **kwargs):
        nonlocal running, most
        running += 1
        most = max(most, running)
        await asyncio.sleep(0.02)
        running -= 1
        return httpx.Response(
            200, request=httpx.Request(method, url), json={"results": []}
        )

    monkeypatch.setattr("app.tools.openalex.request_with_retries", slow_reply)
    monkeypatch.setattr("app.tools.openalex._INTERVAL", 0.0)
    openalex = source()

    await asyncio.gather(*(openalex.search(f"q{i}") for i in range(8)))

    assert most == 5
