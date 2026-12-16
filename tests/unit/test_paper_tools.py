"""The paper tools served by the MCP server, with fake sources and no network."""

import json
from datetime import date
from typing import Any

import httpx

from app.models import Passage
from app.research.paper_tools import ABSTRACT_CHARS, PaperTools, paper_from_json
from app.tools.openalex import OpenAlexBudgetSpent, OpenAlexError
from tests.fakes import (
    FakeLibrary,
    FakeOpenAlex,
    FakePaperSource,
    FakePipeline,
    FakeStore,
    make_paper,
)

FIELDS = {"arxiv_id", "title", "published", "citations", "authors", "abstract"}


def make_tools(
    arxiv: FakePaperSource | None = None,
    openalex: FakeOpenAlex | None = None,
    library: FakeLibrary | None = None,
    store: FakeStore | None = None,
    pipeline: FakePipeline | None = None,
) -> PaperTools:
    library = library or FakeLibrary()
    return PaperTools(
        arxiv or FakePaperSource(),
        openalex or FakeOpenAlex(),
        library,
        store or FakeStore(),
        pipeline or FakePipeline(library),
    )


def as_json(result: dict[str, Any]) -> dict[str, Any]:
    """What the MCP server sends: it must survive JSON."""
    return json.loads(json.dumps(result))


async def test_search_arxiv_returns_papers_in_the_shared_shape() -> None:
    paper = make_paper(
        "2401.00001v3",
        authors=["A", "B", "C", "D"],
        abstract="x" * (ABSTRACT_CHARS + 100),
        citation_count=4,
    )
    tools = make_tools(arxiv=FakePaperSource({"vlm": [paper]}))

    result = as_json(await tools.search_arxiv("vlm", start_date="2024-01-01"))

    [item] = result["papers"]
    assert set(item) == FIELDS
    assert item["arxiv_id"] == "2401.00001"
    assert item["published"] == "2025-01-01"
    assert item["citations"] == 4
    assert item["authors"] == ["A", "B", "C", "et al."]
    assert len(item["abstract"]) == ABSTRACT_CHARS
    assert result["note"] == ""
    rebuilt = paper_from_json(item)
    assert rebuilt is not None and rebuilt.authors == ["A", "B", "C"]


async def test_search_arxiv_passes_the_period_and_explains_no_result() -> None:
    arxiv = FakePaperSource()
    tools = make_tools(arxiv=arxiv)

    result = await tools.search_arxiv("vlm", start_date="2024-01-01", end_date="bad")

    assert result["papers"] == []
    assert result["note"].startswith("No results.")
    assert arxiv.periods[0].start == date(2024, 1, 1)
    assert arxiv.periods[0].end is None


async def test_lookup_titles_says_how_many_were_not_found() -> None:
    arxiv = FakePaperSource(titles={"LoRA": make_paper("2106.09685")})

    result = await make_tools(arxiv=arxiv).lookup_titles(["LoRA", "Invented"])

    assert [p["arxiv_id"] for p in result["papers"]] == ["2106.09685"]
    assert result["note"] == "1 titles were not found on arXiv."


async def test_openalex_keeps_its_citation_counts_but_takes_arxiv_dates() -> None:
    from_openalex = make_paper(
        "2401.00001",
        published_at=date(2024, 6, 1),  # the conference
        abstract="",
        citation_count=50,
        citation_source="openalex",
    )
    from_arxiv = make_paper(
        "2401.00001v2", published_at=date(2023, 12, 20), abstract="Full abstract."
    )
    unknown_to_arxiv = make_paper("2401.00002", citation_count=3)
    tools = make_tools(
        arxiv=FakePaperSource(papers=[from_arxiv]),
        openalex=FakeOpenAlex([from_openalex, unknown_to_arxiv], skipped=2),
    )

    result = await tools.search_openalex("vlm")

    first, second = result["papers"]
    assert first == {
        "arxiv_id": "2401.00001",
        "title": from_arxiv.title,
        "published": "2023-12-20",
        "citations": 50,
        "authors": ["Author"],
        "abstract": "Full abstract.",
    }
    assert (second["arxiv_id"], second["citations"]) == ("2401.00002", 3)
    assert result["note"] == "2 results had no arXiv version and are not shown."


async def test_openalex_results_stay_when_arxiv_is_down() -> None:
    paper = make_paper("2401.00001", citation_count=50)
    tools = make_tools(
        arxiv=FakePaperSource(error=ConnectionError("down")),
        openalex=FakeOpenAlex([paper]),
    )

    result = await tools.search_openalex("vlm")

    assert [p["citations"] for p in result["papers"]] == [50]


SPENT = OpenAlexBudgetSpent("OpenAlex usage budget spent")


async def test_search_uses_arxiv_when_the_openalex_budget_is_spent() -> None:
    arxiv = FakePaperSource({"vlm": [make_paper("2401.00001")]})
    tools = make_tools(arxiv=arxiv, openalex=FakeOpenAlex(error=SPENT))

    result = await tools.search_openalex("vlm", start_date="2024-01-01")

    assert [p["arxiv_id"] for p in result["papers"]] == ["2401.00001"]
    assert "arXiv was searched instead" in result["warning"]
    assert "error" not in result
    assert arxiv.queries == ["vlm"]
    assert arxiv.periods[0].start == date(2024, 1, 1)


async def test_arxiv_fallback_matches_any_word_when_all_words_find_nothing() -> None:
    arxiv = FakePaperSource({"any:a long question": [make_paper("2401.00001")]})
    tools = make_tools(arxiv=arxiv, openalex=FakeOpenAlex(error=SPENT))

    result = await tools.search_openalex("a long question")

    assert arxiv.queries == ["a long question", "any:a long question"]
    assert [p["arxiv_id"] for p in result["papers"]] == ["2401.00001"]


async def test_arxiv_fallback_that_fails_is_an_error() -> None:
    arxiv = FakePaperSource({"vlm": httpx.ConnectError("down")})
    tools = make_tools(arxiv=arxiv, openalex=FakeOpenAlex(error=SPENT))

    result = await tools.search_openalex("vlm")

    assert result["papers"] == []
    assert "arXiv did not answer either" in result["error"]


async def test_citation_tools_point_to_arxiv_when_the_budget_is_spent() -> None:
    tools = make_tools(openalex=FakeOpenAlex(error=SPENT))

    for result in (
        await tools.citing_papers("2401.00001"),
        await tools.references("2401.00001"),
    ):
        assert result["papers"] == []
        assert "use search_arxiv" in result["error"]


async def test_openalex_errors_become_error_fields() -> None:
    tools = make_tools(openalex=FakeOpenAlex(error=OpenAlexError("refused")))

    for result in (
        await tools.citing_papers("2401.00001"),
        await tools.references("2401.00001"),
    ):
        assert result == {"papers": [], "error": "refused"}


async def test_citing_papers_says_how_they_are_ordered() -> None:
    openalex = FakeOpenAlex([make_paper("2402.00001")], skipped=1, total=40)
    tools = make_tools(openalex=openalex)

    by_citations = await tools.citing_papers("2401.00001")
    by_query = await tools.citing_papers("2401.00001", query="robots")

    assert by_citations["note"].startswith("40 works cite 2401.00001; showing most")
    assert "1 shown hits had no arXiv version" in by_citations["note"]
    assert "most relevant to the query" in by_query["note"]
    kind, (arxiv_id, query, _) = openalex.requests[1]
    assert (kind, arxiv_id, query) == ("citing", "2401.00001", "robots")


async def test_search_library_returns_passages_and_their_papers() -> None:
    paper = make_paper("2401.00001")
    passage = Passage(arxiv_id="2401.00001", title="T", text="hello", index=3)
    tools = make_tools(library=FakeLibrary([passage]), store=FakeStore([paper]))

    result = as_json(await tools.search_library("hello"))

    assert [p["arxiv_id"] for p in result["papers"]] == ["2401.00001"]
    assert result["passages"] == [
        {"arxiv_id": "2401.00001", "title": "T", "passage": 3, "text": "hello"}
    ]
    assert result["note"] == ""


async def test_read_paper_indexes_a_missing_paper_then_searches_inside_it() -> None:
    library = FakeLibrary()
    pipeline = FakePipeline(library, texts=["methods", "results"])
    store = FakeStore()
    arxiv = FakePaperSource(papers=[make_paper("2401.00001v2")])
    tools = make_tools(arxiv=arxiv, library=library, store=store, pipeline=pipeline)

    first = as_json(await tools.read_paper("2401.00001v2", "what results?", 1))
    second = await tools.read_paper("2401.00001", "which methods?")

    assert pipeline.indexed == ["2401.00001"]  # once only
    assert set(store.papers) == {"2401.00001"}  # metadata saved for the pipeline
    assert [p["arxiv_id"] for p in first["papers"]] == ["2401.00001"]
    assert [p["text"] for p in first["passages"]] == ["methods"]
    assert len(second["passages"]) == 2
    assert library.paper_queries == [
        ("2401.00001", "what results?"),
        ("2401.00001", "which methods?"),
    ]


async def test_read_paper_reports_unknown_and_unreadable_papers() -> None:
    library = FakeLibrary()
    arxiv = FakePaperSource(papers=[make_paper("2401.00001")])
    tools = make_tools(
        arxiv=arxiv, library=library, pipeline=FakePipeline(library, fails=True)
    )

    unknown = await tools.read_paper("2499.99999", "anything")
    unreadable = await tools.read_paper("2401.00001", "anything")

    assert unknown == {"papers": [], "error": "2499.99999 was not found on arXiv"}
    assert [p["arxiv_id"] for p in unreadable["papers"]] == ["2401.00001"]
    assert "only the abstract" in unreadable["error"]
    assert "passages" not in unreadable


async def test_known_papers_come_from_the_store_before_arxiv() -> None:
    arxiv = FakePaperSource(papers=[make_paper("2401.00001", title="From arXiv")])
    store = FakeStore([make_paper("2401.00001", title="Stored")])
    library = FakeLibrary([Passage(arxiv_id="2401.00001", title="T", text="x")])
    tools = make_tools(arxiv=arxiv, store=store, library=library)

    result = await tools.read_paper("2401.00001", "q")

    assert result["papers"][0]["title"] == "Stored"
    assert arxiv.requested_ids == []
