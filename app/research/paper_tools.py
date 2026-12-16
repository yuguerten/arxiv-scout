"""What the research agents can do with papers, as plain async functions.

`app/mcp_server.py` serves these as MCP tools. Every function returns a dict
that is sent to the model as JSON: papers are always in a `papers` list with the
same fields, so the agent side can record which papers a tool really returned.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from datetime import date
from typing import Any

import httpx

from app.indexing.pipeline import IndexingPipeline
from app.models import PaperCandidate, Passage, Period
from app.ports import Library, PaperStore
from app.tools.arxiv import ArxivSource, without_version
from app.tools.openalex import (
    OpenAlexBudgetSpent,
    OpenAlexError,
    OpenAlexSource,
)

logger = logging.getLogger(__name__)

ABSTRACT_CHARS = 1200  # enough to judge a paper; read_paper gives the full text
MAX_RESULTS = 15


def paper_json(paper: PaperCandidate) -> dict[str, Any]:
    authors = paper.authors[:3] + (["et al."] if len(paper.authors) > 3 else [])
    return {
        "arxiv_id": without_version(paper.arxiv_id),
        "title": paper.title,
        "published": paper.published_at.isoformat(),
        "citations": paper.citation_count,
        "authors": authors,
        "abstract": paper.abstract[:ABSTRACT_CHARS],
    }


def paper_from_json(item: dict[str, Any]) -> PaperCandidate | None:
    """Rebuild a candidate from a tool result. None when a field is missing."""

    try:
        arxiv_id = str(item["arxiv_id"])
        return PaperCandidate(
            arxiv_id=arxiv_id,
            title=str(item["title"]),
            abstract=str(item.get("abstract") or ""),
            authors=[a for a in item.get("authors") or [] if a != "et al."],
            arxiv_url=f"https://arxiv.org/abs/{arxiv_id}",
            pdf_url=f"https://arxiv.org/pdf/{arxiv_id}",
            published_at=date.fromisoformat(str(item["published"])),
            citation_count=item.get("citations"),
        )
    except (KeyError, ValueError, TypeError):
        return None


def _period(start_date: str | None, end_date: str | None) -> Period:
    def parse(value: str | None) -> date | None:
        try:
            return date.fromisoformat(value) if value else None
        except ValueError:
            return None

    return Period(start=parse(start_date), end=parse(end_date))


def _passage_json(passage: Passage) -> dict[str, Any]:
    return {
        "arxiv_id": passage.arxiv_id,
        "title": passage.title,
        "passage": passage.index,
        "text": passage.text,
    }


class PaperTools:
    def __init__(
        self,
        arxiv: ArxivSource,
        openalex: OpenAlexSource,
        library: Library,
        store: PaperStore,
        pipeline: IndexingPipeline,
    ) -> None:
        self._arxiv = arxiv
        self._openalex = openalex
        self._library = library
        self._store = store
        self._pipeline = pipeline

    async def search_arxiv(
        self,
        query: str,
        max_results: int = 10,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> dict[str, Any]:
        papers = await self._arxiv.search(
            query, min(max_results, MAX_RESULTS), _period(start_date, end_date)
        )
        note = "" if papers else _NO_RESULTS
        return {"papers": [paper_json(p) for p in papers], "note": note}

    async def search_openalex(
        self,
        query: str,
        max_results: int = 10,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> dict[str, Any]:
        try:
            papers, skipped = await self._openalex.search(
                query, min(max_results, MAX_RESULTS), _period(start_date, end_date)
            )
        except OpenAlexError as error:
            return await self._arxiv_instead(
                error, query, max_results, _period(start_date, end_date)
            )
        papers = await self._with_arxiv_dates(papers)
        note = f"{skipped} results had no arXiv version and are not shown." * bool(
            skipped
        )
        return {
            "papers": [paper_json(p) for p in papers],
            "note": note or ("" if papers else _NO_RESULTS),
        }

    async def _arxiv_instead(
        self, error: OpenAlexError, query: str, max_results: int, period: Period
    ) -> dict[str, Any]:
        """The same search on arXiv, when OpenAlex refuses to answer.

        OpenAlex queries are often whole sentences, and arXiv wants every word to
        match: when that finds nothing, search again with any of the words.
        """

        limit = min(max_results, MAX_RESULTS)
        try:
            papers = await self._arxiv.search(query, limit, period)
            if not papers:
                papers = await self._arxiv.search(query, limit, period, any_word=True)
        except (httpx.HTTPError, ValueError) as arxiv_error:
            logger.warning("arXiv fallback failed: %r", arxiv_error)
            return {"papers": [], "error": f"{error}. arXiv did not answer either."}
        return {
            "papers": [paper_json(p) for p in papers],
            "warning": f"{error}. arXiv was searched instead.",
            "note": "These results come from arXiv, without citation counts. "
            "Use search_arxiv with 2 to 5 terms for the next searches.",
        }

    async def lookup_titles(self, titles: Sequence[str]) -> dict[str, Any]:
        papers = await self._arxiv.find_titles(list(titles)[:10])
        missing = len(titles) - len(papers)
        note = f"{missing} titles were not found on arXiv." if missing > 0 else ""
        return {"papers": [paper_json(p) for p in papers], "note": note}

    async def citing_papers(
        self,
        arxiv_id: str,
        query: str | None = None,
        max_results: int = 10,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> dict[str, Any]:
        try:
            papers, skipped, total = await self._openalex.citing(
                arxiv_id,
                query or None,
                min(max_results, MAX_RESULTS),
                _period(start_date, end_date),
            )
        except OpenAlexError as error:
            return {"papers": [], "error": _no_citations(error)}
        papers = await self._with_arxiv_dates(papers)
        order = "most relevant to the query" if query else "most cited first"
        return {
            "papers": [paper_json(p) for p in papers],
            "note": f"{total} works cite {arxiv_id}; showing {order}. "
            f"{skipped} shown hits had no arXiv version.",
        }

    async def references(self, arxiv_id: str, max_results: int = 15) -> dict[str, Any]:
        try:
            papers, skipped = await self._openalex.references(
                arxiv_id, min(max_results, MAX_RESULTS)
            )
        except OpenAlexError as error:
            return {"papers": [], "error": _no_citations(error)}
        papers = await self._with_arxiv_dates(papers)
        return {
            "papers": [paper_json(p) for p in papers],
            "note": f"Papers cited by {arxiv_id}, most cited first. "
            f"{skipped} references had no arXiv version.",
        }

    async def search_library(self, query: str, max_results: int = 8) -> dict[str, Any]:
        """Passages of papers already read before, from Weaviate."""
        passages = await self._library.search(query, min(max_results, MAX_RESULTS))
        ids = list(dict.fromkeys(p.arxiv_id for p in passages))
        papers = await self._known_papers(ids)
        return {
            "papers": [paper_json(p) for p in papers],
            "passages": [_passage_json(p) for p in passages],
            "note": "" if passages else "The library has nothing on this yet.",
        }

    async def read_paper(
        self, arxiv_id: str, question: str, max_passages: int = 5
    ) -> dict[str, Any]:
        """Full-text passages of one paper that answer a question.

        A paper not yet in the library is downloaded and indexed into Weaviate
        first, which takes some seconds; later reads are fast.
        """

        arxiv_id = without_version(arxiv_id)
        papers = await self._known_papers([arxiv_id])
        if not papers:
            return {"papers": [], "error": f"{arxiv_id} was not found on arXiv"}
        paper = papers[0]
        if not await self._library.has_paper(arxiv_id):
            try:
                await self._pipeline.index_paper(arxiv_id)
            except Exception as error:
                logger.warning("Could not index %s: %r", arxiv_id, error)
                return {
                    "papers": [paper_json(paper)],
                    "error": "The full text could not be read; only the abstract "
                    "is available.",
                }
        passages = await self._library.search_paper(
            arxiv_id, question, min(max_passages, 8)
        )
        return {
            "papers": [paper_json(paper)],
            "passages": [_passage_json(p) for p in passages],
        }

    async def _known_papers(self, ids: Sequence[str]) -> list[PaperCandidate]:
        """Metadata from the paper store, else from arXiv (then stored)."""

        found: dict[str, PaperCandidate] = {}
        for arxiv_id in ids:
            if paper := await self._store.get_paper(arxiv_id):
                found[without_version(arxiv_id)] = paper
        missing = [i for i in ids if without_version(i) not in found]
        if missing:
            for paper in await self._arxiv.get_papers(missing):
                key = without_version(paper.arxiv_id)
                paper = paper.model_copy(update={"arxiv_id": key})
                await self._store.save_paper(paper)
                found[key] = paper
        return [found[without_version(i)] for i in ids if without_version(i) in found]

    async def _with_arxiv_dates(
        self, papers: Sequence[PaperCandidate]
    ) -> list[PaperCandidate]:
        """OpenAlex dates are often the conference date: the arXiv one is earlier.

        Keep OpenAlex's citation counts, take dates and abstracts from arXiv.
        """

        if not papers:
            return []
        try:
            from_arxiv = {
                without_version(p.arxiv_id): p
                for p in await self._arxiv.get_papers([p.arxiv_id for p in papers])
            }
        except Exception as error:
            logger.info("arXiv details unavailable: %r", error)
            return list(papers)
        merged = []
        for paper in papers:
            source = from_arxiv.get(without_version(paper.arxiv_id))
            if source is None:
                merged.append(paper)
                continue
            merged.append(
                source.model_copy(
                    update={
                        "arxiv_id": without_version(paper.arxiv_id),
                        "citation_count": paper.citation_count,
                        "citation_source": paper.citation_source,
                        "citation_retrieved_at": paper.citation_retrieved_at,
                    }
                )
            )
        return merged


def _no_citations(error: OpenAlexError) -> str:
    """arXiv does not know who cites whom: send the agent to its keyword search."""

    if not isinstance(error, OpenAlexBudgetSpent):
        return str(error)
    return (
        f"{error}. Citation links are not available until then: use search_arxiv "
        "with the paper's method name and your terms."
    )


_NO_RESULTS = (
    "No results. Every word must match on arXiv: try fewer or broader terms, "
    "another wording, or search_openalex."
)
