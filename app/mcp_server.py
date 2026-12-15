"""MCP server `papers`: the paper tools of the research agents.

    python -m app.mcp_server          # stdio, as the agent starts it

Any MCP client can use it too (Claude Desktop, Claude Code, ...). It reads the
same `.env` as the app: Weaviate is the library and full-text store.
"""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP

from app.config import get_settings
from app.factory import build_library, build_store
from app.indexing.pipeline import IndexingPipeline
from app.research.paper_tools import PaperTools
from app.tools.arxiv import ArxivSource
from app.tools.openalex import OpenAlexSource

_tools: PaperTools | None = None


@asynccontextmanager
async def lifespan(_: FastMCP) -> AsyncIterator[None]:
    global _tools
    settings = get_settings()
    _log_to_file(Path(settings.data_dir) / "logs" / "mcp.log")
    store = build_store(settings)
    library = build_library(settings)
    _tools = PaperTools(
        ArxivSource(settings),
        OpenAlexSource(settings),
        library,
        store,
        IndexingPipeline(store, library),
    )
    try:
        yield
    finally:
        await library.close()


mcp = FastMCP("papers", lifespan=lifespan, log_level="WARNING")


def _ready() -> PaperTools:
    if _tools is None:
        raise RuntimeError("the server is starting")
    return _tools


def _json(result: dict[str, Any]) -> str:
    return json.dumps(result, ensure_ascii=False)


@mcp.tool()
async def search_arxiv(
    query: str,
    max_results: int = 10,
    start_date: str | None = None,
    end_date: str | None = None,
) -> str:
    """Keyword search on arXiv titles and abstracts; every word must match.

    Use 2 to 5 precise technical terms; quote phrases ("contrastive learning"). Dates are
    YYYY-MM-DD and filter on submission date.
    """
    return _json(await _ready().search_arxiv(query, max_results, start_date, end_date))


@mcp.tool()
async def search_openalex(
    query: str,
    max_results: int = 10,
    start_date: str | None = None,
    end_date: str | None = None,
) -> str:
    """Relevance-ranked search over scholarly works, with citation counts.

    Better than search_arxiv for natural wording and for finding well-cited
    papers. Only works with an arXiv version are returned.
    """
    return _json(
        await _ready().search_openalex(query, max_results, start_date, end_date)
    )


@mcp.tool()
async def lookup_titles(titles: list[str]) -> str:
    """Check exact paper titles on arXiv (up to 10). Returns those that exist."""
    return _json(await _ready().lookup_titles(titles))


@mcp.tool()
async def citing_papers(
    arxiv_id: str,
    query: str | None = None,
    max_results: int = 10,
    start_date: str | None = None,
    end_date: str | None = None,
) -> str:
    """Papers that cite a given paper: the follow-up work on an idea.

    Without a query, the most cited citing papers come first. With a query, only
    citing papers about it, most relevant first.
    """
    return _json(
        await _ready().citing_papers(arxiv_id, query, max_results, start_date, end_date)
    )


@mcp.tool()
async def references(arxiv_id: str, max_results: int = 15) -> str:
    """Papers that a given paper cites, most cited first: its foundations."""
    return _json(await _ready().references(arxiv_id, max_results))


@mcp.tool()
async def search_library(query: str, max_results: int = 8) -> str:
    """Hybrid search (words + meaning) over full-text passages already read
    and stored in the Weaviate library."""
    return _json(await _ready().search_library(query, max_results))


@mcp.tool()
async def read_paper(arxiv_id: str, question: str, max_passages: int = 5) -> str:
    """Read a paper's full text: the passages that answer a question.

    Use it to check what a paper really shows (methods, ablations, numbers)
    before relying on it. The first read of a paper takes some seconds.
    """
    return _json(await _ready().read_paper(arxiv_id, question, max_passages))


def _log_to_file(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[logging.FileHandler(path, encoding="utf-8")],
        force=True,
    )
    for name in ("httpx", "httpcore", "mcp"):
        logging.getLogger(name).setLevel(logging.WARNING)


if __name__ == "__main__":
    mcp.run()
