"""Interfaces between the agent and the outside world.

The graph only knows these. `app/factory.py` chooses the parts behind them from the
settings, and tests pass fakes.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool

from app.models import PaperCandidate, Passage, Period


class PaperSource(Protocol):
    async def search(
        self, query: str, max_results: int = 10, period: Period | None = None
    ) -> list[PaperCandidate]: ...

    async def find_titles(self, titles: Sequence[str]) -> list[PaperCandidate]:
        """Return the papers that really have these titles, and skip the others."""
        ...


class CitationSource(Protocol):
    async def enrich(self, papers: Sequence[PaperCandidate]) -> list[PaperCandidate]:
        """Add citation counts. Never raise for a rate limit: return papers as is."""
        ...


class PaperStore(Protocol):
    """Original files, in a local folder."""

    async def save_paper(self, paper: PaperCandidate) -> None: ...
    async def get_paper(self, arxiv_id: str) -> PaperCandidate | None: ...
    async def save_pdf(self, arxiv_id: str, content: bytes) -> None: ...
    async def get_pdf(self, arxiv_id: str) -> bytes | None: ...
    async def list_paper_ids(self) -> list[str]: ...
    async def save_raw(self, key: str, payload: Any) -> None: ...


class Library(Protocol):
    """Searchable passages: Weaviate, or memory."""

    async def search(self, query: str, limit: int = 10) -> list[Passage]:
        """Hybrid search: exact words and meaning together."""
        ...

    async def search_paper(
        self, arxiv_id: str, query: str, limit: int = 5
    ) -> list[Passage]:
        """Hybrid search inside the passages of one paper."""
        ...

    async def replace_paper(self, arxiv_id: str, passages: Sequence[Passage]) -> None:
        """Write all passages of one paper. Running it twice adds no duplicates."""
        ...

    async def has_paper(self, arxiv_id: str) -> bool: ...
    async def close(self) -> None: ...


class Indexer(Protocol):
    """Starts background indexing and returns without waiting for it."""

    async def submit(self, arxiv_ids: Sequence[str]) -> None: ...


@dataclass(frozen=True)
class Deps:
    """Everything the graph needs. Tests pass fakes."""

    llm: BaseChatModel  # structured answers, with its fallback
    agent_llm: BaseChatModel  # tool calling: supervisor and researchers
    tools: Sequence[BaseTool]  # paper tools, from the MCP server `papers`
    store: PaperStore
    indexer: Indexer
    agent_fallback: BaseChatModel | None = None
    report_llm: BaseChatModel | None = None  # writes the report; `llm` when None
    rank_llm: BaseChatModel | None = None  # scores the papers; `llm` when None
