"""Interfaces between the agent and the outside world.

The graph only knows these. Each one has a local version, used in tests and on a
laptop, and a cloud version, chosen in `app/factory.py` from the settings.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel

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
    """Original files: S3, or a local folder."""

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

    llm: BaseChatModel
    papers: PaperSource
    citations: CitationSource
    store: PaperStore
    library: Library
    indexer: Indexer
    embeddings: Embeddings | None = None
