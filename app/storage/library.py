"""Searchable passages kept in memory, for tests and laptops."""

from __future__ import annotations

import re
from collections.abc import Sequence

import numpy as np
from langchain_core.embeddings import Embeddings

from app.models import Passage
from app.storage.ids import normalize_arxiv_id


def prepare_passages(arxiv_id: str, passages: Sequence[Passage]) -> list[Passage]:
    """Give every passage the same paper ID and its position as index."""

    if not passages:
        raise ValueError(f"No passages for {arxiv_id}: refusing to empty the paper")
    paper_id = normalize_arxiv_id(arxiv_id)
    return [
        passage.model_copy(update={"arxiv_id": paper_id, "index": index})
        for index, passage in enumerate(passages)
    ]


def embedding_text(passage: Passage) -> str:
    """A passage alone often does not say what paper it is about; the title does."""
    return f"{passage.title}\n\n{passage.text}"


def _words(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.casefold()))


class MemoryLibrary:
    """Half cosine similarity, half share of the query words found."""

    def __init__(self, embeddings: Embeddings) -> None:
        self._embeddings = embeddings
        self._papers: dict[str, tuple[list[Passage], np.ndarray]] = {}

    async def search(self, query: str, limit: int = 10) -> list[Passage]:
        if not self._papers:
            return []
        query_words = _words(query)
        query_vector = _unit(np.asarray([await self._embeddings.aembed_query(query)]))
        results = []
        for passages, vectors in self._papers.values():
            cosines = (vectors @ query_vector.T).ravel()
            for passage, cosine in zip(passages, cosines, strict=True):
                found = query_words & _words(embedding_text(passage))
                keyword = len(found) / max(len(query_words), 1)
                score = 0.5 * max(float(cosine), 0.0) + 0.5 * keyword
                results.append(passage.model_copy(update={"score": score}))
        return sorted(results, key=lambda p: p.score, reverse=True)[:limit]

    async def search_paper(
        self, arxiv_id: str, query: str, limit: int = 5
    ) -> list[Passage]:
        paper_id = normalize_arxiv_id(arxiv_id)
        found = await self.search(query, limit=10_000)
        return [passage for passage in found if passage.arxiv_id == paper_id][:limit]

    async def replace_paper(self, arxiv_id: str, passages: Sequence[Passage]) -> None:
        prepared = prepare_passages(arxiv_id, passages)
        vectors = await self._embeddings.aembed_documents(
            [embedding_text(passage) for passage in prepared]
        )
        self._papers[prepared[0].arxiv_id] = (prepared, _unit(np.asarray(vectors)))

    async def has_paper(self, arxiv_id: str) -> bool:
        return normalize_arxiv_id(arxiv_id) in self._papers

    async def close(self) -> None:
        self._papers.clear()


def _unit(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.where(norms == 0, 1, norms)
