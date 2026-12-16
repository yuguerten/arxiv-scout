"""Embeddings from any OpenAI-compatible endpoint (bge-m3 by default)."""

from __future__ import annotations

from typing import Any

from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings

from app.config import Settings

_BATCH_SIZE = 32


class CheckedEmbeddings(OpenAIEmbeddings):
    """Refuses vectors of the wrong size before they reach the library."""

    expected_dimensions: int

    def _check(self, texts: list[str], vectors: list[list[float]]) -> list[list[float]]:
        if len(vectors) != len(texts):
            raise ValueError(
                f"{self.model} returned {len(vectors)} vectors for {len(texts)} texts"
            )
        for vector in vectors:
            if len(vector) != self.expected_dimensions:
                raise ValueError(
                    f"{self.model} returned {len(vector)} dimensions, expected "
                    f"{self.expected_dimensions}. Check EMBEDDING_MODEL and "
                    "EMBEDDING_DIMENSIONS."
                )
        return vectors

    # The query methods of the parent class call these two.
    def embed_documents(
        self, texts: list[str], chunk_size: int | None = None, **kwargs: Any
    ) -> list[list[float]]:
        return self._check(texts, super().embed_documents(texts, chunk_size, **kwargs))

    async def aembed_documents(
        self, texts: list[str], chunk_size: int | None = None, **kwargs: Any
    ) -> list[list[float]]:
        vectors = await super().aembed_documents(texts, chunk_size, **kwargs)
        return self._check(texts, vectors)


def build_embeddings(settings: Settings) -> Embeddings:
    key = settings.embedding_api_key or settings.llm_api_key
    if key is None or not key.get_secret_value():
        raise ValueError("Set EMBEDDING_API_KEY or LLM_API_KEY to use embeddings")
    base_url = settings.embedding_base_url or settings.llm_base_url
    if not base_url:
        # Otherwise the client would send the key to its own default provider.
        raise ValueError("Set EMBEDDING_BASE_URL or LLM_BASE_URL to use embeddings")
    return CheckedEmbeddings(
        model=settings.embedding_model,
        base_url=base_url,
        api_key=key,
        expected_dimensions=settings.embedding_dimensions,
        chunk_size=_BATCH_SIZE,
        timeout=60,
        # By default LangChain sends OpenAI token ids; other servers need text.
        check_embedding_ctx_length=False,
        # The OpenAI client asks for base64 by default; plain floats work everywhere.
        model_kwargs={"encoding_format": "float"},
    )
