"""Searchable passages in Weaviate, local Docker or Weaviate Cloud.

Uses weaviate-client directly instead of LangChain's WeaviateVectorStore, which
needs a second, blocking client next to the async one, and has no delete by
filter, which `replace_paper` needs to remove leftover passages.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from datetime import UTC, datetime, time
from urllib.parse import urlsplit
from uuid import NAMESPACE_URL, UUID, uuid5

import weaviate
from langchain_core.embeddings import Embeddings
from weaviate.classes.config import Configure, DataType, Property, Tokenization
from weaviate.classes.data import DataObject
from weaviate.classes.init import Auth
from weaviate.classes.query import Filter, MetadataQuery
from weaviate.collections import CollectionAsync

from app.config import Settings
from app.models import Passage
from app.storage.ids import normalize_arxiv_id
from app.storage.library import embedding_text, prepare_passages

_WRITE_BATCH = 100
_CLOUD_DOMAINS = (".weaviate.cloud", ".weaviate.network")


def build_client(settings: Settings) -> weaviate.WeaviateAsyncClient:
    """Prepare a client. It only connects when the library is first used."""

    secret = settings.weaviate_api_key
    key = secret.get_secret_value() if secret else ""
    auth = Auth.api_key(key) if key else None
    raw_url = settings.weaviate_url
    # Weaviate Cloud shows its URL without a scheme.
    url = urlsplit(raw_url if "://" in raw_url else f"https://{raw_url}")
    if not url.hostname:
        raise ValueError(f"Invalid WEAVIATE_URL: {raw_url!r}")
    if url.hostname.endswith(_CLOUD_DOMAINS):
        if auth is None:
            raise ValueError("Set WEAVIATE_API_KEY to use Weaviate Cloud")
        return weaviate.use_async_with_weaviate_cloud(url.hostname, auth)
    secure = url.scheme == "https"
    return weaviate.use_async_with_custom(
        http_host=url.hostname,
        http_port=url.port or (443 if secure else 80),
        http_secure=secure,
        grpc_host=url.hostname,
        grpc_port=settings.weaviate_grpc_port,
        grpc_secure=secure,
        auth_credentials=auth,
    )


def passage_uuid(arxiv_id: str, index: int) -> UUID:
    """Same paper and position, same ID: writing again overwrites."""
    return uuid5(NAMESPACE_URL, f"arxiv:{arxiv_id}#{index}")


class WeaviateLibrary:
    """All papers share one collection, the limit of the free cloud plan."""

    def __init__(
        self,
        client: weaviate.WeaviateAsyncClient,
        collection: str,
        embeddings: Embeddings,
    ) -> None:
        self._client = client
        self._name = collection
        self._embeddings = embeddings
        self._collection: CollectionAsync | None = None
        self._lock = asyncio.Lock()

    @classmethod
    def from_settings(
        cls, settings: Settings, embeddings: Embeddings
    ) -> WeaviateLibrary:
        return cls(build_client(settings), settings.weaviate_collection, embeddings)

    async def search(self, query: str, limit: int = 10) -> list[Passage]:
        """Scores only rank the results of one query.

        Weaviate rescales them each time, so the best passage of an off-topic
        query also scores high. Never use them as a relevance threshold.
        """

        collection = await self._open()
        result = await collection.query.hybrid(
            query,
            vector=await self._embeddings.aembed_query(query),
            query_properties=["title", "text"],
            limit=limit,
            return_metadata=MetadataQuery(score=True),
        )
        return [
            _to_passage(item.properties, item.metadata.score or 0.0)
            for item in result.objects
        ]

    async def search_paper(
        self, arxiv_id: str, query: str, limit: int = 5
    ) -> list[Passage]:
        """Hybrid search restricted to the passages of one paper."""

        collection = await self._open()
        result = await collection.query.hybrid(
            query,
            vector=await self._embeddings.aembed_query(query),
            query_properties=["title", "text"],
            filters=Filter.by_property("arxiv_id").equal(normalize_arxiv_id(arxiv_id)),
            limit=limit,
            return_metadata=MetadataQuery(score=True),
        )
        return [
            _to_passage(item.properties, item.metadata.score or 0.0)
            for item in result.objects
        ]

    async def replace_paper(self, arxiv_id: str, passages: Sequence[Passage]) -> None:
        """Overwrite first, delete leftovers last, so the paper never disappears."""

        prepared = prepare_passages(arxiv_id, passages)
        paper_id = prepared[0].arxiv_id
        vectors = await self._embeddings.aembed_documents(
            [embedding_text(passage) for passage in prepared]
        )
        objects = [
            DataObject(
                properties=_to_properties(passage),
                uuid=passage_uuid(paper_id, passage.index),
                vector=vector,
            )
            for passage, vector in zip(prepared, vectors, strict=True)
        ]
        collection = await self._open()
        first, rest = objects[:1], objects[1:]
        batches = [
            rest[start : start + _WRITE_BATCH]
            for start in range(0, len(rest), _WRITE_BATCH)
        ]
        # Passage 0 goes last: `has_paper` takes it as proof of a complete write.
        for batch in [*batches, first]:
            result = await collection.data.insert_many(batch)
            if result.errors:
                reason = next(iter(result.errors.values())).message
                raise RuntimeError(
                    f"Weaviate refused {len(result.errors)} passages of "
                    f"{paper_id}: {reason}"
                )
        deleted = await collection.data.delete_many(
            Filter.by_property("arxiv_id").equal(paper_id)
            & Filter.by_property("index").greater_or_equal(len(objects))
        )
        if deleted.failed:
            raise RuntimeError(
                f"Weaviate kept {deleted.failed} old passages of {paper_id}"
            )

    async def has_paper(self, arxiv_id: str) -> bool:
        collection = await self._open()
        first = passage_uuid(normalize_arxiv_id(arxiv_id), 0)
        return await collection.data.exists(first)

    async def close(self) -> None:
        self._collection = None
        await self._client.close()

    async def _open(self) -> CollectionAsync:
        """Connect and create the collection once, on first use."""

        async with self._lock:
            if self._collection is None:
                try:
                    await self._client.connect()
                    await self._ensure_collection()
                except BaseException:
                    await self._client.close()
                    raise
                self._collection = self._client.collections.use(self._name)
            return self._collection

    async def _ensure_collection(self) -> None:
        collections = self._client.collections
        if await collections.exists(self._name):
            return
        try:
            await collections.create(
                self._name,
                vector_config=Configure.Vectors.self_provided(),
                properties=[
                    # FIELD keeps the ID whole, so filters match it exactly.
                    Property(
                        name="arxiv_id",
                        data_type=DataType.TEXT,
                        tokenization=Tokenization.FIELD,
                    ),
                    Property(name="title", data_type=DataType.TEXT),
                    Property(name="text", data_type=DataType.TEXT),
                    Property(name="index", data_type=DataType.INT),
                    Property(
                        name="url",
                        data_type=DataType.TEXT,
                        index_searchable=False,
                        index_filterable=False,
                    ),
                    Property(name="published_at", data_type=DataType.DATE),
                ],
            )
        except weaviate.exceptions.UnexpectedStatusCodeError:
            # The API and the indexer may both start on an empty library.
            if not await collections.exists(self._name):
                raise


def _to_properties(passage: Passage) -> dict[str, object]:
    properties = passage.model_dump(exclude={"score", "published_at"})
    if passage.published_at:
        properties["published_at"] = datetime.combine(
            passage.published_at, time(), tzinfo=UTC
        )
    return properties


def _to_passage(properties: dict, score: float) -> Passage:
    published = properties.get("published_at")
    return Passage.model_validate(
        {
            **properties,
            "published_at": published.date() if published else None,
            "score": score,
        }
    )
