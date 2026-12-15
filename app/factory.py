"""Choose the parts from the settings and connect them.

This is the only place that knows both the interfaces of `app/ports.py` and the
services behind them.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

from langgraph.graph.state import CompiledStateGraph

from app.checkpoints import open_checkpointer
from app.config import Settings
from app.embeddings import build_embeddings
from app.graph import build_graph
from app.indexing.indexers import EcsIndexer, InlineIndexer, NoIndexer
from app.indexing.pipeline import IndexingPipeline
from app.llm import build_chat_model, build_chat_models
from app.ports import Deps, Indexer, Library, PaperStore
from app.research.mcp_client import open_paper_tools
from app.storage.library import MemoryLibrary
from app.storage.papers import LocalPaperStore, S3PaperStore
from app.storage.weaviate_library import WeaviateLibrary

logger = logging.getLogger(__name__)

# Local only: time given to a background indexing job when the app stops.
INDEXING_GRACE_SECONDS = 60


def build_store(settings: Settings) -> PaperStore:
    if settings.paper_store_backend == "s3":
        return S3PaperStore.from_settings(settings)
    return LocalPaperStore(settings.data_dir)


def build_library(settings: Settings) -> Library:
    embeddings = build_embeddings(settings)
    if settings.library_backend == "weaviate":
        return WeaviateLibrary.from_settings(settings, embeddings)
    return MemoryLibrary(embeddings)


def build_indexer(settings: Settings, store: PaperStore, library: Library) -> Indexer:
    if settings.indexer_backend == "ecs":
        return EcsIndexer(settings)
    if settings.indexer_backend == "off":
        return NoIndexer()
    return InlineIndexer(IndexingPipeline(store, library))


@asynccontextmanager
async def open_app_graph(
    settings: Settings, wrap: Callable[[Deps], Deps] | None = None
) -> AsyncIterator[CompiledStateGraph]:
    """Open the real graph: the MCP server `papers`, the models and the stores.

    Use one per process. `wrap` can replace parts before the graph gets them.
    """

    store = build_store(settings)
    library = build_library(settings)
    try:
        indexer = build_indexer(settings, store, library)
        llm = build_chat_model(settings)
        agent_llm, agent_fallback = build_chat_models(settings)
        async with open_paper_tools() as tools:
            deps = Deps(
                llm=llm,
                agent_llm=agent_llm,
                agent_fallback=agent_fallback,
                tools=tools,
                store=store,
                indexer=indexer,
            )
            if wrap is not None:
                deps = wrap(deps)
            yield build_graph(deps, settings, open_checkpointer(settings))
            if isinstance(indexer, InlineIndexer):
                try:
                    await asyncio.wait_for(indexer.wait(), INDEXING_GRACE_SECONDS)
                except TimeoutError:
                    logger.warning("Stopped before all papers were indexed")
    finally:
        await library.close()
