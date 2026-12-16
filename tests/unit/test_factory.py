"""The parts chosen from the settings, without any network call."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from langchain_core.tools import BaseTool

import app.factory as factory
from app.config import Settings
from app.factory import build_indexer, build_library, build_store, open_app_graph
from app.graph.build import NODES
from app.indexing.indexers import InlineIndexer, NoIndexer
from app.storage.library import MemoryLibrary
from app.storage.papers import LocalPaperStore
from app.storage.weaviate_library import WeaviateLibrary
from tests.fakes import FakePaperTools


def settings(tmp_path, **values) -> Settings:
    return Settings(
        _env_file=None,
        llm_base_url="http://localhost/v1",
        llm_api_key="test",
        data_dir=str(tmp_path),
        **values,
    )


def test_local_parts(tmp_path):
    local = settings(tmp_path)
    store, library = build_store(local), build_library(local)
    assert isinstance(store, LocalPaperStore)
    assert isinstance(library, MemoryLibrary)
    assert isinstance(build_indexer(local, store, library), InlineIndexer)
    off = settings(tmp_path, indexer_backend="off")
    assert isinstance(build_indexer(off, store, library), NoIndexer)


async def test_weaviate_library(tmp_path):
    library = build_library(settings(tmp_path, library_backend="weaviate"))
    assert isinstance(library, WeaviateLibrary)
    await library.close()


async def test_graph_opens_with_every_step(tmp_path, monkeypatch):
    opened: list[str] = []

    @asynccontextmanager
    async def fake_paper_tools() -> AsyncIterator[list[BaseTool]]:
        opened.append("open")
        yield FakePaperTools().tools()
        opened.append("closed")

    monkeypatch.setattr(factory, "open_paper_tools", fake_paper_tools)
    seen = []
    real_build_graph = factory.build_graph

    def build_graph(deps, *args, **kwargs):
        seen.append(deps)
        return real_build_graph(deps, *args, **kwargs)

    monkeypatch.setattr(factory, "build_graph", build_graph)
    async with open_app_graph(settings(tmp_path)) as graph:
        assert set(NODES) <= set(graph.get_graph().nodes)
        [deps] = seen
        assert "read_paper" in {tool.name for tool in deps.tools}
        assert deps.agent_fallback is not None  # the default fallback model
    assert opened == ["open", "closed"]
