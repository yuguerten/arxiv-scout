"""The parts chosen from the settings, without any network call."""

import pytest

from app.config import Settings
from app.factory import build_indexer, build_library, build_store, open_app_graph
from app.indexing.indexers import EcsIndexer, InlineIndexer, NoIndexer
from app.storage.library import MemoryLibrary
from app.storage.papers import LocalPaperStore, S3PaperStore
from app.storage.weaviate_library import WeaviateLibrary


@pytest.fixture(autouse=True)
def fake_aws(monkeypatch):
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test")


def settings(tmp_path, **values) -> Settings:
    return Settings(
        _env_file=None, llm_api_key="test", data_dir=str(tmp_path), **values
    )


def test_local_parts(tmp_path):
    local = settings(tmp_path)
    store, library = build_store(local), build_library(local)
    assert isinstance(store, LocalPaperStore)
    assert isinstance(library, MemoryLibrary)
    assert isinstance(build_indexer(local, store, library), InlineIndexer)
    off = settings(tmp_path, indexer_backend="off")
    assert isinstance(build_indexer(off, store, library), NoIndexer)


async def test_cloud_parts(tmp_path):
    cloud = settings(
        tmp_path,
        paper_store_backend="s3",
        papers_bucket="papers",
        library_backend="weaviate",
        indexer_backend="ecs",
        ecs_cluster="cluster",
        ecs_indexer_task_definition="indexer",
        ecs_subnets="subnet-1,subnet-2",
    )
    store, library = build_store(cloud), build_library(cloud)
    assert isinstance(store, S3PaperStore)
    assert isinstance(library, WeaviateLibrary)
    assert isinstance(build_indexer(cloud, store, library), EcsIndexer)
    await library.close()


async def test_graph_opens_with_every_step(tmp_path):
    async with open_app_graph(settings(tmp_path)) as graph:
        steps = {"clarify", "ask", "plan", "search", "grade", "write"}
        assert steps <= set(graph.get_graph().nodes)
