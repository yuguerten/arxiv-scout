from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.config import Settings
from app.storage.library import MemoryLibrary
from app.storage.weaviate_library import WeaviateLibrary, build_client
from tests.fakes_retrieval import TopicEmbeddings, passages


async def test_memory_search_uses_meaning_and_words() -> None:
    library = MemoryLibrary(TopicEmbeddings())
    assert await library.search("anything") == []
    await library.replace_paper("2401.00001", passages("2401.00001", "cats sleep"))
    await library.replace_paper("2401.00002", passages("2401.00002", "cars use XJ9"))

    by_meaning = await library.search("feline")
    by_word = await library.search("XJ9", limit=1)

    assert by_meaning[0].arxiv_id == "2401.00001"
    assert by_meaning[0].score > by_meaning[1].score
    assert [p.arxiv_id for p in by_word] == ["2401.00002"]


async def test_memory_replace_leaves_no_old_passage() -> None:
    library = MemoryLibrary(TopicEmbeddings())
    await library.replace_paper("2401.00001v1", passages("2401.00001v1", "a", "b"))
    await library.replace_paper("2401.00001v2", passages("2401.00001v2", "c"))

    found = await library.search("x")

    assert [(p.arxiv_id, p.text, p.index) for p in found] == [("2401.00001", "c", 0)]
    assert await library.has_paper("2401.00001v3")
    with pytest.raises(ValueError, match="No passages"):
        await library.replace_paper("2401.00001", [])


async def test_memory_search_paper_stays_inside_one_paper() -> None:
    library = MemoryLibrary(TopicEmbeddings())
    await library.replace_paper(
        "2401.00001", passages("2401.00001", "cars drive", "cats sleep", "cats eat")
    )
    await library.replace_paper("2401.00002", passages("2401.00002", "cats purr"))

    found = await library.search_paper("2401.00001v2", "cats", limit=2)

    assert [p.arxiv_id for p in found] == ["2401.00001", "2401.00001"]
    assert {p.text for p in found} == {"cats sleep", "cats eat"}
    assert found[0].score >= found[1].score
    assert await library.search_paper("2401.00003", "cats") == []


def weaviate_with(insert_many: AsyncMock) -> tuple[WeaviateLibrary, AsyncMock]:
    delete_many = AsyncMock(return_value=SimpleNamespace(failed=0))
    data = SimpleNamespace(insert_many=insert_many, delete_many=delete_many)
    library = WeaviateLibrary(AsyncMock(), "Test", TopicEmbeddings())
    library._collection = SimpleNamespace(data=data)
    return library, delete_many


async def test_weaviate_writes_first_passage_last_then_deletes() -> None:
    insert_many = AsyncMock(return_value=SimpleNamespace(errors={}))
    library, delete_many = weaviate_with(insert_many)

    texts = [f"text {i}" for i in range(102)]
    await library.replace_paper("2401.00001", passages("2401.00001", *texts))

    batches = [call.args[0] for call in insert_many.await_args_list]
    assert [len(batch) for batch in batches] == [100, 1, 1]
    assert batches[-1][0].properties["index"] == 0
    delete_many.assert_awaited_once()


async def test_weaviate_failed_write_deletes_nothing() -> None:
    errors = {0: SimpleNamespace(message="disk full")}
    library, delete_many = weaviate_with(
        AsyncMock(return_value=SimpleNamespace(errors=errors))
    )

    with pytest.raises(RuntimeError, match="disk full"):
        await library.replace_paper("2401.00001", passages("2401.00001", "a", "b"))

    delete_many.assert_not_awaited()


def test_weaviate_cloud_needs_a_key(monkeypatch) -> None:
    monkeypatch.delenv("WEAVIATE_API_KEY", raising=False)
    url = "abc.c0.europe-west3.gcp.weaviate.cloud"
    with pytest.raises(ValueError, match="WEAVIATE_API_KEY"):
        build_client(Settings(_env_file=None, weaviate_url=url))

    client = build_client(
        Settings(_env_file=None, weaviate_url=url, weaviate_api_key="test")
    )
    assert client._connection.url == f"https://{url}:443"
