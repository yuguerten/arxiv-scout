"""Runs against a local Weaviate you start yourself (pytest -m integration). Weaviate
Cloud's free plan allows one collection only, so the test cannot make its own there."""

from uuid import uuid4

import pytest
import weaviate

from app.config import Settings
from app.storage.weaviate_library import WeaviateLibrary
from tests.fakes_retrieval import TopicEmbeddings, passages

pytestmark = pytest.mark.integration
PAPER = "2401.00001"


@pytest.fixture
async def library():
    """A library in its own collection, so real data is never touched."""

    url = Settings().weaviate_url
    if "localhost" not in url and "127.0.0.1" not in url:
        pytest.skip("only runs against a local Weaviate")
    name = f"Test{uuid4().hex}"
    settings = Settings(weaviate_collection=name)
    library = WeaviateLibrary.from_settings(settings, TopicEmbeddings())
    try:
        await library.has_paper(PAPER)
    except weaviate.exceptions.WeaviateConnectionError:
        pytest.skip(f"no Weaviate at {url}")
    yield library
    await library._client.collections.delete(name)
    await library.close()


async def stored(library: WeaviateLibrary) -> list[tuple[str, int, str]]:
    collection = library._client.collections.use(library._name)
    items = [item.properties async for item in collection.iterator()]
    return sorted((item["arxiv_id"], item["index"], item["text"]) for item in items)


async def test_hybrid_search_finds_meaning_and_exact_words(library) -> None:
    await library.replace_paper(PAPER, passages(PAPER, "cats sleep"))
    await library.replace_paper(
        "hep-th/9901001", passages("hep-th/9901001", "cars use the XJ9 engine")
    )

    by_meaning = await library.search("feline", limit=1)
    by_word = await library.search("XJ9", limit=1)

    expected = passages(PAPER, "cats sleep")[0]
    assert by_meaning[0].model_copy(update={"score": 0.0}) == expected
    assert by_word[0].arxiv_id == "hep-th/9901001"
    assert by_word[0].score > 0


async def test_writing_twice_adds_no_duplicates(library) -> None:
    for _ in range(2):
        await library.replace_paper(PAPER, passages(PAPER, "a", "b"))

    assert await stored(library) == [(PAPER, 0, "a"), (PAPER, 1, "b")]
    assert await library.has_paper(f"{PAPER}v4")
    assert not await library.has_paper("2401.99999")


async def test_shorter_version_removes_only_its_own_leftovers(library) -> None:
    old = [f"old {i}" for i in range(250)]
    await library.replace_paper(PAPER, passages(PAPER, *old))
    await library.replace_paper("2401.00002", passages("2401.00002", "x", "y", "z"))

    await library.replace_paper(PAPER, passages(PAPER, "new 0", "new 1"))

    assert await stored(library) == [
        (PAPER, 0, "new 0"),
        (PAPER, 1, "new 1"),
        ("2401.00002", 0, "x"),
        ("2401.00002", 1, "y"),
        ("2401.00002", 2, "z"),
    ]


async def test_failed_write_keeps_the_paper(library) -> None:
    await library.replace_paper(PAPER, passages(PAPER, "a", "b"))
    library._embeddings = WrongSize()

    with pytest.raises(Exception, match="vector"):
        await library.replace_paper(PAPER, passages(PAPER, "c"))

    assert len(await stored(library)) == 2


class WrongSize(TopicEmbeddings):
    def embed_query(self, text: str) -> list[float]:
        return [1.0] * 7
