import io
import sys
from datetime import date
from types import SimpleNamespace

import boto3
import httpx
import pytest
from botocore.stub import Stubber
from pypdf import PdfWriter

from app.config import Settings
from app.indexing import __main__ as cli
from app.indexing import pipeline as pipeline_module
from app.indexing.indexers import EcsIndexer, InlineIndexer
from app.indexing.pdf import PdfDownloader, extract_text
from app.indexing.pipeline import IndexingPipeline
from app.models import PaperCandidate
from app.storage.library import MemoryLibrary
from app.storage.papers import LocalPaperStore
from tests.fakes_retrieval import TopicEmbeddings


def paper(arxiv_id: str, abstract: str = "About cats.") -> PaperCandidate:
    return PaperCandidate(
        arxiv_id=arxiv_id,
        title="Title",
        abstract=abstract,
        arxiv_url=f"https://arxiv.org/abs/{arxiv_id}",
        pdf_url=f"http://arxiv.org/pdf/{arxiv_id}v1",
        published_at=date(2024, 1, 1),
    )


def blank_pdf() -> bytes:
    writer = PdfWriter()
    writer.add_blank_page(100, 100)
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def downloader(handler, **options) -> PdfDownloader:
    options = {"min_interval": 0, "retry_delay": 0, **options}
    return PdfDownloader(transport=httpx.MockTransport(handler), **options)


@pytest.fixture
def store(tmp_path) -> LocalPaperStore:
    return LocalPaperStore(tmp_path)


@pytest.fixture
def library() -> MemoryLibrary:
    return MemoryLibrary(TopicEmbeddings())


async def test_pdf_is_downloaded_once_and_abstract_replaces_empty_text(
    store, library
) -> None:
    urls = []

    def handler(request):
        urls.append(str(request.url))
        return httpx.Response(200, content=blank_pdf())

    await store.save_paper(paper("2401.00001"))
    pipeline = IndexingPipeline(store, library, downloader(handler))

    assert await pipeline.run(["2401.00001"]) == []
    assert await pipeline.rebuild() == []

    assert urls == ["https://arxiv.org/pdf/2401.00001v1"]
    assert [p.text for p in await library.search("cats")] == ["About cats."]


async def test_long_text_becomes_ordered_passages(store, library, monkeypatch) -> None:
    monkeypatch.setattr(pipeline_module, "extract_text", lambda _: "cats sleep. " * 400)
    await store.save_paper(paper("2401.00001"))
    await store.save_pdf("2401.00001", b"%PDF-1")

    await IndexingPipeline(store, library).index_paper("2401.00001")

    found = await library.search("cats", limit=100)
    assert sorted(p.index for p in found) == list(range(len(found)))
    assert len(found) > 1
    assert found[0].url == "https://arxiv.org/abs/2401.00001"


async def test_one_bad_paper_does_not_stop_the_others(store, library) -> None:
    await store.save_paper(paper("2401.00002"))
    await store.save_pdf("2401.00002", b"%PDF-damaged")

    failed = await IndexingPipeline(store, library).run(
        ["not an id", "2401.00001", "2401.00002"]
    )

    assert failed == ["not an id", "2401.00001"]
    assert await library.has_paper("2401.00002")


@pytest.mark.parametrize(
    "url", ["https://evil.example/a.pdf", "ftp://arxiv.org/a", "https://arxiv.org.x/a"]
)
async def test_other_hosts_are_refused(url) -> None:
    with pytest.raises(ValueError, match="Refusing"):
        await downloader(lambda _: httpx.Response(200)).download(url)


async def test_redirect_to_another_host_is_refused() -> None:
    def handler(request):
        assert request.url.host == "arxiv.org"
        return httpx.Response(302, headers={"location": "https://evil.example/a"})

    with pytest.raises(ValueError, match="Refusing"):
        await downloader(handler).download("https://arxiv.org/pdf/2401.00001")


async def test_size_and_type_are_checked() -> None:
    url = "https://arxiv.org/pdf/2401.00001"
    html = downloader(lambda _: httpx.Response(200, content=b"<html>"))
    large = downloader(
        lambda _: httpx.Response(200, content=b"%PDF-" + b"0" * 100), max_bytes=50
    )

    with pytest.raises(ValueError, match="did not return a PDF"):
        await html.download(url)
    with pytest.raises(ValueError, match="larger than 50"):
        await large.download(url)


async def test_temporary_error_is_retried_and_missing_file_is_not() -> None:
    answers = [httpx.Response(503), httpx.Response(200, content=b"%PDF-1")]
    url = "https://arxiv.org/pdf/2401.00001"
    assert await downloader(lambda _: answers.pop(0)).download(url) == b"%PDF-1"

    answers = [httpx.Response(404)]
    with pytest.raises(httpx.HTTPStatusError):
        await downloader(lambda _: answers.pop(0)).download(url)


async def test_requests_are_spaced(monkeypatch) -> None:
    waits = []

    async def sleep(seconds):
        waits.append(seconds)

    monkeypatch.setattr("app.indexing.pdf.asyncio.sleep", sleep)
    client = downloader(
        lambda _: httpx.Response(200, content=b"%PDF-1"), min_interval=3
    )
    await client.download("https://arxiv.org/pdf/2401.00001")
    await client.download("https://arxiv.org/pdf/2401.00002")

    assert waits == [pytest.approx(3, abs=0.5)]


def test_damaged_pdf_has_no_text() -> None:
    assert extract_text(b"%PDF-damaged") == ""


async def test_inline_indexer_returns_before_the_work_is_done(store, library) -> None:
    await store.save_paper(paper("2401.00001"))
    await store.save_pdf("2401.00001", blank_pdf())
    indexer = InlineIndexer(IndexingPipeline(store, library))

    await indexer.submit(["2401.00001"])
    assert not await library.has_paper("2401.00001")

    await indexer.wait()
    assert await library.has_paper("2401.00001")


ECS_SETTINGS = Settings(
    _env_file=None,
    ecs_cluster="cluster",
    ecs_indexer_task_definition="indexer",
    ecs_subnets="subnet-1, subnet-2",
    ecs_security_groups="sg-1",
)


@pytest.fixture
def ecs():
    client = boto3.client(
        "ecs",
        region_name="eu-west-3",
        aws_access_key_id="test",
        aws_secret_access_key="test",
    )
    with Stubber(client) as stubber:
        yield client, stubber


async def test_ecs_indexer_starts_the_indexing_command(ecs) -> None:
    client, stubber = ecs
    command = ["python", "-m", "app.indexing", "--ids", "2401.00001"]
    stubber.add_response(
        "run_task",
        {"tasks": [{"taskArn": "arn:task"}], "failures": []},
        {
            "cluster": "cluster",
            "taskDefinition": "indexer",
            "launchType": "FARGATE",
            "networkConfiguration": {
                "awsvpcConfiguration": {
                    "subnets": ["subnet-1", "subnet-2"],
                    "securityGroups": ["sg-1"],
                    "assignPublicIp": "ENABLED",
                }
            },
            "overrides": {
                "containerOverrides": [{"name": "indexer", "command": command}]
            },
        },
    )

    await EcsIndexer(ECS_SETTINGS, client).submit(["2401.00001v2"])

    stubber.assert_no_pending_responses()


async def test_ecs_failure_in_the_response_is_raised(ecs) -> None:
    client, stubber = ecs
    stubber.add_response(
        "run_task", {"tasks": [], "failures": [{"reason": "RESOURCE:MEMORY"}]}
    )

    with pytest.raises(RuntimeError, match="RESOURCE:MEMORY"):
        await EcsIndexer(ECS_SETTINGS, client).submit(["2401.00001"])


def test_cli_exit_code_tells_if_a_paper_failed(store, library, monkeypatch) -> None:
    factory = SimpleNamespace(
        build_store=lambda _: store, build_library=lambda _: library
    )
    monkeypatch.setitem(sys.modules, "app.factory", factory)
    monkeypatch.setattr(cli, "get_settings", lambda: Settings(_env_file=None))

    assert cli.main(["--rebuild"]) == 0
    assert cli.main(["--ids", "2401.00009"]) == 1
