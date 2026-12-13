from datetime import date

import boto3
import pytest
from moto import mock_aws

from app.models import PaperCandidate
from app.storage.ids import normalize_arxiv_id
from app.storage.papers import LocalPaperStore, S3PaperStore


def paper(arxiv_id: str) -> PaperCandidate:
    return PaperCandidate(
        arxiv_id=arxiv_id,
        title="Étude",
        arxiv_url=f"https://arxiv.org/abs/{arxiv_id}",
        published_at=date(2024, 1, 1),
    )


@pytest.fixture(params=["local", "s3"])
def store(request, tmp_path, monkeypatch):
    if request.param == "local":
        yield LocalPaperStore(tmp_path)
        return
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test")
    with mock_aws():
        boto3.client("s3", region_name="eu-west-3").create_bucket(
            Bucket="papers",
            CreateBucketConfiguration={"LocationConstraint": "eu-west-3"},
        )
        yield S3PaperStore("papers", "eu-west-3")


async def test_paper_is_found_with_or_without_version(store) -> None:
    await store.save_paper(paper("2401.00001v2"))

    for spelling in ("2401.00001", "2401.00001v1", "arXiv:2401.00001"):
        found = await store.get_paper(spelling)
        assert found is not None
        assert (found.arxiv_id, found.title) == ("2401.00001", "Étude")


async def test_list_restores_old_ids(store) -> None:
    assert await store.list_paper_ids() == []
    await store.save_paper(paper("hep-th/9901001v1"))
    await store.save_paper(paper("2401.00001"))
    await store.save_pdf("hep-th/9901001", b"%PDF-1")
    await store.save_raw("papers/metadata", {})

    assert await store.list_paper_ids() == ["2401.00001", "hep-th/9901001"]


async def test_pdf_round_trip_and_missing_files(store) -> None:
    assert await store.get_pdf("2401.00001") is None
    assert await store.get_paper("2401.00001") is None

    await store.save_pdf("2401.00001v1", b"%PDF-1")

    assert await store.get_pdf("2401.00001") == b"%PDF-1"


@pytest.mark.parametrize("key", ["../secret", "/etc/passwd", "a/../../b", ""])
async def test_raw_key_cannot_leave_its_folder(store, key) -> None:
    with pytest.raises(ValueError):
        await store.save_raw(key, {})


async def test_raw_file_layout(tmp_path) -> None:
    await LocalPaperStore(tmp_path).save_raw("run 1/arxiv", {"a": 1})

    assert (tmp_path / "raw/run%201/arxiv.json").read_text() == '{"a": 1}'


@pytest.mark.parametrize(
    "value", ["", "../2401.00001", "hep-th/../../x", "--rebuild", "2401.00001/x"]
)
def test_bad_ids_are_rejected(value) -> None:
    with pytest.raises(ValueError):
        normalize_arxiv_id(value)


def test_category_subject_class_is_kept() -> None:
    assert normalize_arxiv_id("math.GT/0309136v1") == "math.GT/0309136"
