"""Original files of each paper, in a local folder or in S3.

Both use the same keys:
    papers/{id}/metadata.json
    papers/{id}/paper.pdf
    raw/{key}.json
The slash of old arXiv IDs becomes "_": hep-th/9901001 -> hep-th_9901001.
"""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any
from urllib.parse import quote

import boto3
from botocore.exceptions import ClientError

from app.config import Settings
from app.models import PaperCandidate
from app.storage.ids import normalize_arxiv_id

_METADATA = "metadata.json"


def _paper_key(arxiv_id: str, filename: str) -> str:
    folder = normalize_arxiv_id(arxiv_id).replace("/", "_")
    return f"papers/{folder}/{filename}"


def _raw_key(key: str) -> str:
    if any(part in {"", ".", ".."} for part in key.split("/")):
        raise ValueError(f"Unsafe key: {key!r}")
    return f"raw/{quote(key, safe='/')}.json"


class _FilePaperStore(ABC):
    """Shared logic. Subclasses only read, write and list bytes by key.

    Those three methods block, so they always run in a worker thread.
    """

    @abstractmethod
    def _write(self, key: str, content: bytes, content_type: str) -> None: ...

    @abstractmethod
    def _read(self, key: str) -> bytes | None: ...

    @abstractmethod
    def _list(self, prefix: str) -> list[str]: ...

    async def save_paper(self, paper: PaperCandidate) -> None:
        paper = paper.model_copy(
            update={"arxiv_id": normalize_arxiv_id(paper.arxiv_id)}
        )
        content = paper.model_dump_json(indent=2).encode()
        key = _paper_key(paper.arxiv_id, _METADATA)
        await asyncio.to_thread(self._write, key, content, "application/json")

    async def get_paper(self, arxiv_id: str) -> PaperCandidate | None:
        content = await asyncio.to_thread(self._read, _paper_key(arxiv_id, _METADATA))
        return None if content is None else PaperCandidate.model_validate_json(content)

    async def save_pdf(self, arxiv_id: str, content: bytes) -> None:
        key = _paper_key(arxiv_id, "paper.pdf")
        await asyncio.to_thread(self._write, key, content, "application/pdf")

    async def get_pdf(self, arxiv_id: str) -> bytes | None:
        return await asyncio.to_thread(self._read, _paper_key(arxiv_id, "paper.pdf"))

    async def list_paper_ids(self) -> list[str]:
        keys = await asyncio.to_thread(self._list, "papers/")
        return sorted(
            key.split("/")[1].replace("_", "/")
            for key in keys
            if key.endswith(f"/{_METADATA}")
        )

    async def save_raw(self, key: str, payload: Any) -> None:
        content = json.dumps(payload, ensure_ascii=False, default=str).encode()
        await asyncio.to_thread(self._write, _raw_key(key), content, "application/json")


class LocalPaperStore(_FilePaperStore):
    def __init__(self, data_dir: str | Path) -> None:
        self._root = Path(data_dir)

    def _write(self, key: str, content: bytes, content_type: str) -> None:
        path = self._root / key
        path.parent.mkdir(parents=True, exist_ok=True)
        # Write then rename, so a crash never leaves half a file.
        descriptor, temporary = tempfile.mkstemp(dir=path.parent)
        try:
            with os.fdopen(descriptor, "wb") as file:
                file.write(content)
            os.replace(temporary, path)
        except BaseException:
            Path(temporary).unlink(missing_ok=True)
            raise

    def _read(self, key: str) -> bytes | None:
        try:
            return (self._root / key).read_bytes()
        except FileNotFoundError:
            return None

    def _list(self, prefix: str) -> list[str]:
        files = (self._root / prefix).rglob("*")
        return [path.relative_to(self._root).as_posix() for path in files]


class S3PaperStore(_FilePaperStore):
    def __init__(self, bucket: str, region: str) -> None:
        self._bucket = bucket
        self._s3 = boto3.client("s3", region_name=region)

    @classmethod
    def from_settings(cls, settings: Settings) -> S3PaperStore:
        if not settings.papers_bucket:
            raise ValueError("Set PAPERS_BUCKET to use the S3 paper store")
        return cls(settings.papers_bucket, settings.aws_region)

    def _write(self, key: str, content: bytes, content_type: str) -> None:
        self._s3.put_object(
            Bucket=self._bucket, Key=key, Body=content, ContentType=content_type
        )

    def _read(self, key: str) -> bytes | None:
        try:
            response = self._s3.get_object(Bucket=self._bucket, Key=key)
            return response["Body"].read()
        except ClientError as error:
            if error.response["Error"]["Code"] == "NoSuchKey":
                return None
            raise

    def _list(self, prefix: str) -> list[str]:
        pages = self._s3.get_paginator("list_objects_v2").paginate(
            Bucket=self._bucket, Prefix=prefix
        )
        return [item["Key"] for page in pages for item in page.get("Contents", [])]
