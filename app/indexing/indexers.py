"""Ways to index without making the user wait."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Sequence
from typing import Any

import boto3

from app.config import Settings
from app.indexing.pipeline import IndexingPipeline
from app.storage.ids import normalize_arxiv_id

logger = logging.getLogger(__name__)


class NoIndexer:
    """Adds nothing to the library, so evaluation runs stay independent."""

    async def submit(self, arxiv_ids: Sequence[str]) -> None:
        return None


class InlineIndexer:
    """Local version: a background task in this process."""

    def __init__(self, pipeline: IndexingPipeline) -> None:
        self._pipeline = pipeline
        # asyncio only keeps weak references, so a task could vanish midway.
        self._tasks: set[asyncio.Task[None]] = set()

    async def submit(self, arxiv_ids: Sequence[str]) -> None:
        if not arxiv_ids:
            return
        task = asyncio.create_task(self._run(list(arxiv_ids)))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def wait(self) -> None:
        """Wait for pending work, before a clean shutdown."""
        await asyncio.gather(*self._tasks)

    async def _run(self, arxiv_ids: list[str]) -> None:
        try:
            failed = await self._pipeline.run(arxiv_ids)
        except Exception:
            logger.exception("Background indexing crashed")
            return
        if failed:
            logger.error("Background indexing failed for %s", ", ".join(failed))


class EcsIndexer:
    """Cloud version: a separate ECS task from the same Docker image.

    The task reads the papers from S3, so save them before calling `submit`.
    """

    def __init__(self, settings: Settings, client: Any = None) -> None:
        if not settings.ecs_cluster or not settings.ecs_indexer_task_definition:
            raise ValueError("Set ECS_CLUSTER and ECS_INDEXER_TASK_DEFINITION")
        self._subnets = _split_list(settings.ecs_subnets)
        if not self._subnets:
            raise ValueError("Set ECS_SUBNETS")
        self._settings = settings
        self._ecs = client or boto3.client("ecs", region_name=settings.aws_region)

    async def submit(self, arxiv_ids: Sequence[str]) -> None:
        if not arxiv_ids:
            return
        ids = [normalize_arxiv_id(arxiv_id) for arxiv_id in arxiv_ids]
        response = await asyncio.to_thread(self._run_task, ids)
        # ECS answers 200 even when it could not start the task.
        if response["failures"] or not response["tasks"]:
            reasons = [failure.get("reason") for failure in response["failures"]]
            raise RuntimeError(f"ECS did not start the indexer: {reasons}")
        logger.info("Started %s for %s", response["tasks"][0]["taskArn"], ids)

    def _run_task(self, ids: list[str]) -> dict[str, Any]:
        settings = self._settings
        return self._ecs.run_task(
            cluster=settings.ecs_cluster,
            taskDefinition=settings.ecs_indexer_task_definition,
            launchType="FARGATE",
            networkConfiguration={
                "awsvpcConfiguration": {
                    "subnets": self._subnets,
                    "securityGroups": _split_list(settings.ecs_security_groups),
                    # Reaches arXiv from a public subnet without a paid NAT gateway.
                    "assignPublicIp": "ENABLED",
                }
            },
            overrides={
                "containerOverrides": [
                    {
                        "name": settings.ecs_indexer_container,
                        "command": ["python", "-m", "app.indexing", "--ids", *ids],
                    }
                ]
            },
        )


def _split_list(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]
