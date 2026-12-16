"""Ways to index without making the user wait."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Sequence

from app.indexing.pipeline import IndexingPipeline

logger = logging.getLogger(__name__)


class NoIndexer:
    """Adds nothing to the library, so evaluation runs stay independent."""

    async def submit(self, arxiv_ids: Sequence[str]) -> None:
        return None


class InlineIndexer:
    """A background task in this process."""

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
