"""Command run by the ECS task: `python -m app.indexing --ids 2401.00001`."""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from collections.abc import Sequence

from app.config import get_settings
from app.indexing.pipeline import IndexingPipeline

logger = logging.getLogger("app.indexing")


async def index(arxiv_ids: Sequence[str] | None) -> list[str]:
    """Index the given papers, or the whole store when there are none."""

    # Imported here because the factory itself imports the indexing package.
    from app.factory import build_library, build_store

    settings = get_settings()
    if settings.library_backend == "memory":
        logger.warning("LIBRARY_BACKEND=memory: the result is lost when this ends")
    library = build_library(settings)
    try:
        pipeline = IndexingPipeline(build_store(settings), library)
        if arxiv_ids is None:
            return await pipeline.rebuild()
        return await pipeline.run(arxiv_ids)
    finally:
        await library.close()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.indexing")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--ids", nargs="+", metavar="ARXIV_ID")
    group.add_argument(
        "--rebuild", action="store_true", help="index every paper of the store again"
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=get_settings().log_level)
    failed = asyncio.run(index(args.ids))
    if failed:
        logger.error("%d papers failed: %s", len(failed), ", ".join(failed))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
