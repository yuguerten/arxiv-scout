"""Draw a map of the saved papers: similar papers appear close together."""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from app.config import get_settings
from app.embeddings import build_embeddings
from app.visualization.embeddings import save_embedding_plot


async def main(output_path: Path) -> None:
    from app.factory import build_store

    settings = get_settings()
    store = build_store(settings)
    papers = [await store.get_paper(id_) for id_ in await store.list_paper_ids()]
    # One vector per paper, from its abstract: the library has one per passage.
    vectors = await build_embeddings(settings).aembed_documents(
        [f"{paper.title}\n\n{paper.abstract}" for paper in papers]
    )
    saved_path = save_embedding_plot(papers, vectors, output_path)
    print(f"Saved a map of {len(papers)} papers to {saved_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot the saved papers")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/paper_embeddings.png"),
        help="PNG output path",
    )
    args = parser.parse_args()
    asyncio.run(main(args.output))
