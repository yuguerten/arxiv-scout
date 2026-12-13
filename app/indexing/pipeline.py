"""Turn saved papers into searchable passages."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Iterable

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.indexing.pdf import PdfDownloader, extract_text
from app.models import PaperCandidate, Passage
from app.ports import Library, PaperStore
from app.storage.ids import normalize_arxiv_id

logger = logging.getLogger(__name__)

# A scanned paper gives a few stray characters, not real text.
_MIN_TEXT_LENGTH = 500


class IndexingPipeline:
    """Paper store -> PDF -> text -> passages -> library (which embeds them)."""

    def __init__(
        self,
        store: PaperStore,
        library: Library,
        downloader: PdfDownloader | None = None,
    ) -> None:
        self._store = store
        self._library = library
        self._downloader = downloader or PdfDownloader()
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=1500, chunk_overlap=200
        )

    async def run(self, arxiv_ids: Iterable[str]) -> list[str]:
        """Index each paper and return the IDs that failed."""

        failed = []
        for arxiv_id in dict.fromkeys(arxiv_ids):
            try:
                count = await self.index_paper(arxiv_id)
                logger.info("Indexed %s: %d passages", arxiv_id, count)
            except Exception:
                # One bad paper must not stop the others.
                logger.exception("Could not index %s", arxiv_id)
                failed.append(arxiv_id)
        return failed

    async def rebuild(self) -> list[str]:
        """Index again every paper of the store."""
        return await self.run(await self._store.list_paper_ids())

    async def index_paper(self, arxiv_id: str) -> int:
        arxiv_id = normalize_arxiv_id(arxiv_id)
        paper = await self._store.get_paper(arxiv_id)
        if paper is None:
            raise LookupError(f"{arxiv_id} is not in the paper store")
        pdf = await self._store.get_pdf(arxiv_id)
        if pdf is None:
            url = paper.pdf_url or f"https://arxiv.org/pdf/{arxiv_id}"
            pdf = await self._downloader.download(url)
            await self._store.save_pdf(arxiv_id, pdf)
        # Reading a PDF is slow CPU work: keep it off the event loop.
        text = await asyncio.to_thread(extract_text, pdf)
        if len(text) < _MIN_TEXT_LENGTH:
            logger.warning("%s has no usable text, using its abstract", arxiv_id)
            text = paper.abstract
        passages = self._split(paper, text)
        if not passages:
            raise ValueError(f"{arxiv_id} has no text and no abstract")
        await self._library.replace_paper(arxiv_id, passages)
        return len(passages)

    def _split(self, paper: PaperCandidate, text: str) -> list[Passage]:
        return [
            Passage(
                arxiv_id=paper.arxiv_id,
                title=paper.title,
                text=chunk,
                index=index,
                url=paper.arxiv_url,
                published_at=paper.published_at,
            )
            for index, chunk in enumerate(self._splitter.split_text(text))
        ]
