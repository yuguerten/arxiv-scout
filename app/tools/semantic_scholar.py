"""Citation counts from Semantic Scholar."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from datetime import UTC, datetime

import httpx

from app.config import Settings
from app.models import PaperCandidate
from app.tools.arxiv import without_version
from app.tools.http import RequestPacer, request_with_retries

logger = logging.getLogger(__name__)

API_URL = "https://api.semanticscholar.org/graph/v1/paper/batch"
FIELDS = "paperId,externalIds,citationCount,influentialCitationCount"

_INTERVAL_WITH_KEY = 1.1
_INTERVAL_WITHOUT_KEY = 3.5
# Without a key we share one limit with everybody: many calls are refused, but a new
# try a few seconds later often works. The waits are 2, 4, 6 and 8 seconds.
_TRIES = 5
_RETRY_DELAY = 2.0


class SemanticScholarSource:
    """`CitationSource` backed by Semantic Scholar. One instance per process."""

    def __init__(self, settings: Settings) -> None:
        key = settings.semantic_scholar_api_key
        self._headers = {"x-api-key": key.get_secret_value()} if key else {}
        self._pacer = RequestPacer(_INTERVAL_WITH_KEY if key else _INTERVAL_WITHOUT_KEY)

    async def enrich(self, papers: Sequence[PaperCandidate]) -> list[PaperCandidate]:
        """Add citation counts. When rate limited, return the papers unchanged."""

        if not papers:
            return []
        # The API expects arXiv IDs without the v1/v2 suffix.
        ids = [f"ARXIV:{without_version(paper.arxiv_id)}" for paper in papers]
        timeout = httpx.Timeout(connect=15.0, read=60.0, write=15.0, pool=15.0)
        async with self._pacer:
            async with httpx.AsyncClient(timeout=timeout) as client:
                response = await request_with_retries(
                    client,
                    "POST",
                    API_URL,
                    retries=_TRIES,
                    rate_limit_delay=_RETRY_DELAY,
                    params={"fields": FIELDS},
                    json={"ids": ids},
                    headers=self._headers,
                )
        if response.status_code == 429:
            logger.warning("Semantic Scholar rate limit: no citation counts")
            return list(papers)
        response.raise_for_status()

        now = datetime.now(UTC)
        # One entry per ID, in order; null when the paper is unknown.
        return [
            _with_citations(paper, entry, now)
            if entry
            else paper.model_copy(update={"citation_retrieved_at": now})
            for paper, entry in zip(papers, response.json(), strict=True)
        ]


def _with_citations(
    paper: PaperCandidate, entry: dict, retrieved_at: datetime
) -> PaperCandidate:
    return paper.model_copy(
        update={
            "semantic_scholar_id": entry.get("paperId"),
            "citation_count": entry.get("citationCount"),
            "influential_citation_count": entry.get("influentialCitationCount"),
            "citation_source": "semantic_scholar",
            "citation_retrieved_at": retrieved_at,
            "doi": (entry.get("externalIds") or {}).get("DOI") or paper.doi,
        }
    )
