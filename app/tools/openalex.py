"""OpenAlex: relevance search, citation counts and citation links.

arXiv search needs every word to match. OpenAlex ranks by relevance and knows who
cites whom, which is how researchers find the papers that matter. Only works that
have an arXiv version become candidates: the agent reads full texts from arXiv.
"""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Sequence
from datetime import UTC, date, datetime, timedelta
from typing import Any

import httpx

from app.config import Settings
from app.models import PaperCandidate, Period
from app.tools.arxiv import without_version
from app.tools.http import RequestPacer, request_with_retries, retry_after_seconds

logger = logging.getLogger(__name__)

_INTERVAL = 0.15  # well under the requests a second that OpenAlex allows
_PARALLEL = 5  # researchers work side by side: one slow reply must not block them
_MAX_ABSTRACT_CHARS = 2000
_LONG_WAIT_SECONDS = 60.0  # a longer wait means a spent budget, not a busy second
_FIELDS = (
    "id,display_name,publication_date,cited_by_count,ids,locations,"
    "authorships,abstract_inverted_index,referenced_works"
)
_ARXIV_URL = re.compile(r"arxiv\.org/(?:abs|pdf)/(\d{4}\.\d{4,5})(?:v\d+)?", re.I)
_ARXIV_DOI = re.compile(r"10\.48550/arxiv\.(\d{4}\.\d{4,5})", re.I)


class OpenAlexError(Exception):
    """OpenAlex refused or does not know the paper."""


class OpenAlexNotFound(OpenAlexError):
    """OpenAlex answered 404."""


class OpenAlexBudgetSpent(OpenAlexError):
    """The usage budget is spent: no request can succeed before it resets."""


class OpenAlexSource:
    """One instance per process: requests are paced in memory."""

    def __init__(self, settings: Settings) -> None:
        self._url = settings.openalex_api_url.rstrip("/")
        key = settings.openalex_api_key
        self._key = key.get_secret_value() if key else None
        self._pacer = RequestPacer(_INTERVAL, parallel=_PARALLEL)
        self._spent_until: datetime | None = None

    async def search(
        self, query: str, max_results: int = 10, period: Period | None = None
    ) -> tuple[list[PaperCandidate], int]:
        """Papers ranked by relevance, and how many hits had no arXiv version."""

        filters = _period_filter(period)
        params: dict[str, Any] = {"search": query, "per_page": min(max_results, 50)}
        if filters:
            params["filter"] = filters
        works = (await self._get("/works", params)).get("results", [])
        return _to_papers(works)

    async def citing(
        self,
        arxiv_id: str,
        query: str | None = None,
        max_results: int = 10,
        period: Period | None = None,
    ) -> tuple[list[PaperCandidate], int, int]:
        """Papers that cite this one, most cited first.

        Returns the papers, the hits without an arXiv version, and the total
        number of citing works.
        """

        work = await self._work(arxiv_id)
        filters = [f"cites:{_short_id(work['id'])}"]
        if period_filter := _period_filter(period):
            filters.append(period_filter)
        params: dict[str, Any] = {
            "filter": ",".join(filters),
            "per_page": min(max_results, 50),
        }
        if query:
            params["search"] = query
        else:
            params["sort"] = "cited_by_count:desc"
        payload = await self._get("/works", params)
        papers, skipped = _to_papers(payload.get("results", []))
        return papers, skipped, payload.get("meta", {}).get("count", 0)

    async def references(
        self, arxiv_id: str, max_results: int = 20
    ) -> tuple[list[PaperCandidate], int]:
        """Papers this one cites, most cited first."""

        work = await self._work(arxiv_id)
        ids = [_short_id(ref) for ref in work.get("referenced_works") or []]
        if not ids:
            return [], 0
        works: list[dict] = []
        for start in range(0, len(ids), 50):  # OpenAlex takes 50 IDs per filter
            chunk = "|".join(ids[start : start + 50])
            payload = await self._get(
                "/works", {"filter": f"openalex_id:{chunk}", "per_page": 50}
            )
            works += payload.get("results", [])
        works.sort(key=lambda w: w.get("cited_by_count") or 0, reverse=True)
        papers, skipped = _to_papers(works)
        return papers[:max_results], skipped

    async def enrich(self, papers: Sequence[PaperCandidate]) -> list[PaperCandidate]:
        """Add citation counts. A paper OpenAlex does not know is returned as is."""

        async def one(paper: PaperCandidate) -> PaperCandidate:
            try:
                work = await self._work(paper.arxiv_id)
            except (OpenAlexError, httpx.HTTPError) as error:
                logger.info("No OpenAlex count for %s: %r", paper.arxiv_id, error)
                return paper
            return paper.model_copy(
                update={
                    "citation_count": work.get("cited_by_count"),
                    "citation_source": "openalex",
                    "citation_retrieved_at": datetime.now(UTC),
                }
            )

        return list(await asyncio.gather(*(one(paper) for paper in papers)))

    async def _work(self, arxiv_id: str) -> dict:
        doi = f"10.48550/arXiv.{without_version(arxiv_id)}"
        try:
            return await self._get(f"/works/doi:{doi}", {"select": _FIELDS})
        except OpenAlexNotFound as error:
            raise OpenAlexNotFound(f"{arxiv_id} is not in OpenAlex") from error

    async def _get(self, path: str, params: dict[str, Any]) -> dict:
        params = dict(params)
        params.setdefault("select", _FIELDS)
        if self._key:
            params["api_key"] = self._key
        timeout = httpx.Timeout(connect=15.0, read=60.0, write=15.0, pool=15.0)
        headers = {"User-Agent": "agentic-literature-researcher/0.1"}
        async with self._pacer:
            # Checked inside the pacer: requests that were queued behind the one
            # that found the budget spent stop here too.
            self._check_budget()
            async with httpx.AsyncClient(timeout=timeout, headers=headers) as client:
                response = await request_with_retries(
                    client,
                    "GET",
                    self._url + path,
                    params=params,
                    give_up=_budget_spent,
                )
            if _budget_spent(response):
                self._spent_until = _reset_time(response)
                logger.warning("OpenAlex budget spent until %s", self._spent_until)
                self._check_budget()
        if response.status_code == 404:
            raise OpenAlexNotFound("not found")
        if response.status_code in (401, 402, 403, 429):
            raise OpenAlexError(
                f"OpenAlex refused the request ({response.status_code}); "
                "check OPENALEX_API_KEY"
            )
        response.raise_for_status()
        return response.json()

    def _check_budget(self) -> None:
        if self._spent_until and datetime.now(UTC) < self._spent_until:
            raise OpenAlexBudgetSpent(
                f"OpenAlex usage budget spent until {self._spent_until:%Y-%m-%d %H:%M} "
                "UTC"
            )


def _budget_spent(response: httpx.Response) -> bool:
    """A 429 for a spent budget, unlike one for too many requests a second."""

    if response.status_code != 429:
        return False
    wait = retry_after_seconds(response)
    return "daily_budget" in response.text or (wait or 0) > _LONG_WAIT_SECONDS


def _reset_time(response: httpx.Response) -> datetime:
    """When OpenAlex answers again: what it says, else the next midnight UTC."""

    now = datetime.now(UTC)
    if wait := retry_after_seconds(response):
        return now + timedelta(seconds=wait)
    midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
    return midnight + timedelta(days=1)


def arxiv_id_of(work: dict) -> str | None:
    """The arXiv ID of an OpenAlex work, if it has an arXiv version."""

    doi = (work.get("ids") or {}).get("doi") or ""
    if match := _ARXIV_DOI.search(doi):
        return match.group(1)
    for location in work.get("locations") or []:
        for key in ("landing_page_url", "pdf_url"):
            if match := _ARXIV_URL.search(location.get(key) or ""):
                return match.group(1)
    return None


def _to_papers(works: Sequence[dict]) -> tuple[list[PaperCandidate], int]:
    papers, skipped = [], 0
    now = datetime.now(UTC)
    for work in works:
        arxiv_id = arxiv_id_of(work)
        title = work.get("display_name") or ""
        if not arxiv_id or not title:
            skipped += 1
            continue
        papers.append(
            PaperCandidate(
                arxiv_id=arxiv_id,
                title=title,
                abstract=_abstract(work.get("abstract_inverted_index"))[
                    :_MAX_ABSTRACT_CHARS
                ],
                authors=[
                    (a.get("author") or {}).get("display_name", "")
                    for a in (work.get("authorships") or [])[:10]
                ],
                arxiv_url=f"https://arxiv.org/abs/{arxiv_id}",
                pdf_url=f"https://arxiv.org/pdf/{arxiv_id}",
                published_at=_date(work.get("publication_date")),
                doi=((work.get("ids") or {}).get("doi") or "").removeprefix(
                    "https://doi.org/"
                )
                or None,
                citation_count=work.get("cited_by_count"),
                citation_source="openalex",
                citation_retrieved_at=now,
            )
        )
    return papers, skipped


def _abstract(inverted: dict[str, list[int]] | None) -> str:
    """OpenAlex stores abstracts as word -> positions."""

    if not inverted:
        return ""
    positions = {pos: word for word, places in inverted.items() for pos in places}
    return " ".join(positions[i] for i in sorted(positions))


def _date(value: str | None) -> date:
    try:
        return date.fromisoformat(value or "")
    except ValueError:
        return date(1970, 1, 1)


def _short_id(openalex_id: str) -> str:
    return openalex_id.rsplit("/", 1)[-1]


def _period_filter(period: Period | None) -> str:
    if not period:
        return ""
    parts = []
    if period.start:
        parts.append(f"from_publication_date:{period.start.isoformat()}")
    if period.end:
        parts.append(f"to_publication_date:{period.end.isoformat()}")
    return ",".join(parts)
