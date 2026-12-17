"""arXiv search."""

from __future__ import annotations

import asyncio
import re
import xml.etree.ElementTree as ET
from collections.abc import Callable, Sequence
from datetime import date

import httpx

from app.config import Settings
from app.models import PaperCandidate, Period
from app.tools.http import RequestPacer, request_with_retries
from app.tools.ranking import recent_papers

ATOM = "http://www.w3.org/2005/Atom"
NS = {"atom": ATOM}

_STOPWORDS = {
    "and",
    "are",
    "can",
    "does",
    "for",
    "how",
    "or",
    "the",
    "about",
    "after",
    "also",
    "between",
    "from",
    "into",
    "more",
    "over",
    "than",
    "that",
    "their",
    "these",
    "this",
    "using",
    "what",
    "when",
    "where",
    "which",
    "with",
}

_MIN_INTERVAL_SECONDS = 3.5  # arXiv asks for one request every three seconds
_MAX_IDS = 100  # papers asked for by ID in one request
_MAX_TITLE_RESULTS = 100  # a short title also matches many other papers
_MAX_ABSTRACT_CHARS = 2000  # arXiv allows 1920: the end often holds the results


def build_arxiv_query(query: str, any_word: bool = False) -> str:
    """Render natural or phrase-planned text as a fielded arXiv query.

    Every word must match, or with `any_word` at least one.
    """

    joiner = " OR " if any_word else " AND "

    if '"' not in query and not re.search(r"\b(?:AND|OR|ANDNOT)\b", query):
        concepts = re.split(r"[.,;:!?()\n]+", query)
    else:
        concepts = []
        for match in re.finditer(r'"([^"]+)"|([a-zA-Z][a-zA-Z0-9-]*)', query):
            value = match.group(1) or match.group(2)
            if value.casefold() in {"and", "or", "andnot"}:
                continue
            concepts.append(value)

    def normalise_tokens(value: str) -> list[str]:
        return [
            token
            for token in re.findall(r"[a-z0-9]+", value.casefold())
            if len(token) >= 3
            and token not in _STOPWORDS
            and token
            not in {
                "date",
                "dates",
                "last",
                "only",
                "papers",
                "query",
                "recent",
                "years",
            }
            and not token.isdigit()
            and not (len(token) == 4 and token.startswith(("19", "20")))
        ]

    def token_clause(token: str) -> str:
        variants = [token]
        if token.endswith("ies") and len(token) > 4:
            variants.append(f"{token[:-3]}y")
        elif token.endswith("s") and not token.endswith("ss") and len(token) > 4:
            variants.append(token[:-1])
        fields = [field for term in variants for field in (f"ti:{term}", f"abs:{term}")]
        return f"({' OR '.join(fields)})"

    clauses: list[str] = []
    for concept in concepts:
        tokens = normalise_tokens(concept)
        if not tokens:
            continue
        if len(tokens) == 1:
            clause = token_clause(tokens[0])
        else:
            phrase = " ".join(tokens)
            fallback = joiner.join(token_clause(token) for token in tokens)
            clause = f'(ti:"{phrase}" OR abs:"{phrase}" OR ({fallback}))'
        if clause not in clauses:
            clauses.append(clause)

    if not clauses:
        raise ValueError("arXiv query must contain at least one searchable term")
    return joiner.join(clauses)


def _submitted(period: Period) -> str:
    """arXiv keeps the date of the first version, like our `published_at`."""

    start = f"{period.start:%Y%m%d}" if period.start else "19910101"
    end = f"{period.end or date.today():%Y%m%d}"
    return f"submittedDate:[{start}0000 TO {end}2359]"


def _title_key(title: str) -> str:
    return " ".join(re.findall(r"\w+", title.casefold()))


def _has_title(paper: PaperCandidate, wanted: set[str]) -> bool:
    """Compare whole titles, or the name before the colon ("Toolformer: ...")."""

    name = paper.title.split(":")[0]
    return _title_key(paper.title) in wanted or _title_key(name) in wanted


def without_version(arxiv_id: str) -> str:
    """Drop the v1/v2 suffix: two versions are the same paper."""

    return re.sub(r"v[0-9]+\Z", "", arxiv_id.strip())


def _clean_text(value: str | None) -> str:
    return re.sub(r"\s+", " ", value or "").strip()


def parse_arxiv_feed(xml_payload: str) -> list[PaperCandidate]:
    """Parse an arXiv Atom response into validated paper candidates."""

    root = ET.fromstring(xml_payload)
    papers: list[PaperCandidate] = []
    for entry in root.findall("atom:entry", NS):
        entry_id = _clean_text(entry.findtext("atom:id", default="", namespaces=NS))
        arxiv_id = entry_id.rsplit("/abs/", 1)[-1]
        if not arxiv_id:
            continue

        published_raw = _clean_text(
            entry.findtext("atom:published", default="", namespaces=NS)
        )
        published_at = date.fromisoformat(published_raw[:10])
        updated_raw = _clean_text(
            entry.findtext("atom:updated", default="", namespaces=NS)
        )
        links = entry.findall("atom:link", NS)
        pdf_url = next(
            (
                link.attrib.get("href")
                for link in links
                if link.attrib.get("title") == "pdf"
            ),
            None,
        )
        authors = [
            _clean_text(author.findtext("atom:name", default="", namespaces=NS))
            for author in entry.findall("atom:author", NS)
        ]
        papers.append(
            PaperCandidate(
                arxiv_id=arxiv_id,
                title=_clean_text(
                    entry.findtext("atom:title", default="", namespaces=NS)
                ),
                abstract=_clean_text(
                    entry.findtext("atom:summary", default="", namespaces=NS)
                ),
                authors=[author for author in authors if author],
                arxiv_url=f"https://arxiv.org/abs/{arxiv_id}",
                pdf_url=pdf_url,
                published_at=published_at,
                updated_at=date.fromisoformat(updated_raw[:10])
                if updated_raw
                else None,
            )
        )
    return papers


class _IdBatch:
    """Paper IDs that wait for the same request."""

    def __init__(self) -> None:
        self.ids: set[str] = set()
        self.request: asyncio.Task[None] | None = None


class ArxivSource:
    """`PaperSource` backed by the arXiv API. One instance per process.

    It runs exactly the query it receives: choosing queries, and not repeating
    them, is the job of the graph. Papers it has seen are remembered, so asking for
    one by ID again costs no request.
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._pacer = RequestPacer(_MIN_INTERVAL_SECONDS)
        self._seen: dict[str, PaperCandidate] = {}
        self._next_batch: _IdBatch | None = None

    async def search(
        self,
        query: str,
        max_results: int = 10,
        period: Period | None = None,
        any_word: bool = False,
    ) -> list[PaperCandidate]:
        search_query = build_arxiv_query(query, any_word)
        if period:
            search_query = f"({search_query}) AND {_submitted(period)}"
        return await self._fetch(search_query, max_results)

    async def find_titles(self, titles: Sequence[str]) -> list[PaperCandidate]:
        """Look up every title in one request, to stay under the arXiv limit."""

        wanted = {key for title in titles if (key := _title_key(title))}
        if not wanted:
            return []
        query = " OR ".join(f'ti:"{key}"' for key in sorted(wanted))
        papers = await self._fetch(query, _MAX_TITLE_RESULTS)
        return [paper for paper in papers if _has_title(paper, wanted)]

    async def get_papers(self, arxiv_ids: Sequence[str]) -> list[PaperCandidate]:
        """The papers with these IDs. Unknown IDs are skipped.

        Calls that wait for their turn at the same time share one request.
        """

        ids = list(dict.fromkeys(without_version(i) for i in arxiv_ids if i.strip()))
        missing = [i for i in ids if i not in self._seen]
        if missing:
            batch = self._next_batch
            if batch is None or len(batch.ids) + len(missing) > _MAX_IDS:
                batch = self._next_batch = _IdBatch()
            batch.ids.update(missing)
            if batch.request is None:
                batch.request = asyncio.create_task(self._request_ids(batch))
            # One cancelled caller must not cancel the request of the others.
            await asyncio.shield(batch.request)
        return [self._seen[i] for i in ids if i in self._seen]

    async def _request_ids(self, batch: _IdBatch) -> None:
        def params() -> dict:
            if self._next_batch is batch:  # its turn came: later calls wait again
                self._next_batch = None
            ids = sorted(batch.ids)
            return {"id_list": ",".join(ids), "max_results": len(ids)}

        try:
            await self._get(params)
        finally:
            if self._next_batch is batch:  # failed before its turn: start a new one
                self._next_batch = None

    async def _fetch(self, search_query: str, max_results: int) -> list[PaperCandidate]:
        params = {
            "search_query": search_query,
            "start": 0,
            "max_results": max_results,
            "sortBy": "relevance",
            "sortOrder": "descending",
        }
        return await self._get(lambda: params)

    async def _get(self, params: Callable[[], dict]) -> list[PaperCandidate]:
        """`params` is called when the request starts, after the wait."""

        timeout = httpx.Timeout(connect=15.0, read=60.0, write=15.0, pool=15.0)
        headers = {"User-Agent": "agentic-literature-researcher/0.1"}
        async with self._pacer:
            async with httpx.AsyncClient(timeout=timeout, headers=headers) as client:
                response = await request_with_retries(
                    client, "GET", self._settings.arxiv_api_url, params=params()
                )
                response.raise_for_status()

        papers = [
            paper.model_copy(update={"abstract": paper.abstract[:_MAX_ABSTRACT_CHARS]})
            for paper in parse_arxiv_feed(response.text)
        ]
        if self._settings.enforce_recent_filter:
            papers = recent_papers(papers, date.today(), self._settings.recent_days)
        self._seen.update({without_version(p.arxiv_id): p for p in papers})
        return papers
