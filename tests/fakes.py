"""In-memory stand-ins for the ports and the LLM."""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import date
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field

from app.models import PaperCandidate, Passage, Period
from app.ports import Deps


def make_paper(arxiv_id: str, **changes: Any) -> PaperCandidate:
    values: dict[str, Any] = {
        "title": f"Paper {arxiv_id}",
        "abstract": f"Abstract of {arxiv_id}.",
        "authors": ["Author"],
        "arxiv_url": f"https://arxiv.org/abs/{arxiv_id}",
        "published_at": date(2025, 1, 1),
    }
    return PaperCandidate(arxiv_id=arxiv_id, **(values | changes))


class FakeChatModel(BaseChatModel):
    """Answers from a script: `{system prompt: [reply, reply, ...]}`.

    A reply is a text, a dict sent as JSON, an exception to raise, or a function of
    the user message. A call that is not in the script fails the test.
    """

    script: dict[str, list[Any]]
    calls: list[tuple[str, list[BaseMessage]]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "fake"

    def prompts_for(self, prompt: str) -> list[str]:
        """The user messages sent so far with this system prompt."""

        return [messages[1].text for name, messages in self.calls if name == prompt]

    def _generate(
        self, messages: list[BaseMessage], *args: Any, **kwargs: Any
    ) -> ChatResult:
        name = next(p for p in self.script if messages[0].text.startswith(p))
        self.calls.append((name, list(messages)))
        if not self.script[name]:
            raise AssertionError(f"unexpected LLM call: {name[:60]}")
        reply = self.script[name].pop(0)
        if callable(reply):
            reply = reply(messages[1].text)
        if isinstance(reply, Exception):
            raise reply
        text = json.dumps(reply) if isinstance(reply, dict) else reply
        return ChatResult(generations=[ChatGeneration(message=AIMessage(text))])


class FakePaperSource:
    def __init__(
        self,
        results: dict[str, list[PaperCandidate] | Exception],
        titles: dict[str, PaperCandidate] | None = None,
    ) -> None:
        self.results = results
        self.titles = titles or {}
        self.requested_titles: list[str] = []
        self.queries: list[str] = []
        self.periods: list[Period | None] = []

    async def search(
        self, query: str, max_results: int = 10, period: Period | None = None
    ) -> list[PaperCandidate]:
        self.queries.append(query)
        self.periods.append(period)
        result = self.results.get(query, [])
        if isinstance(result, Exception):
            raise result
        return result[:max_results]

    async def find_titles(self, titles: Sequence[str]) -> list[PaperCandidate]:
        self.requested_titles += titles
        return [self.titles[title] for title in titles if title in self.titles]


class FakeCitationSource:
    def __init__(
        self, error: Exception | None = None, rate_limited: bool = False
    ) -> None:
        self.error = error
        self.rate_limited = rate_limited
        self.requested: list[str] = []

    async def enrich(self, papers: Sequence[PaperCandidate]) -> list[PaperCandidate]:
        self.requested += [paper.arxiv_id for paper in papers]
        if self.error:
            raise self.error
        if self.rate_limited:
            return list(papers)
        return [paper.model_copy(update={"citation_count": 7}) for paper in papers]


class FakeStore:
    def __init__(
        self, papers: Sequence[PaperCandidate] = (), broken_ids: Sequence[str] = ()
    ) -> None:
        self.papers = {paper.arxiv_id: paper for paper in papers}
        self.broken_ids = broken_ids

    async def save_paper(self, paper: PaperCandidate) -> None:
        if paper.arxiv_id in self.broken_ids:
            raise OSError("disk full")
        self.papers[paper.arxiv_id] = paper

    async def get_paper(self, arxiv_id: str) -> PaperCandidate | None:
        return self.papers.get(arxiv_id)


class FakeLibrary:
    def __init__(
        self, passages: Sequence[Passage] = (), error: Exception | None = None
    ) -> None:
        self.passages = list(passages)
        self.error = error

    async def search(self, query: str, limit: int = 10) -> list[Passage]:
        if self.error:
            raise self.error
        return self.passages[:limit]


class FakeIndexer:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.submitted: list[str] = []

    async def submit(self, arxiv_ids: Sequence[str]) -> None:
        if self.error:
            raise self.error
        self.submitted += arxiv_ids


def make_deps(llm: BaseChatModel, **overrides: Any) -> Deps:
    values: dict[str, Any] = {
        "papers": FakePaperSource({}),
        "citations": FakeCitationSource(),
        "store": FakeStore(),
        "library": FakeLibrary(),
        "indexer": FakeIndexer(),
    }
    return Deps(llm=llm, **(values | overrides))
