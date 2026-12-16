"""In-memory stand-ins for the ports, the paper tools and the LLM."""

from __future__ import annotations

import itertools
import json
import re
from collections.abc import Callable, Sequence
from datetime import date
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import BaseTool, StructuredTool
from pydantic import Field

from app.models import PaperCandidate, Passage, Period
from app.ports import Deps
from app.research.paper_tools import paper_json
from app.tools.arxiv import without_version

_call_ids = itertools.count(1)


def make_paper(arxiv_id: str, **changes: Any) -> PaperCandidate:
    values: dict[str, Any] = {
        "title": f"Paper {arxiv_id}",
        "abstract": f"Abstract of {arxiv_id}.",
        "authors": ["Author"],
        "arxiv_url": f"https://arxiv.org/abs/{arxiv_id}",
        "published_at": date(2025, 1, 1),
    }
    return PaperCandidate(arxiv_id=arxiv_id, **(values | changes))


def tool_call(name: str, **args: Any) -> dict[str, Any]:
    """One tool call, with a fresh ID, as a model would send it."""

    return {"name": name, "args": args, "id": f"call_{next(_call_ids)}"}


def tool_reply(*tool_calls: dict[str, Any], text: str = "") -> AIMessage:
    """A model reply that calls these tools."""

    return AIMessage(text, tool_calls=list(tool_calls))


class FakeChatModel(BaseChatModel):
    """Answers from a script: `{system prompt prefix: replies}`.

    `replies` is a list used in order, or a function of all the messages that
    returns one reply. A reply is a text, a dict sent as JSON, an `AIMessage`
    (for tool calls), an exception to raise, or a function of the user message.
    A call that is not in the script fails the test. `bind_tools` returns the
    model itself, so supervisors and agents can be driven too.
    """

    script: dict[str, Any]
    calls: list[tuple[str, list[BaseMessage]]] = Field(default_factory=list)
    bound: list[list[str]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "fake"

    def prompts_for(self, prompt: str) -> list[str]:
        """The user messages sent so far with this system prompt."""

        return [messages[1].text for name, messages in self.calls if name == prompt]

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> FakeChatModel:
        self.bound.append([_tool_name(tool) for tool in tools])
        return self

    def _generate(
        self, messages: list[BaseMessage], *args: Any, **kwargs: Any
    ) -> ChatResult:
        name = next((p for p in self.script if messages[0].text.startswith(p)), "")
        if not name:
            raise AssertionError(f"unexpected LLM call: {messages[0].text[:60]}")
        self.calls.append((name, list(messages)))
        replies = self.script[name]
        if callable(replies):
            reply = replies(messages)
        elif replies:
            reply = replies.pop(0)
        else:
            raise AssertionError(f"unexpected LLM call: {name[:60]}")
        if callable(reply):
            reply = reply(messages[1].text)
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, AIMessage):
            message = reply.model_copy()
        else:
            message = AIMessage(json.dumps(reply) if isinstance(reply, dict) else reply)
        return ChatResult(generations=[ChatGeneration(message=message)])


def by_topic(replies: dict[str, list[Any]]) -> Callable[[list[BaseMessage]], Any]:
    """Script researchers that run in parallel: each topic has its own replies.

    The topic is read from the assignment in the researcher's first message.
    """

    def reply(messages: list[BaseMessage]) -> Any:
        match = re.search(r"<assignment>(.*?)</assignment>", messages[1].text)
        topic = json.loads(match.group(1))["topic"] if match else ""
        if not replies.get(topic):
            raise AssertionError(f"unexpected researcher call on {topic!r}")
        return replies[topic].pop(0)

    return reply


def _tool_name(tool: Any) -> str:
    return getattr(tool, "name", None) or getattr(tool, "__name__", str(tool))


class FakePaperTools:
    """The MCP paper tools, with the same names and arguments.

    `results[tool][key]` is what a call returns, where the key is the query, or
    the arXiv ID for citing_papers, references and read_paper. A result is a
    list of papers, a dict sent as JSON, or an exception to raise. Anything not
    in `results` returns no paper.
    """

    def __init__(self, results: dict[str, dict[str, Any]] | None = None) -> None:
        self.results = results or {}
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def answer(self, name: str, key: str, args: dict[str, Any]) -> str:
        self.calls.append((name, args))
        found = self.results.get(name, {}).get(key, {"papers": [], "note": ""})
        if isinstance(found, Exception):
            raise found
        if isinstance(found, list):
            found = {"papers": [paper_json(paper) for paper in found]}
        return json.dumps(found)

    def tools(self) -> list[BaseTool]:
        async def search_arxiv(
            query: str,
            max_results: int = 10,
            start_date: str | None = None,
            end_date: str | None = None,
        ) -> str:
            """Keyword search on arXiv titles and abstracts."""
            args = {"query": query, "start_date": start_date, "end_date": end_date}
            return self.answer("search_arxiv", query, args)

        async def search_openalex(
            query: str,
            max_results: int = 10,
            start_date: str | None = None,
            end_date: str | None = None,
        ) -> str:
            """Relevance-ranked search over scholarly works."""
            args = {"query": query, "start_date": start_date, "end_date": end_date}
            return self.answer("search_openalex", query, args)

        async def lookup_titles(titles: list[str]) -> str:
            """Check exact paper titles on arXiv."""
            return self.answer("lookup_titles", "|".join(titles), {"titles": titles})

        async def citing_papers(
            arxiv_id: str,
            query: str | None = None,
            max_results: int = 10,
            start_date: str | None = None,
            end_date: str | None = None,
        ) -> str:
            """Papers that cite a given paper."""
            args = {"arxiv_id": arxiv_id, "query": query}
            return self.answer("citing_papers", arxiv_id, args)

        async def references(arxiv_id: str, max_results: int = 15) -> str:
            """Papers that a given paper cites."""
            return self.answer("references", arxiv_id, {"arxiv_id": arxiv_id})

        async def search_library(query: str, max_results: int = 8) -> str:
            """Hybrid search over passages already read."""
            return self.answer("search_library", query, {"query": query})

        async def read_paper(
            arxiv_id: str, question: str, max_passages: int = 5
        ) -> str:
            """Read a paper's full text: the passages that answer a question."""
            args = {"arxiv_id": arxiv_id, "question": question}
            return self.answer("read_paper", arxiv_id, args)

        functions = (
            search_arxiv,
            search_openalex,
            lookup_titles,
            citing_papers,
            references,
            search_library,
            read_paper,
        )
        return [StructuredTool.from_function(coroutine=f) for f in functions]

    def called(self, name: str) -> list[dict[str, Any]]:
        return [args for tool, args in self.calls if tool == name]


class FakePaperSource:
    """arXiv: search results by query, papers by title and by ID."""

    def __init__(
        self,
        results: dict[str, list[PaperCandidate] | Exception] | None = None,
        titles: dict[str, PaperCandidate] | None = None,
        papers: Sequence[PaperCandidate] = (),
        error: Exception | None = None,
    ) -> None:
        self.results = results or {}
        self.titles = titles or {}
        self.papers = {without_version(paper.arxiv_id): paper for paper in papers}
        self.error = error  # raised by get_papers
        self.requested_titles: list[str] = []
        self.requested_ids: list[str] = []
        self.queries: list[str] = []
        self.periods: list[Period | None] = []

    async def search(
        self,
        query: str,
        max_results: int = 10,
        period: Period | None = None,
        any_word: bool = False,
    ) -> list[PaperCandidate]:
        query = f"any:{query}" if any_word else query
        self.queries.append(query)
        self.periods.append(period)
        result = self.results.get(query, [])
        if isinstance(result, Exception):
            raise result
        return result[:max_results]

    async def find_titles(self, titles: Sequence[str]) -> list[PaperCandidate]:
        self.requested_titles += titles
        return [self.titles[title] for title in titles if title in self.titles]

    async def get_papers(self, arxiv_ids: Sequence[str]) -> list[PaperCandidate]:
        self.requested_ids += arxiv_ids
        if self.error:
            raise self.error
        ids = [without_version(arxiv_id) for arxiv_id in arxiv_ids]
        return [self.papers[key] for key in ids if key in self.papers]


class FakeOpenAlex:
    """OpenAlex: each method returns its result, or raises `error`."""

    def __init__(
        self,
        papers: Sequence[PaperCandidate] = (),
        skipped: int = 0,
        total: int = 0,
        error: Exception | None = None,
    ) -> None:
        self.papers = list(papers)
        self.skipped = skipped
        self.total = total
        self.error = error
        self.requests: list[tuple[str, Any]] = []

    async def search(
        self, query: str, max_results: int = 10, period: Period | None = None
    ) -> tuple[list[PaperCandidate], int]:
        self.requests.append(("search", (query, period)))
        if self.error:
            raise self.error
        return self.papers[:max_results], self.skipped

    async def citing(
        self,
        arxiv_id: str,
        query: str | None = None,
        max_results: int = 10,
        period: Period | None = None,
    ) -> tuple[list[PaperCandidate], int, int]:
        self.requests.append(("citing", (arxiv_id, query, period)))
        if self.error:
            raise self.error
        return self.papers[:max_results], self.skipped, self.total

    async def references(
        self, arxiv_id: str, max_results: int = 20
    ) -> tuple[list[PaperCandidate], int]:
        self.requests.append(("references", arxiv_id))
        if self.error:
            raise self.error
        return self.papers[:max_results], self.skipped


class FakeStore:
    def __init__(
        self,
        papers: Sequence[PaperCandidate] = (),
        broken_ids: Sequence[str] = (),
        pdfs: dict[str, bytes] | None = None,
    ) -> None:
        self.papers = {paper.arxiv_id: paper for paper in papers}
        self.pdfs = pdfs or {}
        self.broken_ids = broken_ids

    async def save_paper(self, paper: PaperCandidate) -> None:
        if paper.arxiv_id in self.broken_ids:
            raise OSError("disk full")
        self.papers[paper.arxiv_id] = paper

    async def get_paper(self, arxiv_id: str) -> PaperCandidate | None:
        return self.papers.get(arxiv_id)

    async def get_pdf(self, arxiv_id: str) -> bytes | None:
        return self.pdfs.get(arxiv_id)


class FakeLibrary:
    """Passages by paper. Search returns them all, in order."""

    def __init__(
        self, passages: Sequence[Passage] = (), error: Exception | None = None
    ) -> None:
        self.papers: dict[str, list[Passage]] = {}
        for passage in passages:
            self.papers.setdefault(passage.arxiv_id, []).append(passage)
        self.error = error
        self.paper_queries: list[tuple[str, str]] = []

    async def search(self, query: str, limit: int = 10) -> list[Passage]:
        if self.error:
            raise self.error
        return [p for found in self.papers.values() for p in found][:limit]

    async def search_paper(
        self, arxiv_id: str, query: str, limit: int = 5
    ) -> list[Passage]:
        self.paper_queries.append((arxiv_id, query))
        return self.papers.get(arxiv_id, [])[:limit]

    async def replace_paper(self, arxiv_id: str, passages: Sequence[Passage]) -> None:
        self.papers[arxiv_id] = list(passages)

    async def has_paper(self, arxiv_id: str) -> bool:
        return arxiv_id in self.papers

    async def close(self) -> None:
        pass


class FakePipeline:
    """Indexes a paper by putting one passage per text into the library."""

    def __init__(
        self, library: FakeLibrary, texts: Sequence[str] = (), fails: bool = False
    ) -> None:
        self.library = library
        self.texts = list(texts)
        self.fails = fails
        self.indexed: list[str] = []

    async def index_paper(self, arxiv_id: str) -> int:
        self.indexed.append(arxiv_id)
        if self.fails:
            raise OSError("PDF download failed")
        passages = [
            Passage(arxiv_id=arxiv_id, title="T", text=text, index=index)
            for index, text in enumerate(self.texts)
        ]
        await self.library.replace_paper(arxiv_id, passages)
        return len(passages)


class FakeIndexer:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.submitted: list[str] = []

    async def submit(self, arxiv_ids: Sequence[str]) -> None:
        if self.error:
            raise self.error
        self.submitted += arxiv_ids


def make_deps(
    llm: BaseChatModel, agent_llm: BaseChatModel | None = None, **overrides: Any
) -> Deps:
    """Deps with fakes. The agent model is `llm` unless one is given."""

    values: dict[str, Any] = {
        "tools": FakePaperTools().tools(),
        "store": FakeStore(),
        "indexer": FakeIndexer(),
        "agent_fallback": None,
    }
    return Deps(llm=llm, agent_llm=agent_llm or llm, **(values | overrides))
