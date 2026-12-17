"""Guardrails on the report, written as LangChain middleware for the writer agent.

LangChain names two kinds of guardrails, and the report gets both:
- deterministic, plain code: `NumbersGuardrail` (every [n] is a paper of the list)
  and `QuoteGuardrail` (the words between quotation marks are in the paper);
- model-based: `ClaimGuardrail` (a second model reads the paper and says whether it
  supports the sentence that cites it).

The last two never change or remove a sentence. They report findings, and the
reader sees a warning sign next to the sentence. Rewriting is avoided on purpose:
asking a model to revise a report can damage citations that were right.
"""

from __future__ import annotations

import asyncio
import logging
import operator
import re
import textwrap
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import Annotated, Any, Literal, NotRequired

from langchain.agents.middleware import AgentMiddleware, AgentState, hook_config
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.runtime import Runtime
from openai import RateLimitError
from pydantic import BaseModel, Field

from app.graph import prompts
from app.graph.citations import (
    UNKNOWN_SOURCE,
    cited_numbers,
    cited_sentences,
    find_quotes,
    match_quote,
    normalize_citations,
)
from app.graph.prompts import as_data
from app.graph.state import Finding
from app.llm import NoAnswerError, ask_structured, without_reasoning

logger = logging.getLogger(__name__)

MAX_REPAIRS = 1
MIN_QUOTE_WORDS = 4  # shorter ones are names and terms, not quotes
# What the judge reads of one paper: most papers fit whole.
MAX_PAPER_CHARS = 80_000
CHUNK_CHARS = 1_500
CHECK_ATTEMPTS = 2
RATE_LIMIT_WAIT_SECONDS = 60.0  # APIs often count requests per minute


@dataclass(frozen=True)
class Source:
    """A numbered paper of the report, with the text to check against."""

    number: int
    title: str
    abstract: str
    text: str = ""  # full text, or the passages read; "" when only the abstract

    @property
    def everything(self) -> str:
        return "\n".join((self.title, self.abstract, self.text))


class ReportState(AgentState):
    findings: NotRequired[Annotated[list[Finding], operator.add]]
    check_notes: NotRequired[Annotated[list[str], operator.add]]


class Verdict(BaseModel):
    sentence: int = Field(description="the id of the sentence")
    evidence: str = Field(
        default="", description="the words of the paper that decide, or empty"
    )
    verdict: Literal["supported", "contradicted", "not_found"]
    reason: str = Field(default="", description="one sentence, at most 20 words")


class Verdicts(BaseModel):
    verdicts: list[Verdict]


class NumbersGuardrail(AgentMiddleware):
    """Every claim cites papers of the list by number. The writer gets one repair."""

    state_schema = ReportState

    def __init__(self, valid: Collection[int]) -> None:
        super().__init__()
        self.valid = set(valid)
        self.draft = ""  # kept if the repair call fails

    @hook_config(can_jump_to=["model"])
    def after_model(
        self, state: ReportState, runtime: Runtime
    ) -> dict[str, Any] | None:
        answers = [m for m in state["messages"] if isinstance(m, AIMessage)]
        answer = answers[-1]
        self.draft = normalize_citations(without_reasoning(answer.text))
        # Same id: it replaces the raw answer instead of adding a message.
        clean = AIMessage(self.draft or "(no answer)", id=answer.id)
        problem = self._problem()
        if problem is None or len(answers) > MAX_REPAIRS:
            return {"messages": [clean]}
        repair = prompts.REPAIR.format(problem=problem, valid=sorted(self.valid))
        return {"messages": [clean, HumanMessage(repair)], "jump_to": "model"}

    def _problem(self) -> str | None:
        cited = cited_numbers(self.draft)
        if not cited:
            return "there is no citation"
        if cited - self.valid:
            return f"unknown numbers {sorted(cited - self.valid)}"
        if UNKNOWN_SOURCE.search(self.draft):
            return "some claims have [?] instead of the number of a paper"
        return None


class QuoteGuardrail(AgentMiddleware):
    """Look for the exact words of every quote in the paper it cites. No LLM."""

    state_schema = ReportState

    def __init__(self, sources: Sequence[Source], not_quotes: str = "") -> None:
        """`not_quotes`: text whose words can be in quotation marks without being a
        quote of a paper, such as the user's question."""

        super().__init__()
        self._sources = {source.number: source for source in sources}
        self._not_quotes = "\n".join([not_quotes, *(s.title for s in sources)])

    def after_agent(
        self, state: ReportState, runtime: Runtime
    ) -> dict[str, Any] | None:
        findings, checked = [], 0
        for quote in find_quotes(state["messages"][-1].text):
            if len(quote.text.split()) < MIN_QUOTE_WORDS:
                continue
            if match_quote(quote.text, self._not_quotes) == "exact":
                continue
            checked += 1
            problem = self._problem(quote.text, quote.numbers)
            if problem:
                findings.append(
                    Finding(
                        check="quote",
                        sentence=quote.sentence,
                        problem=problem,
                        detail=quote.text,
                    )
                )
        if not checked:
            return {"check_notes": ["Quotes: none to check."]}
        found = checked - len(findings)
        note = f"Quotes: {found} of {checked} are word for word in the cited paper."
        return {"findings": findings, "check_notes": [note]}

    def _problem(self, quote: str, numbers: Sequence[int]) -> str | None:
        cited = [self._sources[n] for n in numbers if n in self._sources]
        matches = {match_quote(quote, source.everything) for source in cited}
        if "exact" in matches:
            return None
        where = "".join(f"[{source.number}]" for source in cited)
        others = [
            source.number
            for source in self._sources.values()
            if source not in cited and match_quote(quote, source.everything) == "exact"
        ]
        if others:
            real = "".join(f"[{number}]" for number in others)
            if not cited:
                return f"quote without a citation, its words are in {real}"
            return f"the quoted words are in {real}, not in {where}"
        if "close" in matches:
            return f"the quote is close to the text of {where} but not word for word"
        if not cited:
            return "quote not found in any paper of the list"
        return f"the quoted words were not found in {where}"


class ClaimGuardrail(AgentMiddleware):
    """A second model reads each cited paper and judges the sentences citing it."""

    state_schema = ReportState

    def __init__(
        self, judge: BaseChatModel, sources: Sequence[Source], timeout: float
    ) -> None:
        super().__init__()
        self._judge = judge
        self._sources = list(sources)
        self._timeout = timeout

    async def aafter_agent(
        self, state: ReportState, runtime: Runtime
    ) -> dict[str, Any] | None:
        report = state["messages"][-1].text
        sentences = cited_sentences(report)
        cited = [
            source
            for source in self._sources
            if any(source.number in s.numbers for s in sentences)
        ]
        results = await asyncio.gather(
            *(
                self._check(
                    source,
                    {
                        index: sentence.text
                        for index, sentence in enumerate(sentences, start=1)
                        if source.number in sentence.numbers
                    },
                    report,
                )
                for source in cited
            )
        )
        findings: list[Finding] = []
        judged: set[int] = set()
        missing: set[int] = set()
        for source, (asked, verdicts) in zip(cited, results, strict=True):
            judged |= verdicts.keys()
            missing |= asked - verdicts.keys()
            for index, verdict in sorted(verdicts.items()):
                if verdict.verdict == "supported":
                    continue
                says = (
                    "contradicted by"
                    if verdict.verdict == "contradicted"
                    else "not confirmed by"
                )
                findings.append(
                    Finding(
                        check="claim",
                        sentence=sentences[index - 1].text,
                        problem=f"{says} [{source.number}]",
                        detail=verdict.reason,
                    )
                )
        doubtful = {finding.sentence for finding in findings}
        complete = judged - missing
        confirmed = sum(sentences[i - 1].text not in doubtful for i in complete)
        note = f"Claims: {confirmed} of {len(sentences)} cited sentences are confirmed."
        if missing:
            note += f" {len(missing)} could not be checked completely."
        return {"findings": findings, "check_notes": [note]}

    async def _check(
        self, source: Source, sentences: dict[int, str], report: str
    ) -> tuple[set[int], dict[int, Verdict]]:
        """Return the sentences asked about, and the verdicts that came back."""

        paper = {
            "number": source.number,
            "title": source.title,
            "abstract": source.abstract,
            "text": select_text(source.text, sentences.values()),
        }
        data = "\n\n".join([as_data("report", report), as_data("paper", paper)])
        verdicts: dict[int, Verdict] = {}
        try:
            async with asyncio.timeout(self._timeout):
                for attempt in range(1, CHECK_ATTEMPTS + 1):
                    # A second attempt asks only about what is still missing.
                    left = [
                        {"id": index, "text": text}
                        for index, text in sentences.items()
                        if index not in verdicts
                    ]
                    if not left:
                        break
                    message = f"{data}\n\n{as_data('sentences', left)}"
                    try:
                        answer = await ask_structured(
                            self._judge,
                            Verdicts,
                            [
                                SystemMessage(prompts.CHECK_CLAIMS),
                                HumanMessage(message),
                            ],
                        )
                    except NoAnswerError as error:
                        if attempt == CHECK_ATTEMPTS:
                            raise
                        if isinstance(error.__cause__, RateLimitError):
                            await asyncio.sleep(RATE_LIMIT_WAIT_SECONDS)
                        continue
                    verdicts |= {
                        verdict.sentence: verdict
                        for verdict in answer.verdicts
                        if verdict.sentence in sentences
                    }
        except Exception as error:  # a check that fails must not lose the report
            logger.warning(
                "Claims citing [%d] not all checked: %r", source.number, error
            )
        return set(sentences), verdicts


def select_text(
    text: str, sentences: Collection[str], limit: int = MAX_PAPER_CHARS
) -> str:
    """The whole text when it fits, otherwise the parts closest to the sentences."""

    if len(text) <= limit:
        return text
    chunks = [text[i : i + CHUNK_CHARS] for i in range(0, len(text), CHUNK_CHARS)]
    wanted = _words(" ".join(sentences))
    by_overlap = sorted(
        range(len(chunks)), key=lambda i: (-len(wanted & _words(chunks[i])), i)
    )
    chosen = sorted(by_overlap[: limit // CHUNK_CHARS])
    return "\n[...]\n".join(chunks[i] for i in chosen)


def _words(text: str) -> set[str]:
    return set(re.findall(r"\w{3,}|\d+", text.lower()))


def add_findings(
    report: str, findings: Sequence[Finding], notes: Sequence[str]
) -> tuple[str, str]:
    """Return the report with a sign after each doubtful sentence, and the list."""

    lines = [f"- {note}" for note in notes]
    by_sentence: dict[str, list[Finding]] = {}
    for finding in findings:
        by_sentence.setdefault(finding.sentence, []).append(finding)
    for sentence, found in by_sentence.items():
        if sentence.endswith("|"):  # a table row: the sign goes in its last cell
            marked = f"{sentence[:-1].rstrip()} ⚠ |"
        else:
            marked = f"{sentence} ⚠"
        report = report.replace(sentence, marked, 1)
        why = "; ".join(
            f"{f.problem} ({f.detail})" if f.detail else f.problem for f in found
        )
        plain = textwrap.shorten(sentence.strip("| "), 120, placeholder=" ...")
        lines.append(f"- ⚠ {plain}\n  - {why}")
    return report, "\n".join(lines)
