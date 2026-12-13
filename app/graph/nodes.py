"""The steps of one research run.

Each method is a graph node: it reads the state and returns only what changed.
A source that fails becomes a warning, and so does one missing LLM answer. An LLM
outage is raised, so the run stops and can be resumed from its last checkpoint.
"""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Awaitable, Iterable, Sequence
from datetime import date
from typing import TypeVar

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langgraph.types import interrupt
from pydantic import BaseModel, Field

from app.config import Settings
from app.graph import prompts
from app.graph.citations import cited_numbers, normalize_citations, strip_citations
from app.graph.prompts import as_data
from app.graph.state import Citation, Clarification, PaperGrade, ResearchState
from app.llm import NoAnswerError, ask_structured, ask_text
from app.models import PaperCandidate, Passage, Period
from app.ports import Deps
from app.tools.arxiv import without_version
from app.tools.ranking import rank_papers, recent_papers

logger = logging.getLogger(__name__)
T = TypeVar("T")

QUERIES_PER_ROUND = 3
TITLES_PER_ROUND = 8
PAPERS_PER_QUERY = 10
PASSAGES_PER_QUERY = 5
PASSAGES_PER_PAPER = 3  # keeps prompts and checkpoints small
GRADE_BATCH_SIZE = 12
MAX_GRADE_CALLS = 4  # per round; enough for every paper a round can find


# What the LLM must return, next to the nodes that ask for it.
class ClarifyDecision(BaseModel):
    needs_question: bool
    question: str = ""
    refined_question: str = Field(min_length=1)
    prefer_recent: bool = False
    period: Period = Field(default_factory=Period)


class QueryPlan(BaseModel):
    queries: list[str] = Field(min_length=1)
    well_known_papers: list[str] = Field(default_factory=list)


class GradeBatch(BaseModel):
    grades: list[PaperGrade]


class GapList(BaseModel):
    gaps: list[str]


class ResearchNodes:
    def __init__(self, deps: Deps, settings: Settings) -> None:
        self._deps = deps
        self._settings = settings

    async def start(self, state: ResearchState) -> ResearchState:
        """Clear the previous run, in case the thread is used for a new question."""

        return {
            "clarifications": [],
            "refined_question": "",
            "period": Period(),
            "prefer_recent": False,
            "queries": [],
            "tried_queries": [],
            "titles": [],
            "tried_titles": [],
            "well_known": [],
            "candidates": {},
            "passages": {},
            "grades": {},
            "approved": [],
            "gaps": [],
            "round": 0,
            "new_papers_per_round": [],
            "report": "",
            "citations": [],
            "status": "running",
            "warnings": [],
        }

    async def clarify(self, state: ResearchState) -> ResearchState:
        """Decide whether to ask the user something, and restate the question.

        A question to ask is stored as a clarification without an answer. `ask`
        does the pause: LangGraph runs a node again from its first line on resume,
        so pausing here would repeat the LLM call and could change the question.
        """

        question = state["question"]
        answered = state["clarifications"]
        questions_left = self._settings.max_clarifying_questions - len(answered)

        content = [
            as_data("today", date.today()),
            as_data("question", question),
            as_data("clarifications", [item.model_dump() for item in answered]),
        ]
        if questions_left <= 0:
            content.append("No more questions are allowed: set needs_question=false.")
        try:
            decision = await ask_structured(
                self._deps.llm, ClarifyDecision, _chat(prompts.CLARIFY, *content)
            )
        except NoAnswerError as error:
            answers = [item.answer for item in answered]
            return {
                "refined_question": " ".join([question, *answers]),
                "warnings": _warn(state, f"Clarification skipped: {error}"),
            }
        update: ResearchState = {
            "refined_question": decision.refined_question,
            "prefer_recent": decision.prefer_recent,
            "period": decision.period,
        }
        if questions_left > 0 and decision.needs_question and decision.question:
            pending = Clarification(question=decision.question, answer="")
            update["clarifications"] = [*answered, pending]
        return update

    def after_clarify(self, state: ResearchState) -> str:
        pending = state["clarifications"] and not state["clarifications"][-1].answer
        return "ask" if pending else "plan"

    async def ask(self, state: ResearchState) -> ResearchState:
        """Pause until the user answers. Nothing else here, see `clarify`."""

        *answered, pending = state["clarifications"]
        answer = interrupt({"type": "clarification", "question": pending.question})
        done = Clarification(
            question=pending.question,
            answer=str(answer or "").strip() or "(no answer)",
        )
        return {"clarifications": [*answered, done]}

    async def plan(self, state: ResearchState) -> ResearchState:
        """Choose new queries, using what the previous rounds missed."""

        tried = state["tried_queries"]
        rejected = [
            {"title": state["candidates"][arxiv_id].title, "reason": grade.reason}
            for arxiv_id, grade in state["grades"].items()
            if not self._is_approved(grade)
        ]
        warnings = state["warnings"]
        try:
            plan = await ask_structured(
                self._deps.llm,
                QueryPlan,
                _chat(
                    prompts.PLAN,
                    as_data("question", state["refined_question"]),
                    as_data("period", str(state["period"] or "any date")),
                    as_data("tried_queries", tried),
                    as_data("tried_titles", state["tried_titles"]),
                    as_data("gaps", state["gaps"]),
                    as_data("rejected_papers", rejected[-15:]),
                ),
            )
            proposed = plan.queries
            titles = plan.well_known_papers
        except NoAnswerError as error:
            warnings = _warn(state, f"Query planning failed: {error}")
            proposed = [state["refined_question"], *state["gaps"]]
            titles = []

        queries = _only_new(proposed, tried)[:QUERIES_PER_ROUND]
        titles = _only_new(titles, state["tried_titles"])[:TITLES_PER_ROUND]
        found_something = bool(queries or titles)
        if not found_something and not self._has_enough(state["approved"]):
            warnings = [*warnings, "Stopped early: no new query to try."]
        return {
            "queries": queries,
            "tried_queries": [*tried, *queries],
            "titles": titles,
            "tried_titles": [*state["tried_titles"], *titles],
            "round": state["round"] + (1 if found_something else 0),
            "warnings": warnings,
        }

    def after_plan(self, state: ResearchState) -> str:
        return "search" if state["queries"] or state["titles"] else "write"

    async def search(self, state: ResearchState) -> ResearchState:
        """Run the queries on arXiv and the library, look up titles, keep new papers."""

        problems: list[str] = []
        queries = state["queries"]
        from_titles, from_arxiv, from_library = await asyncio.gather(
            self._find_titles(state["titles"], problems),
            asyncio.gather(
                *(
                    _attempt(
                        self._deps.papers.search(
                            query, PAPERS_PER_QUERY, state["period"]
                        ),
                        [],
                        f"arXiv search failed for '{query}'",
                        problems,
                    )
                    for query in queries
                )
            ),
            asyncio.gather(
                *(
                    _attempt(
                        self._deps.library.search(query, PASSAGES_PER_QUERY),
                        [],
                        f"Library search failed for '{query}'",
                        problems,
                    )
                    for query in queries
                )
            ),
        )

        known = state["candidates"]
        new: dict[str, PaperCandidate] = {}
        for paper in (p for papers in (from_titles, *from_arxiv) for p in papers):
            arxiv_id = without_version(paper.arxiv_id)
            if arxiv_id not in known and arxiv_id not in new:
                new[arxiv_id] = paper.model_copy(update={"arxiv_id": arxiv_id})

        found = [passage for passages in from_library for passage in passages]
        passages = _merge_passages(state["passages"], found)
        for arxiv_id in passages:
            if arxiv_id not in known and arxiv_id not in new:
                paper = await self._library_paper(passages[arxiv_id][0], problems)
                if paper is not None:
                    new[arxiv_id] = paper

        # Try again for the papers of earlier rounds that still have no count.
        uncounted = {key: p for key, p in known.items() if not _has_count(p)}
        counted = await self._add_citations({**new, **uncounted}, problems)
        candidates = {**known, **new, **counted}
        return {
            "candidates": candidates,
            "well_known": [
                *state["well_known"],
                *(without_version(paper.arxiv_id) for paper in from_titles),
            ],
            "passages": {key: passages[key] for key in passages if key in candidates},
            "new_papers_per_round": [*state["new_papers_per_round"], len(new)],
            "warnings": _warn(state, *problems),
        }

    async def _find_titles(
        self, titles: Sequence[str], problems: list[str]
    ) -> list[PaperCandidate]:
        if not titles:
            return []
        return await _attempt(
            self._deps.papers.find_titles(titles),
            [],
            "Looking up well-known papers failed",
            problems,
        )

    async def _add_citations(
        self, papers: dict[str, PaperCandidate], problems: list[str]
    ) -> dict[str, PaperCandidate]:
        if not papers:
            return {}
        enriched = await _attempt(
            self._deps.citations.enrich(list(papers.values())),
            None,
            "Citation counts are missing",
            problems,
        )
        if enriched is None:
            return {}
        # By contract a rate limit does not raise: the papers come back unchanged.
        if not any(_has_count(paper) for paper in enriched):
            problems.append("Citation counts are missing (rate limit)")
        return {paper.arxiv_id: paper for paper in enriched}

    async def _library_paper(
        self, passage: Passage, problems: list[str]
    ) -> PaperCandidate | None:
        """Load the paper behind a passage, or rebuild what the passage proves."""

        arxiv_id = without_version(passage.arxiv_id)
        paper = await _attempt(
            self._deps.store.get_paper(passage.arxiv_id),
            None,
            f"Saved paper {arxiv_id} could not be read",
            problems,
        )
        if paper is not None:
            return paper.model_copy(update={"arxiv_id": arxiv_id})
        if not passage.title or passage.published_at is None:
            problems.append(f"Saved paper {arxiv_id} ignored: its metadata is missing")
            return None
        # No abstract: a passage is not one, and is shown to the LLM as a passage.
        return PaperCandidate(
            arxiv_id=arxiv_id,
            title=passage.title,
            arxiv_url=passage.url or f"https://arxiv.org/abs/{arxiv_id}",
            published_at=passage.published_at,
        )

    async def grade(self, state: ResearchState) -> ResearchState:
        """Grade the new papers, then list what the approved ones do not cover."""

        grades = dict(state["grades"])
        to_grade: list[PaperCandidate] = []
        for arxiv_id, paper in state["candidates"].items():
            if arxiv_id in grades:
                continue
            problem = self._rule_problem(
                paper, state["passages"].get(arxiv_id, []), state["period"]
            )
            if problem:
                grades[arxiv_id] = PaperGrade(
                    arxiv_id=arxiv_id, relevant=False, score=0.0, reason=problem
                )
            else:
                to_grade.append(paper)

        problems: list[str] = []
        batches = [
            to_grade[start : start + GRADE_BATCH_SIZE]
            for start in range(0, len(to_grade), GRADE_BATCH_SIZE)
        ][:MAX_GRADE_CALLS]
        for batch_grades in await asyncio.gather(
            *(self._grade_batch(state, batch, problems) for batch in batches)
        ):
            grades.update(batch_grades)
        ungraded = sum(paper.arxiv_id not in grades for paper in to_grade)
        if ungraded:
            problems.append(f"Round {state['round']}: {ungraded} papers not graded")

        approved = self._approved(state, grades)
        update: ResearchState = {"grades": grades, "approved": approved, "gaps": []}
        if not self._is_finished(approved, state["round"]):
            update["gaps"] = await self._find_gaps(state, approved, problems)
        update["warnings"] = _warn(state, *problems)
        return update

    def after_grade(self, state: ResearchState) -> str:
        finished = self._is_finished(state["approved"], state["round"])
        return "write" if finished else "plan"

    def _has_enough(self, approved: Sequence[PaperCandidate]) -> bool:
        return len(approved) >= self._settings.max_papers

    def _is_finished(
        self, approved: Sequence[PaperCandidate], round_number: int
    ) -> bool:
        if round_number >= self._settings.max_rounds:
            return True
        return round_number >= self._settings.min_rounds and self._has_enough(approved)

    def _rule_problem(
        self, paper: PaperCandidate, passages: Sequence[Passage], period: Period
    ) -> str | None:
        """Reject what cannot be judged. Wording is never a reason to reject."""

        if not paper.title:
            return "missing title"
        if not paper.abstract and not passages:
            return "missing abstract"
        if paper.published_at not in period:
            return "outside the requested period"
        if self._settings.enforce_recent_filter and not recent_papers(
            [paper], date.today(), self._settings.recent_days
        ):
            return "outside the requested period"
        return None

    async def _grade_batch(
        self,
        state: ResearchState,
        papers: Sequence[PaperCandidate],
        problems: list[str],
    ) -> dict[str, PaperGrade]:
        shown = [
            {
                "arxiv_id": paper.arxiv_id,
                "title": paper.title,
                "abstract": paper.abstract,
                "passages": _texts(state["passages"].get(paper.arxiv_id, [])),
            }
            for paper in papers
        ]
        try:
            batch = await ask_structured(
                self._deps.llm,
                GradeBatch,
                _chat(
                    prompts.GRADE,
                    as_data("question", state["refined_question"]),
                    as_data("papers", shown),
                ),
            )
        except NoAnswerError as error:
            problems.append(f"Grading failed: {error}")
            return {}
        asked = {paper.arxiv_id for paper in papers}
        by_id = {without_version(grade.arxiv_id): grade for grade in batch.grades}
        return {
            arxiv_id: grade.model_copy(update={"arxiv_id": arxiv_id})
            for arxiv_id, grade in by_id.items()
            if arxiv_id in asked  # the LLM cannot add a paper
        }

    def _is_approved(self, grade: PaperGrade) -> bool:
        return grade.relevant and grade.score >= self._settings.min_relevance_score

    def _approved(
        self, state: ResearchState, grades: dict[str, PaperGrade]
    ) -> list[PaperCandidate]:
        good = {key: grade for key, grade in grades.items() if self._is_approved(grade)}
        ranked = rank_papers(
            [state["candidates"][arxiv_id] for arxiv_id in good],
            {arxiv_id: grade.score for arxiv_id, grade in good.items()},
            date.today(),
            prefer_recent=state["prefer_recent"],
            well_known=state["well_known"],
        )
        return [
            paper.model_copy(
                update={
                    "critic_status": "approved",
                    "critic_reasons": [good[paper.arxiv_id].reason],
                }
            )
            for paper in ranked[: self._settings.max_papers]
        ]

    async def _find_gaps(
        self,
        state: ResearchState,
        approved: Sequence[PaperCandidate],
        problems: list[str],
    ) -> list[str]:
        if not approved:
            return ["No relevant paper found yet: try other terms or a wider scope."]
        shown = [{"title": p.title, "abstract": p.abstract} for p in approved]
        try:
            answer = await ask_structured(
                self._deps.llm,
                GapList,
                _chat(
                    prompts.GAPS,
                    as_data("question", state["refined_question"]),
                    as_data("papers", shown),
                ),
            )
        except NoAnswerError as error:
            problems.append(f"Gaps not analysed: {error}")
            return []
        return answer.gaps[:3]

    async def write(self, state: ResearchState) -> ResearchState:
        """Write the report, check its citations in code, and save the papers."""

        approved = state["approved"]
        if not approved:
            return {
                "report": _nothing_found(state),
                "citations": [],
                "status": "incomplete",
            }
        report, problems = await self._write_report(state)
        used = cited_numbers(report)
        citations = [
            Citation(
                number=number,
                arxiv_id=paper.arxiv_id,
                title=paper.title,
                url=paper.arxiv_url,
            )
            for number, paper in enumerate(approved, start=1)
            if number in used
        ]
        references = "\n".join(
            f"- [{c.number}] {c.title}. arXiv:{c.arxiv_id}. {c.url}" for c in citations
        )
        await self._save(state, problems)
        enough = self._has_enough(approved)
        return {
            "report": f"{report}\n\n## References\n\n{references}",
            "citations": citations,
            "status": "complete" if enough else "incomplete",
            "warnings": _warn(state, *problems),
        }

    async def _write_report(self, state: ResearchState) -> tuple[str, list[str]]:
        """Return a report that cites only approved papers, and any problem met."""

        approved = state["approved"]
        valid = set(range(1, len(approved) + 1))
        shown = [
            {
                "number": number,
                "title": paper.title,
                "authors": paper.authors[:5],
                "published": paper.published_at,
                "citation_count": paper.citation_count,
                "abstract": paper.abstract,
                "passages": _texts(state["passages"].get(paper.arxiv_id, [])),
            }
            for number, paper in enumerate(approved, start=1)
        ]
        messages = _chat(
            prompts.WRITE,
            as_data("user_question", state["question"]),
            as_data("refined_question", state["refined_question"]),
            as_data("papers", shown),
        )
        report = ""
        problems: list[str] = []
        try:
            report = normalize_citations(await ask_text(self._deps.llm, messages))
            problem = _citation_problem(report, valid)
            if problem:
                repair = prompts.REPAIR.format(problem=problem, valid=sorted(valid))
                messages += [AIMessage(report or "(no answer)"), HumanMessage(repair)]
                repaired = await ask_text(self._deps.llm, messages)
                report = normalize_citations(repaired)
        except NoAnswerError as error:
            problems.append(f"Report not finished: {error}")

        invalid = cited_numbers(report) - valid
        if invalid:
            report = strip_citations(report, invalid)
            problems.append(f"Removed citations to unknown papers: {sorted(invalid)}")
        if not cited_numbers(report):
            # Text without any source cannot be checked, so it is not shown.
            problems.append("No cited report: only the paper list is shown")
            report = "Papers found for this question:\n\n" + "\n".join(
                f"- {paper.title} [{number}]"
                for number, paper in enumerate(approved, start=1)
            )
        return report, problems

    async def _save(self, state: ResearchState, problems: list[str]) -> None:
        """Save the approved papers, and index those the library does not have."""

        async def save(paper: PaperCandidate) -> str:
            await self._deps.store.save_paper(paper)
            return paper.arxiv_id

        saved = await asyncio.gather(
            *(
                _attempt(
                    save(paper),
                    None,
                    f"Paper {paper.arxiv_id} was not saved",
                    problems,
                )
                for paper in state["approved"]
            )
        )
        to_index = [key for key in saved if key and key not in state["passages"]]
        if to_index:
            await _attempt(
                self._deps.indexer.submit(to_index),
                None,
                "Papers were not sent to the indexer",
                problems,
            )


def _chat(system: str, *parts: str) -> list[BaseMessage]:
    return [SystemMessage(system), HumanMessage("\n\n".join(parts))]


def _warn(state: ResearchState, *problems: str) -> list[str]:
    return [*state["warnings"], *problems]


async def _attempt(
    call: Awaitable[T], default: T, problem: str, problems: list[str]
) -> T:
    """Await an outside service; when it fails, note the problem and go on."""

    try:
        return await call
    except Exception as error:
        # The user sees only the error type: a message can hold a URL or a key.
        logger.warning("%s: %r", problem, error)
        response = getattr(error, "response", None)
        limited = getattr(response, "status_code", None) == 429
        reason = "rate limit" if limited else type(error).__name__
        problems.append(f"{problem} ({reason})")
        return default


def _citation_problem(report: str, valid: set[int]) -> str | None:
    cited = cited_numbers(report)
    if not cited:
        return "there is no citation"
    if cited - valid:
        return f"unknown numbers {sorted(cited - valid)}"
    return None


def _query_key(query: str) -> frozenset[str]:
    """Same words in another order or case is the same query."""

    return frozenset(re.findall(r"\w+", query.casefold())) - {"and", "or"}


def _has_count(paper: PaperCandidate) -> bool:
    """True once Semantic Scholar answered, even if it does not know the paper."""

    return bool(paper.citation_retrieved_at or paper.citation_count)


def _only_new(proposed: Sequence[str], tried: Sequence[str]) -> list[str]:
    seen = {_query_key(text) for text in tried}
    new: list[str] = []
    for text in proposed:
        key = _query_key(text)
        if key and key not in seen:
            seen.add(key)
            new.append(text.strip())
    return new


def _merge_passages(
    known: dict[str, list[Passage]], found: Iterable[Passage]
) -> dict[str, list[Passage]]:
    """Group passages by paper, without duplicates, first found first.

    `Passage.score` is not used: it is relative to one query, so scores from two
    queries cannot be compared, and a high one does not mean a relevant paper.
    """

    merged = {arxiv_id: list(passages) for arxiv_id, passages in known.items()}
    for passage in found:
        paper = merged.setdefault(without_version(passage.arxiv_id), [])
        seen = any(passage.index == other.index for other in paper)
        if not seen and len(paper) < PASSAGES_PER_PAPER:
            paper.append(passage)
    return merged


def _texts(passages: Sequence[Passage]) -> list[str]:
    return [passage.text for passage in passages]


def _nothing_found(state: ResearchState) -> str:
    """Say what was tried. No LLM here: it would be tempted to fill the hole."""

    found, graded = len(state["candidates"]), len(state["grades"])
    parts = [
        "No paper was approved for this question, so there is no report.",
        f"Papers found: {found}. Papers graded: {graded}. Relevant enough: 0.",
        "Queries tried:\n" + "\n".join(f"- {q}" for q in state["tried_queries"]),
    ]
    if state["period"]:
        parts.append(f"Only papers published from {state['period']} were accepted.")
    if state["warnings"]:
        problems = "\n".join(f"- {warning}" for warning in state["warnings"])
        parts.append(f"Problems that may explain this result:\n{problems}")
    return "\n\n".join(parts)
