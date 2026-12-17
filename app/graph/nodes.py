"""The steps of one research run.

Three phases, as in LangChain's Open Deep Research:
1. Scope (a workflow with the user): clarify <-> ask, scout, brief, confirm.
2. Research (agents): a supervisor assigns topics; researcher agents run in
   parallel and choose their own tool calls.
3. Write (a workflow): the report, with citations checked in code.

Each method is a graph node: it reads the state and returns only what changed.
"""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Awaitable
from datetime import date
from typing import Any, TypeVar

from langchain.agents import create_agent
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langgraph.types import interrupt
from openai import RateLimitError
from pydantic import BaseModel, Field

from app.config import Settings
from app.graph import prompts
from app.graph.citations import UNKNOWN_SOURCE, cited_numbers, strip_citations
from app.graph.guardrails import (
    ClaimGuardrail,
    NumbersGuardrail,
    QuoteGuardrail,
    Source,
    add_findings,
)
from app.graph.prompts import as_data
from app.graph.researcher import parse_result, run_researcher
from app.graph.state import (
    AnchorPaper,
    Citation,
    Clarification,
    Finding,
    KeptPaper,
    ResearchBrief,
    ResearchState,
    ResearchTask,
)
from app.indexing.pdf import extract_text
from app.llm import NoAnswerError, ask_structured
from app.models import PaperCandidate, Period
from app.ports import Deps
from app.research.paper_tools import paper_from_json
from app.tools.arxiv import without_version
from app.tools.ranking import best_papers, rank_papers

logger = logging.getLogger(__name__)
T = TypeVar("T")

NO_REPORT = "No cited report: only the paper list is shown"

SCOUT_RESULTS = 10
PASSAGES_PER_PAPER = 4  # keeps prompts and checkpoints small
LABEL_SCORES = {"direct": 0.6, "partial": 0.4, "background": 0.2}
ABSTRACT_CHARS = 1500  # per paper, when the kept papers are ranked
RANK_GROUP = 5  # with 34 papers at once, both models thought until the token limit
APPROVALS = (
    "ok",
    "okay",
    "yes",
    "y",
    "go",
    "go ahead",
    "looks good",
    "good",
    "fine",
    "correct",
    "start",
    "oui",
    "d accord",
    "daccord",
    "c est bon",
    "parfait",
    "vas y",
    "go on",
    "no change",
    "no changes",
)


class ClarifyDecision(BaseModel):
    needs_question: bool
    question: str = ""
    refined_question: str = Field(min_length=1)
    prefer_recent: bool = False
    period: Period = Field(default_factory=Period)


class ConductResearch(BaseModel):
    """Assign one topic to a researcher. Call it several times for parallel work."""

    topic: str = Field(description="what to research, precisely")
    instructions: str = Field(
        description="terms, anchor papers to follow, evidence wanted, what to avoid"
    )


class ResearchComplete(BaseModel):
    """Stop the research: the brief is covered."""

    reason: str = Field(description="why the findings are enough")


class RankedPaper(BaseModel):
    arxiv_id: str
    score: int = Field(ge=0, le=100, description="how much it helps to answer")
    named_as: str = Field(
        default="", description="the user's exact words naming this paper, or empty"
    )


class Ranking(BaseModel):
    names_in_question: list[str] = Field(
        default_factory=list, description="every paper or model the user names"
    )
    papers: list[RankedPaper]


class ResearchNodes:
    def __init__(self, deps: Deps, settings: Settings) -> None:
        self._deps = deps
        self._settings = settings
        self._tools: dict[str, BaseTool] = {tool.name: tool for tool in deps.tools}

    # Scope ---------------------------------------------------------------

    async def start(self, state: ResearchState) -> ResearchState:
        """Set every field, so the steps never meet a missing one."""

        return {
            "clarifications": [],
            "refined_question": state["question"],
            "period": Period(),
            "prefer_recent": False,
            "scouted": [],
            "brief": None,
            "brief_feedback": "",
            "brief_revisions": 0,
            "brief_confirmed": False,
            "round": 0,
            "pending": [],
            "research_log": [],
            "supervisor_done": False,
            "candidates": {},
            "kept": {},
            "passages": {},
            "new_papers_per_round": [],
            "new_kept_per_round": [],
            "approved": [],
            "report": "",
            "citations": [],
            "status": "running",
            "warnings": [],
        }

    async def clarify(self, state: ResearchState) -> ResearchState:
        """Decide whether to ask the user about the context, and restate it.

        A question to ask is stored as a clarification without an answer; `ask`
        does the pause, because LangGraph runs a node again from its first line
        on resume and this LLM call must not be repeated.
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
        return "ask" if pending else "scout"

    async def ask(self, state: ResearchState) -> ResearchState:
        """Pause until the user answers. Nothing else here, see `clarify`."""

        *answered, pending = state["clarifications"]
        answer = interrupt({"type": "clarification", "question": pending.question})
        done = Clarification(
            question=pending.question,
            answer=str(answer or "").strip() or "(no answer)",
        )
        return {"clarifications": [*answered, done]}

    async def scout(
        self, state: ResearchState, config: RunnableConfig
    ) -> ResearchState:
        """A quick look with the user's own words, before writing the brief."""

        question = state["refined_question"]
        problems: list[str] = []
        dates = _period_args(state["period"])
        calls = [
            (
                "search_openalex",
                {"query": question, "max_results": SCOUT_RESULTS, **dates},
            ),
            (
                "search_openalex",
                {"query": state["question"], "max_results": 5, **dates},
            ),
            ("search_library", {"query": question, "max_results": 6}),
        ]
        results = await asyncio.gather(
            *(self._call_tool(name, args, problems, config) for name, args in calls)
        )
        scouted: dict[str, PaperCandidate] = {}
        for result in results:
            for item in result.get("papers") or []:
                paper = paper_from_json(item)
                if paper is not None:
                    scouted.setdefault(without_version(paper.arxiv_id), paper)
        return {
            "scouted": list(scouted.values()),
            "candidates": {**state["candidates"], **scouted},
            "warnings": _warn(state, *problems),
        }

    async def brief(self, state: ResearchState) -> ResearchState:
        """Write the research brief from the question, the answers and the scouting."""

        scouted = [
            {
                "arxiv_id": paper.arxiv_id,
                "title": paper.title,
                "published": paper.published_at,
                "abstract": paper.abstract[:700],
            }
            for paper in state["scouted"]
        ]
        content = [
            as_data("today", date.today()),
            as_data("question", state["question"]),
            as_data(
                "clarifications",
                [item.model_dump() for item in state["clarifications"]],
            ),
            as_data("refined_question", state["refined_question"]),
            as_data("period", str(state["period"] or "any date")),
            as_data("prefer_recent", state["prefer_recent"]),
            as_data("scouted_papers", scouted),
        ]
        if state["brief"] is not None and state["brief_feedback"]:
            content += [
                as_data("previous_brief", state["brief"].as_text()),
                as_data("user_correction", state["brief_feedback"]),
            ]
        try:
            brief = await ask_structured(
                self._deps.llm, ResearchBrief, _chat(prompts.BRIEF, *content)
            )
        except NoAnswerError as error:
            brief = ResearchBrief(
                topic=state["refined_question"],
                setting="",
                answer_type="",
                subtopics=[state["refined_question"]],
            )
            state = {**state, "warnings": _warn(state, f"Brief not written: {error}")}
        brief = self._checked_brief(brief, state)
        return {"brief": brief, "brief_feedback": "", "warnings": state["warnings"]}

    def after_brief(self, state: ResearchState) -> str:
        # One correction is enough: the corrected brief is used without asking again.
        revised = state["brief_revisions"] >= self._settings.max_brief_revisions
        return "supervise" if revised else "confirm"

    async def confirm(self, state: ResearchState) -> ResearchState:
        """Show the brief and wait: the user approves it or corrects it."""

        brief = state["brief"]
        text = (
            "Here is what I will research:\n\n"
            f"{brief.as_text() if brief else ''}\n\n"
            "Reply OK to start, or say what to change."
        )
        answer = str(interrupt({"type": "brief", "question": text}) or "").strip()
        if approves(answer):
            return {"brief_confirmed": True}
        return {
            "brief_feedback": answer,
            # Kept with the other answers: it can name a paper, see `_ranked`.
            "clarifications": [
                *state["clarifications"],
                Clarification(question="What to change in the brief?", answer=answer),
            ],
            "brief_revisions": state["brief_revisions"] + 1,
        }

    def after_confirm(self, state: ResearchState) -> str:
        return "supervise" if state["brief_confirmed"] else "brief"

    def _checked_brief(
        self, brief: ResearchBrief, state: ResearchState
    ) -> ResearchBrief:
        """Anchors must be real papers seen so far; the user's period wins."""

        known = state["candidates"]
        anchors = []
        for anchor in brief.anchor_papers:
            key = without_version(anchor.arxiv_id.strip())
            if key in known:
                anchors.append(
                    AnchorPaper(arxiv_id=key, title=known[key].title, why=anchor.why)
                )
        subtopics = [s for s in brief.subtopics if s.strip()][:4] or [brief.topic]
        period = brief.period if brief.period else state["period"]
        if state["period"] and not state["brief_feedback"]:
            period = state["period"]
        return brief.model_copy(
            update={
                "anchor_papers": anchors[:5],
                "subtopics": subtopics,
                "period": period,
                "prefer_recent": brief.prefer_recent or state["prefer_recent"],
            }
        )

    # Research ------------------------------------------------------------

    async def supervise(self, state: ResearchState) -> ResearchState:
        """Decide what to research next, or that the research is done."""

        settings = self._settings
        brief = state["brief"]
        if brief is None or state["round"] >= settings.max_supervisor_rounds:
            return {"pending": [], "supervisor_done": True}
        if self._nothing_new(state):
            logger.info("Research stopped early: the last round kept almost nothing")
            return {"pending": [], "supervisor_done": True}
        system = prompts.SUPERVISOR.format(
            max_parallel=settings.max_parallel_researchers,
            round=state["round"] + 1,
            max_rounds=settings.max_supervisor_rounds,
        )
        kept = [
            {
                "arxiv_id": paper.arxiv_id,
                "title": state["candidates"][paper.arxiv_id].title,
                "relevance": paper.relevance,
                "reason": paper.reason,
                "topic": paper.topic,
            }
            for paper in state["kept"].values()
            if paper.arxiv_id in state["candidates"]
        ]
        log = [
            {
                "topic": task.topic,
                "summary": task.summary,
                "kept": task.kept,
                "stopped": task.stop_reason,
            }
            for task in state["research_log"]
        ]
        messages = _chat(
            system,
            as_data("brief", brief.as_text()),
            as_data("finished_research", log),
            as_data("kept_papers", kept),
        )
        tools = [ConductResearch, ResearchComplete]
        model = self._deps.agent_llm.bind_tools(tools)
        if self._deps.agent_fallback is not None:
            model = model.with_fallbacks([self._deps.agent_fallback.bind_tools(tools)])
        try:
            answer = await model.ainvoke(messages)
            calls = getattr(answer, "tool_calls", []) or []
        except Exception as error:
            logger.warning("Supervisor failed: %r", error)
            calls = []
            state = {**state, "warnings": _warn(state, f"Supervisor failed: {error!r}")}

        tasks = [
            ResearchTask(
                topic=str(call["args"].get("topic", "")).strip(),
                instructions=str(call["args"].get("instructions", "")),
            )
            for call in calls
            if call["name"] == "ConductResearch" and call["args"].get("topic")
        ][: settings.max_parallel_researchers]
        complete = any(call["name"] == "ResearchComplete" for call in calls)

        if state["round"] == 0 and not tasks:
            # Never write without researching once: fall back on the brief.
            tasks = [
                ResearchTask(topic=topic, instructions="")
                for topic in brief.subtopics[: settings.max_parallel_researchers]
            ]
            complete = False
        done = complete or not tasks
        return {
            "pending": [] if done else tasks,
            "supervisor_done": done,
            "warnings": state["warnings"],
        }

    def _nothing_new(self, state: ResearchState) -> bool:
        """The last round kept almost no new paper, and there are enough for a report.

        With too few papers the supervisor still gets its other rounds: a first round
        can miss only because it used the wrong words.
        """

        per_round = state["new_kept_per_round"]
        return (
            bool(per_round)
            and per_round[-1] < self._settings.min_new_kept_papers
            and len(state["kept"]) >= self._settings.max_papers
        )

    def after_supervise(self, state: ResearchState) -> str:
        return "write" if state["supervisor_done"] else "research"

    async def research(
        self, state: ResearchState, config: RunnableConfig
    ) -> ResearchState:
        """Run the assigned researchers in parallel and merge what they found."""

        brief = state["brief"]
        assert brief is not None
        round_number = state["round"] + 1
        outcomes = await asyncio.gather(
            *(
                run_researcher(
                    self._deps.agent_llm,
                    self._deps.agent_fallback,
                    self._deps.tools,
                    brief,
                    task,
                    self._settings,
                    config,
                    label=f"R{round_number}.{index} {task.topic[:50]}",
                    already_kept=list(state["kept"]),
                )
                for index, task in enumerate(state["pending"], start=1)
            )
        )
        candidates = dict(state["candidates"])
        kept = dict(state["kept"])
        passages = {key: list(value) for key, value in state["passages"].items()}
        new_papers = 0
        problems = []
        for outcome in outcomes:
            for key, paper in outcome.seen.items():
                if key not in candidates:
                    new_papers += 1
                    candidates[key] = paper
                elif candidates[key].citation_count is None:
                    candidates[key] = paper
            for key, paper in outcome.kept.items():
                kept[key] = _stronger(kept.get(key), paper)
            for key, found in outcome.passages.items():
                merged = passages.setdefault(key, [])
                for passage in found:
                    if all(p.index != passage.index for p in merged):
                        merged.append(passage)
            if outcome.task.stop_reason.startswith("failed"):
                problems.append(
                    f"Researcher on '{outcome.task.topic}' {outcome.task.stop_reason}"
                )
        return {
            "round": round_number,
            "pending": [],
            "research_log": [*state["research_log"], *(o.task for o in outcomes)],
            "candidates": candidates,
            "kept": kept,
            "passages": passages,
            "new_papers_per_round": [*state["new_papers_per_round"], new_papers],
            "new_kept_per_round": [
                *state["new_kept_per_round"],
                len(kept) - len(state["kept"]),
            ],
            "warnings": _warn(state, *problems),
        }

    # Write ---------------------------------------------------------------

    async def write(self, state: ResearchState) -> ResearchState:
        """Rank the kept papers, write the report and check its citations."""

        ranking_problems: list[str] = []
        approved = await self._ranked(state, ranking_problems)
        if not approved:
            return {
                "approved": [],
                "report": _nothing_found(state),
                "citations": [],
                "status": "incomplete",
            }
        state = {**state, "approved": approved}
        report, checks, problems = await self._write_report(state)
        problems = ranking_problems + problems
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
        direct = sum(state["kept"][p.arxiv_id].relevance == "direct" for p in approved)
        enough = (
            len(approved) >= self._settings.max_papers
            and direct > 0
            and NO_REPORT not in problems
        )
        report = f"{report}\n\n## References\n\n{references}"
        if checks:
            report += f"\n\n## Automatic checks\n\n{checks}"
        return {
            "approved": approved,
            "report": report,
            "citations": citations,
            "status": "complete" if enough else "incomplete",
            "warnings": _warn(state, *problems),
        }

    async def _ranked(
        self, state: ResearchState, problems: list[str]
    ) -> list[PaperCandidate]:
        """The kept papers that answer the question best, the named ones first."""

        kept = state["kept"]
        papers = [
            state["candidates"][key] for key in kept if key in state["candidates"]
        ]
        if not papers:
            return []
        brief = state["brief"]
        # What the researchers said, for a paper the model gives no score.
        scores = {key: LABEL_SCORES[paper.relevance] for key, paper in kept.items()}
        named: set[str] = set()
        answers = [item.answer for item in state["clarifications"]]
        user_words = _plain(" ".join([state["question"], *answers]))
        shown = [
            {
                "arxiv_id": paper.arxiv_id,
                "title": paper.title,
                "published": paper.published_at,
                "abstract": paper.abstract[:ABSTRACT_CHARS],
                "why_kept": kept[paper.arxiv_id].reason,
                "evidence": kept[paper.arxiv_id].evidence,
            }
            for paper in papers
        ]
        context = [
            as_data("user_question", state["question"]),
            as_data(
                "clarifications", [c.model_dump() for c in state["clarifications"]]
            ),
            as_data("brief", brief.as_text() if brief else state["refined_question"]),
        ]
        llm = self._deps.rank_llm or self._deps.llm
        groups = [shown[i : i + RANK_GROUP] for i in range(0, len(shown), RANK_GROUP)]
        rankings = await asyncio.gather(
            *(
                _attempt(
                    ask_structured(
                        llm,
                        Ranking,
                        _chat(prompts.RANK, *context, as_data("papers", group)),
                    ),
                    None,
                    f"{len(group)} papers ranked by the researchers' labels only",
                    problems,
                )
                for group in groups
            )
        )
        names: dict[str, str] = {}  # as compared -> as the user wrote it
        found: set[str] = set()
        for ranking in filter(None, rankings):
            # Code checks the names, so that no paper gets in for being known.
            for name in ranking.names_in_question:
                if _plain(name) and _plain(name) in user_words:
                    names.setdefault(_plain(name), name)
            for item in ranking.papers:
                key = without_version(item.arxiv_id.strip())
                if key not in scores:
                    continue
                scores[key] = item.score / 100
                name = _plain(item.named_as)
                if name and name in user_words:
                    named.add(key)
                    found.add(name)
        if all(rankings):
            problems += [
                f"You named '{name}', but its own paper was not kept"
                for plain, name in names.items()
                if not any(plain in other or other in plain for other in found)
            ]
        ranked = rank_papers(
            papers,
            scores,
            named=named,
            prefer_recent=brief.prefer_recent if brief else False,
        )
        return [
            paper.model_copy(
                update={
                    "critic_status": "approved",
                    "critic_reasons": [kept[paper.arxiv_id].reason],
                }
            )
            for paper in best_papers(ranked, self._settings.report_papers)
        ]

    async def _write_report(self, state: ResearchState) -> tuple[str, str, list[str]]:
        """Return the report, the result of its checks, and any problem met.

        The writer is an agent without tools: LangChain attaches guardrails to
        agents, as middleware.
        """

        approved = state["approved"]
        kept = state["kept"]
        valid = set(range(1, len(approved) + 1))
        shown = [
            {
                "number": number,
                "title": paper.title,
                "authors": paper.authors[:5],
                "published": paper.published_at,
                "relevance": kept[paper.arxiv_id].relevance,
                "why_kept": kept[paper.arxiv_id].reason,
                "evidence": kept[paper.arxiv_id].evidence,
                "abstract": paper.abstract,
                "full_text_passages": [
                    p.text
                    for p in state["passages"].get(paper.arxiv_id, [])[
                        :PASSAGES_PER_PAPER
                    ]
                ],
            }
            for number, paper in enumerate(approved, start=1)
        ]
        notes = [
            {"topic": task.topic, "findings": task.summary}
            for task in state["research_log"]
        ]
        brief = state["brief"]
        question = [
            as_data("user_question", state["question"]),
            as_data("brief", brief.as_text() if brief else state["refined_question"]),
        ]
        message = "\n\n".join(
            [*question, as_data("research_notes", notes), as_data("papers", shown)]
        )
        problems: list[str] = []
        sources = await self._sources(state, problems)
        numbers = NumbersGuardrail(valid)
        writer = create_agent(
            self._deps.report_llm or self._deps.llm,
            system_prompt=prompts.WRITE,
            # `after_agent` hooks run from the last to the first: quotes, then claims.
            middleware=[
                numbers,
                ClaimGuardrail(
                    self._deps.llm, sources, self._settings.claim_check_timeout_seconds
                ),
                QuoteGuardrail(sources, not_quotes="\n".join(question)),
            ],
            name="writer",
        )
        findings: list[Finding] = []
        notes_on_checks: list[str] = []
        try:
            result = await writer.ainvoke({"messages": [HumanMessage(message)]})
            report = result["messages"][-1].text
            findings = result.get("findings", [])
            notes_on_checks = result.get("check_notes", [])
        except RateLimitError:
            report = numbers.draft  # the first version, when the repair failed
            problems.append("Report not finished: LLM rate limit reached")

        invalid = cited_numbers(report) - valid
        if not cited_numbers(report) - invalid:
            # Text without any source cannot be checked, so it is not shown.
            problems.append(NO_REPORT)
            report = "Papers found for this question:\n\n" + "\n".join(
                f"- {paper.title} [{number}]"
                for number, paper in enumerate(approved, start=1)
            )
            return report, "", problems
        report, checks = add_findings(report, findings, notes_on_checks)
        if invalid:
            report = strip_citations(report, invalid)
            checks = strip_citations(checks, invalid)
            problems.append(f"Removed citations to unknown papers: {sorted(invalid)}")
        if unknown := len(UNKNOWN_SOURCE.findall(report)):
            problems.append(f"{unknown} claim(s) have no source, marked [?]")
        doubtful = len({finding.sentence for finding in findings})
        if doubtful:
            problems.append(
                f"Not confirmed by their source: {doubtful} sentence(s) of the "
                "report, marked \u26a0"
            )
        return report, checks, problems

    async def _sources(self, state: ResearchState, problems: list[str]) -> list[Source]:
        """The papers of the report with their full text, when it was saved."""

        async def full_text(paper: PaperCandidate) -> str:
            pdf = await self._deps.store.get_pdf(paper.arxiv_id)
            return await asyncio.to_thread(extract_text, pdf) if pdf else ""

        sources = []
        for number, paper in enumerate(state["approved"], start=1):
            text = await _attempt(
                full_text(paper), "", f"Paper {paper.arxiv_id} was not read", problems
            )
            passages = state["passages"].get(paper.arxiv_id, [])
            sources.append(
                Source(
                    number=number,
                    title=paper.title,
                    abstract=paper.abstract,
                    text=text or "\n".join(passage.text for passage in passages),
                )
            )
        return sources

    async def _save(self, state: ResearchState, problems: list[str]) -> None:
        """Save the approved papers, and index those not read in full yet."""

        async def save(paper: PaperCandidate) -> str:
            await self._deps.store.save_paper(paper)
            return paper.arxiv_id

        saved = await asyncio.gather(
            *(
                _attempt(
                    save(paper), None, f"Paper {paper.arxiv_id} was not saved", problems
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

    async def _call_tool(
        self,
        name: str,
        args: dict[str, Any],
        problems: list[str],
        config: RunnableConfig | None = None,
    ) -> dict[str, Any]:
        tool = self._tools.get(name)
        if tool is None:
            problems.append(f"Tool {name} is not available")
            return {}
        result = await _attempt(
            tool.ainvoke(args, config), "", f"{name} failed", problems
        )
        parsed = parse_result(result)
        if problem := parsed.get("error") or parsed.get("warning"):
            problems.append(f"{name}: {problem}")
        return parsed


def approves(answer: str) -> bool:
    """A short yes, or no preference at all, approves the brief."""

    text = re.sub(r"[^\w\s]", " ", answer.casefold())
    text = " ".join(text.split())
    if not text or "no other preference" in text or "go ahead" in text:
        return True
    return len(text.split()) <= 4 and any(
        text == word or text.startswith(word + " ") for word in APPROVALS
    )


def _stronger(old: KeptPaper | None, new: KeptPaper) -> KeptPaper:
    if old is None:
        return new
    order = ["background", "partial", "direct"]
    return new if order.index(new.relevance) > order.index(old.relevance) else old


def _period_args(period: Period) -> dict[str, str]:
    args = {}
    if period.start:
        args["start_date"] = period.start.isoformat()
    if period.end:
        args["end_date"] = period.end.isoformat()
    return args


def _plain(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.lower()))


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


def _nothing_found(state: ResearchState) -> str:
    """Say what was tried. No LLM here: it would be tempted to fill the hole."""

    parts = [
        "No paper was kept for this question, so there is no report.",
        f"Papers seen: {len(state['candidates'])}. Papers kept: 0.",
        "Research done:\n"
        + "\n".join(
            f"- {task.topic}: {task.summary}" for task in state["research_log"]
        ),
    ]
    if state["period"]:
        parts.append(f"Only papers published from {state['period']} were accepted.")
    if state["warnings"]:
        problems = "\n".join(f"- {warning}" for warning in state["warnings"])
        parts.append(f"Problems that may explain this result:\n{problems}")
    return "\n\n".join(parts)
