import logging
from datetime import UTC, date, datetime

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel

from app.checkpoints import open_checkpointer
from app.graph.state import (
    AnchorPaper,
    Citation,
    Clarification,
    KeptPaper,
    ResearchBrief,
    ResearchState,
    ResearchTask,
)
from app.models import PaperCandidate, Passage, Period

CONFIG = {"configurable": {"thread_id": "thread-1"}}

PAPER = PaperCandidate(
    arxiv_id="2501.00001",
    title="A paper",
    arxiv_url="https://arxiv.org/abs/2501.00001",
    published_at=date(2025, 1, 1),
    citation_retrieved_at=datetime(2025, 2, 1, tzinfo=UTC),
)
PASSAGE = Passage(arxiv_id="2501.00001", title="A paper", text="Some text")
TASK = ResearchTask(
    topic="t",
    instructions="i",
    summary="s",
    kept=[PAPER.arxiv_id],
    tool_calls=3,
    stop_reason="finished",
)
BRIEF = ResearchBrief(
    topic="t",
    setting="s",
    answer_type="evidence",
    key_terms=["k"],
    anchor_papers=[AnchorPaper(arxiv_id=PAPER.arxiv_id, title="A paper", why="w")],
    subtopics=["a"],
    exclusions=["b"],
    period=Period(start=date(2023, 1, 1)),
    prefer_recent=True,
)
FULL_STATE: ResearchState = {
    "question": "q",
    "clarifications": [Clarification(question="Which?", answer="This")],
    "refined_question": "q, this",
    "period": Period(start=date(2023, 1, 1)),
    "prefer_recent": True,
    "scouted": [PAPER],
    "brief": BRIEF,
    "brief_feedback": "",
    "brief_revisions": 1,
    "brief_confirmed": True,
    "round": 1,
    "pending": [TASK],
    "research_log": [TASK],
    "supervisor_done": True,
    "candidates": {PAPER.arxiv_id: PAPER},
    "kept": {
        PAPER.arxiv_id: KeptPaper(
            arxiv_id=PAPER.arxiv_id,
            relevance="direct",
            reason="fits",
            evidence="e",
            topic="t",
        )
    },
    "passages": {PAPER.arxiv_id: [PASSAGE]},
    "new_papers_per_round": [1],
    "new_kept_per_round": [1],
    "approved": [PAPER],
    "report": "Report [1]",
    "citations": [
        Citation(number=1, arxiv_id=PAPER.arxiv_id, title="A", url=PAPER.arxiv_url)
    ],
    "status": "complete",
    "warnings": ["w"],
}


class NotAllowed(BaseModel):
    value: int = 1


def make_graph(checkpointer, result):
    def clarify(state):
        interrupt({"type": "clarification", "question": "Which?"})
        return result

    builder = StateGraph(ResearchState)
    builder.add_node("clarify", clarify)
    builder.add_edge(START, "clarify")
    builder.add_edge("clarify", END)
    return builder.compile(checkpointer=checkpointer)


def test_every_state_field_survives_serialization(caplog):
    assert set(FULL_STATE) == set(ResearchState.__annotations__), "update FULL_STATE"
    serde = open_checkpointer().serde
    with caplog.at_level(logging.WARNING):
        assert serde.loads_typed(serde.dumps_typed(FULL_STATE)) == FULL_STATE
    assert not caplog.records


def test_unknown_class_is_not_rebuilt():
    serde = open_checkpointer().serde
    loaded = serde.loads_typed(serde.dumps_typed(NotAllowed()))
    assert not isinstance(loaded, NotAllowed)


async def test_a_paused_run_resumes_with_its_state(caplog):
    graph = make_graph(open_checkpointer(), FULL_STATE)
    await graph.ainvoke({"question": "q"}, CONFIG)
    assert (await graph.aget_state(CONFIG)).interrupts[0].value["question"] == "Which?"

    with caplog.at_level(logging.WARNING):
        await graph.ainvoke(Command(resume="This"), CONFIG)
    assert (await graph.aget_state(CONFIG)).values == FULL_STATE
    assert not caplog.records
