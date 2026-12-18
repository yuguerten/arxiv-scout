"""One researcher agent, driven by a scripted model and fake paper tools."""

from datetime import date
from typing import Any

import pytest

from app.config import Settings
from app.graph import prompts
from app.graph.researcher import (
    ALREADY_DONE,
    BUDGET_SPENT,
    CLEARED,
    KEEP_REMINDER,
    READS_SPENT,
    Notebook,
    notebook_tools,
    parse_result,
    result_text,
    run_researcher,
)
from app.graph.state import ResearchBrief, ResearchTask
from app.models import Period
from app.research.paper_tools import paper_json
from tests.fakes import FakeChatModel, FakePaperTools, make_paper, tool_call, tool_reply

BRIEF = ResearchBrief(topic="distillation", setting="VLMs", answer_type="evidence")
TASK = ResearchTask(topic="distillation", instructions="use the field's terms")


def settings(**changes: Any) -> Settings:
    return Settings(_env_file=None, **changes)


def model(*replies: Any) -> FakeChatModel:
    return FakeChatModel(script={prompts.RESEARCHER: list(replies)})


def search(query: str) -> Any:
    return tool_reply(tool_call("search_openalex", query=query))


def keep(arxiv_id: str, relevance: str = "direct") -> Any:
    return tool_reply(
        tool_call(
            "keep_paper",
            arxiv_id=arxiv_id,
            relevance=relevance,
            reason="fits",
            evidence="the abstract says so",
        )
    )


def finish(summary: str = "Found one paper.") -> Any:
    return tool_reply(tool_call("finish", summary=summary))


def keep_tool(notebook: Notebook):
    return next(t for t in notebook_tools(notebook) if t.name == "keep_paper")


def keep_args(arxiv_id: str) -> dict[str, str]:
    return {
        "arxiv_id": arxiv_id,
        "relevance": "partial",
        "reason": "fits",
        "evidence": "words",
    }


def test_keep_paper_refuses_a_paper_no_tool_returned() -> None:
    notebook = Notebook(topic="t", period=Period())

    answer = keep_tool(notebook).invoke(keep_args("2401.99999"))

    assert answer.startswith("Not kept: 2401.99999 was not returned")
    assert notebook.kept == {}


def test_keep_paper_refuses_a_paper_outside_the_period() -> None:
    notebook = Notebook(topic="t", period=Period(start=date(2025, 6, 1)))
    notebook.record({"papers": [paper_json(make_paper("2401.00001"))]})

    answer = keep_tool(notebook).invoke(keep_args("2401.00001"))

    assert "outside the period" in answer
    assert notebook.kept == {}


def test_keep_paper_accepts_a_seen_paper_under_any_version() -> None:
    notebook = Notebook(topic="t", period=Period(start=date(2024, 1, 1)))
    notebook.record({"papers": [paper_json(make_paper("2401.00001v2"))]})

    answer = keep_tool(notebook).invoke(keep_args(" 2401.00001v3 "))

    assert answer.startswith("Kept 2401.00001")
    kept = notebook.kept["2401.00001"]
    assert (kept.relevance, kept.topic) == ("partial", "t")


def test_notebook_records_passages_once_and_skips_broken_items() -> None:
    notebook = Notebook(topic="t", period=Period())
    passage = {"arxiv_id": "2401.00001v1", "title": "T", "passage": 2, "text": "x"}
    result = {
        "papers": [{"arxiv_id": "2401.00002"}],  # no title, no date
        "passages": [passage, passage, {"text": "no ID"}],
    }

    notebook.record(result)

    assert notebook.seen == {}
    assert [p.index for p in notebook.passages["2401.00001"]] == [2]


async def test_researcher_keeps_a_paper_it_found_and_finishes() -> None:
    tools = FakePaperTools({"search_openalex": {"q": [make_paper("2401.00001v2")]}})
    llm = model(search("q"), keep("2401.00001v2"), finish("One paper [2401.00001]."))

    outcome = await run_researcher(llm, None, tools.tools(), BRIEF, TASK, settings())

    assert outcome.task.stop_reason == "finished"
    assert outcome.task.summary == "One paper [2401.00001]."
    assert outcome.task.kept == ["2401.00001"]
    assert outcome.task.tool_calls == 1
    assert list(outcome.seen) == ["2401.00001"]
    assert outcome.kept["2401.00001"].topic == "distillation"
    assert "keep_paper" in llm.bound[0] and "read_paper" in llm.bound[0]


async def test_invented_paper_is_refused_inside_the_agent() -> None:
    llm = model(search("q"), keep("2401.12345"), finish())

    outcome = await run_researcher(
        llm, None, FakePaperTools().tools(), BRIEF, TASK, settings()
    )

    assert outcome.kept == {}
    _, messages = llm.calls[2]
    assert messages[-1].text.startswith("Not kept: 2401.12345")


async def test_repeated_call_is_answered_without_running_the_tool_again() -> None:
    tools = FakePaperTools({"search_openalex": {"q": [make_paper("2401.00001")]}})
    llm = model(search("q"), search("q"), finish())

    outcome = await run_researcher(llm, None, tools.tools(), BRIEF, TASK, settings())

    assert len(tools.called("search_openalex")) == 1
    assert outcome.task.tool_calls == 1
    _, messages = llm.calls[2]
    assert messages[-1].text == ALREADY_DONE


async def test_search_budget_refuses_searches_but_lets_the_agent_finish() -> None:
    tools = FakePaperTools()
    llm = model(search("a"), search("b"), search("c"), finish("Summed up."))

    outcome = await run_researcher(
        llm,
        None,
        tools.tools(),
        BRIEF,
        TASK,
        settings(researcher_max_tool_calls=2),
    )

    assert [args["query"] for args in tools.called("search_openalex")] == ["a", "b"]
    _, messages = llm.calls[3]
    assert messages[-1].text == BUDGET_SPENT
    assert outcome.task.stop_reason == "finished"
    assert outcome.task.summary == "Summed up."


async def test_hard_tool_limit_stops_an_agent_that_never_finishes() -> None:
    tools = FakePaperTools()
    queries = [f"q{i}" for i in range(20)]
    llm = model(*(search(q) for q in queries))

    outcome = await run_researcher(
        llm,
        None,
        tools.tools(),
        BRIEF,
        TASK,
        settings(researcher_max_tool_calls=2, researcher_max_model_calls=40),
    )

    assert len(tools.called("search_openalex")) == 2
    assert outcome.task.stop_reason == "limit reached"
    assert outcome.task.summary == "Stopped before finishing; no paper kept."


async def test_model_call_limit_stops_the_agent() -> None:
    tools = FakePaperTools({"search_openalex": {"a": [make_paper("2401.00001")]}})
    llm = model(search("a"), keep("2401.00001"), search("b"), finish())

    outcome = await run_researcher(
        llm,
        None,
        tools.tools(),
        BRIEF,
        TASK,
        settings(researcher_max_model_calls=2),
    )

    assert outcome.task.stop_reason == "limit reached"
    assert outcome.task.kept == ["2401.00001"]
    assert outcome.task.summary.startswith("Stopped before finishing. Kept:")


async def test_failing_researcher_is_reported_not_raised() -> None:
    llm = model(search("a"), ValueError("model broke"))

    outcome = await run_researcher(
        llm, None, FakePaperTools().tools(), BRIEF, TASK, settings()
    )

    assert outcome.task.stop_reason == "failed: ValueError"
    assert outcome.task.tool_calls == 1


async def test_researcher_gets_the_brief_period_and_other_kept_papers() -> None:
    brief = BRIEF.model_copy(update={"period": Period(start=date(2024, 1, 1))})
    llm = model(finish())

    await run_researcher(
        llm,
        None,
        FakePaperTools().tools(),
        brief,
        TASK,
        settings(),
        already_kept=["2301.00001"],
    )

    message = llm.prompts_for(prompts.RESEARCHER)[0]
    assert '"start_date": "2024-01-01"' in message
    assert '"2301.00001"' in message


@pytest.mark.parametrize(
    "content",
    [
        '{"papers": [], "note": "x"}',
        [{"type": "text", "text": '{"papers": [], '}, {"text": '"note": "x"}'}],
    ],
)
def test_result_parsing_accepts_text_and_blocks(content: Any) -> None:
    assert parse_result(content) == {"papers": [], "note": "x"}


def test_result_parsing_gives_an_empty_dict_for_anything_else() -> None:
    assert parse_result("not json") == {}
    assert parse_result("[1, 2]") == {}
    assert parse_result(None) == {}
    assert result_text(["a", {"text": "b"}, {"type": "image"}]) == "ab"
    assert result_text(3) == "3"


async def test_fallback_model_answers_when_the_main_one_fails() -> None:
    main = model(ConnectionError("down"))
    backup = model(finish("From the backup."))

    outcome = await run_researcher(
        main, backup, FakePaperTools().tools(), BRIEF, TASK, settings()
    )

    assert outcome.task.stop_reason == "finished"
    assert outcome.task.summary == "From the backup."


def read(arxiv_id: str, question: str) -> Any:
    return tool_reply(tool_call("read_paper", arxiv_id=arxiv_id, question=question))


async def test_read_budget_refuses_more_full_text_reads() -> None:
    tools = FakePaperTools()
    llm = model(read("2401.00001", "a"), read("2401.00002", "b"), finish("Done."))

    outcome = await run_researcher(
        llm, None, tools.tools(), BRIEF, TASK, settings(researcher_max_reads=1)
    )

    assert len(tools.called("read_paper")) == 1
    _, messages = llm.calls[2]
    assert messages[-1].text == READS_SPENT
    assert outcome.task.stop_reason == "finished"


async def test_results_carry_a_reminder_after_many_calls_without_a_kept_paper() -> None:
    tools = FakePaperTools()
    queries = [f"q{i}" for i in range(7)]
    llm = model(*(search(q) for q in queries), finish("Done."))

    await run_researcher(llm, None, tools.tools(), BRIEF, TASK, settings())

    first = KEEP_REMINDER.split("{")[0]
    _, early = llm.calls[1]
    _, late = llm.calls[6]
    assert first not in early[-1].text
    assert first in late[-1].text


async def test_old_results_are_cleared_but_kept_papers_stay(monkeypatch) -> None:
    monkeypatch.setattr("app.graph.researcher.CLEAR_RESULTS_ABOVE_TOKENS", 1000)
    papers = {
        f"q{i}": [make_paper(f"2401.0000{i}", abstract="long words " * 200)]
        for i in range(1, 6)
    }
    tools = FakePaperTools({"search_openalex": papers})
    llm = model(
        search("q1"),
        keep("2401.00001"),
        *(search(f"q{i}") for i in range(2, 6)),
        finish(),
    )

    outcome = await run_researcher(llm, None, tools.tools(), BRIEF, TASK, settings())

    _, sent = llm.calls[-1]  # what the model got before it finished
    results = [m for m in sent if m.type == "tool"]
    cleared = [m.name for m in results if m.text == CLEARED]
    assert cleared == ["search_openalex", "search_openalex"]  # q1, q2
    assert [m.name for m in results if m.text != CLEARED] == [
        "keep_paper",
        "search_openalex",
        "search_openalex",
        "search_openalex",
    ]
    # The notebook saw every paper, cleared or not.
    assert len(outcome.seen) == 5 and list(outcome.kept) == ["2401.00001"]
    # Code adds notes at the end, so the model still knows what it saw.
    notes = sent[-1]
    assert notes.type == "human" and notes.text.startswith("Your notes")
    assert "- 2401.00001 (direct)" in notes.text
    assert "2401.00002 (2025) Paper 2401.00002" in notes.text
    assert 'search_openalex {"query": "q1"}' in notes.text


async def test_no_notes_while_nothing_is_cleared() -> None:
    tools = FakePaperTools({"search_openalex": {"q": [make_paper("2401.00001")]}})
    llm = model(search("q"), finish())

    await run_researcher(llm, None, tools.tools(), BRIEF, TASK, settings())

    _, sent = llm.calls[-1]
    assert sent[-1].type == "tool"


async def test_a_researcher_that_never_finishes_stops_at_its_model_call_limit() -> None:
    papers = {f"q{i}": [make_paper(f"2401.{i:05d}")] for i in range(60)}
    llm = model(*(search(f"q{i}") for i in range(60)))
    limits = settings(researcher_max_model_calls=25, researcher_max_tool_calls=60)

    outcome = await run_researcher(
        llm,
        None,
        FakePaperTools({"search_openalex": papers}).tools(),
        BRIEF,
        TASK,
        limits,
    )

    assert outcome.task.stop_reason == "limit reached"
    assert len(llm.calls) == 25
