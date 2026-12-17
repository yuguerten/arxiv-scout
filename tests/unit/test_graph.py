"""The whole graph, with scripted models and fake paper tools."""

import json
import re
from datetime import date
from typing import Any

import pytest
from langgraph.types import Command

from app.checkpoints import open_checkpointer
from app.config import Settings
from app.graph import build_graph, prompts
from app.graph.nodes import ConductResearch, ResearchComplete, approves
from tests.fakes import (
    FakeChatModel,
    FakeIndexer,
    FakePaperTools,
    FakeStore,
    by_topic,
    make_deps,
    make_paper,
    tool_call,
    tool_reply,
)

QUESTION = "distill vlm"
REFINED = "How to distill vision-language models?"
CLEAR = {"needs_question": False, "refined_question": REFINED}
SUPERVISOR = prompts.SUPERVISOR.splitlines()[0]
A, B = "2401.00001", "2401.00002"


def settings(**changes: Any) -> Settings:
    return Settings(_env_file=None, **({"max_papers": 2} | changes))


def brief(**changes: Any) -> dict[str, Any]:
    values = {
        "topic": "Distilling VLMs",
        "setting": "vision-language models",
        "answer_type": "evidence",
        "key_terms": ["knowledge distillation"],
        "anchor_papers": [{"arxiv_id": f"{A}v1", "title": "wrong title"}],
        "subtopics": ["s1", "s2"],
    }
    return values | changes


def conduct(*topics: str) -> Any:
    return tool_reply(
        *(
            tool_call("ConductResearch", topic=topic, instructions="go")
            for topic in topics
        )
    )


def complete() -> Any:
    return tool_reply(tool_call("ResearchComplete", reason="covered"))


def search(query: str) -> Any:
    return tool_reply(tool_call("search_openalex", query=query))


def keep(arxiv_id: str, relevance: str = "direct") -> Any:
    return tool_reply(
        tool_call(
            "keep_paper",
            arxiv_id=arxiv_id,
            relevance=relevance,
            reason=f"about {arxiv_id}",
            evidence="the abstract",
        )
    )


def finish(summary: str) -> Any:
    return tool_reply(tool_call("finish", summary=summary))


def researchers() -> dict[str, list[Any]]:
    """s1 keeps A, s2 keeps B."""

    return {
        "s1": [search("q1"), keep(A), finish(f"A works [{A}].")],
        "s2": [search("q2"), keep(B, "partial"), finish(f"B helps [{B}].")],
    }


def paper_tools() -> FakePaperTools:
    return FakePaperTools(
        {
            "search_openalex": {
                REFINED: [make_paper(f"{A}v2")],
                "q1": [make_paper(A)],
                "q2": [make_paper(f"{B}v1")],
            }
        }
    )


def confirm_all(messages: list[Any]) -> dict[str, Any]:
    """The judge finds every sentence supported."""

    return {
        "verdicts": [
            {"sentence": sentence["id"], "verdict": "supported"}
            for sentence in sent_data(messages, "sentences")
        ]
    }


def rank_all(
    named: dict[str, str] | None = None, names: tuple[str, ...] = (), **scores: int
) -> Any:
    """The ranking model. Papers get 80, 70, ... in the order they were sent."""

    def rank(messages: list[Any]) -> dict[str, Any]:
        papers = [
            {
                "arxiv_id": paper["arxiv_id"],
                "score": scores.get(paper["title"], 80 - 10 * index),
                "named_as": (named or {}).get(paper["arxiv_id"], ""),
            }
            for index, paper in enumerate(sent_data(messages, "papers"))
        ]
        return {"papers": papers, "names_in_question": list(names)}

    return rank


def sent_data(messages: list[Any], tag: str) -> Any:
    return json.loads(
        re.search(rf"<{tag}>(.*?)</{tag}>", messages[1].text)[1]  # type: ignore[index]
    )


def script(**replies: Any) -> FakeChatModel:
    default: dict[str, Any] = {
        "clarify": [CLEAR],
        "brief": [brief()],
        "supervisor": [conduct("s1", "s2"), complete()],
        "researcher": by_topic(researchers()),
        "write": ["A works [1]. B helps in part [2]."],
        "check": confirm_all,
        "rank": rank_all(),
    }
    keys = {
        "clarify": prompts.CLARIFY,
        "brief": prompts.BRIEF,
        "supervisor": SUPERVISOR,
        "researcher": prompts.RESEARCHER,
        "write": prompts.WRITE,
        "check": prompts.CHECK_CLAIMS,
        "rank": prompts.RANK,
    }
    return FakeChatModel(
        script={keys[name]: value for name, value in (default | replies).items()}
    )


async def run(
    llm: FakeChatModel,
    answers: tuple[str, ...] = ("ok",),
    config: Settings | None = None,
    **overrides: Any,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run to the end, answering each pause in turn. Returns state and pauses."""

    config = config or settings()
    graph = build_graph(
        make_deps(llm, **({"tools": paper_tools().tools()} | overrides)),
        config,
        open_checkpointer(),  # the strict serializer of the app
    )
    thread = {"configurable": {"thread_id": "t1"}}
    pauses = []
    result = await graph.ainvoke({"question": QUESTION}, thread)
    for answer in answers:
        interrupts = (await graph.aget_state(thread)).interrupts
        if not interrupts:
            break
        pauses.append(interrupts[0].value)
        result = await graph.ainvoke(Command(resume=answer), thread)
    assert not (await graph.aget_state(thread)).interrupts, "the run did not finish"
    return result, pauses


async def test_happy_path_asks_confirms_researches_and_cites() -> None:
    ask = {"needs_question": True, "question": "Which field?", "refined_question": "x"}
    llm = script(clarify=[ask, CLEAR])
    tools, store, indexer = paper_tools(), FakeStore(), FakeIndexer()

    result, pauses = await run(
        llm,
        ("Vision-language models", "ok"),
        tools=tools.tools(),
        store=store,
        indexer=indexer,
    )

    assert [p["type"] for p in pauses] == ["clarification", "brief"]
    assert pauses[0]["question"] == "Which field?"
    assert "Distilling VLMs" in pauses[1]["question"]
    assert result["clarifications"][0].answer == "Vision-language models"
    assert result["brief_confirmed"] is True
    assert [p.arxiv_id for p in result["scouted"]] == [A]
    assert [t.topic for t in result["research_log"]] == ["s1", "s2"]
    assert [t.stop_reason for t in result["research_log"]] == ["finished"] * 2
    assert result["round"] == 1
    assert set(result["kept"]) == {A, B}
    assert [c.number for c in result["citations"]] == [1, 2]
    assert {c.arxiv_id for c in result["citations"]} == {A, B}
    assert "## References" in result["report"]
    assert result["status"] == "complete"
    assert result["warnings"] == []
    assert set(store.papers) == {A, B}
    assert sorted(indexer.submitted) == [A, B]
    assert llm.bound[0] == ["ConductResearch", "ResearchComplete"]
    # The second supervisor round sees what the researchers found.
    second = [m for name, m in llm.calls if name == SUPERVISOR][1][1].text
    assert f"A works [{A}]." in second and '"relevance": "partial"' in second


async def test_scout_uses_the_question_both_ways_and_the_library() -> None:
    tools = paper_tools()

    await run(script(), tools=tools.tools())

    queries = [args["query"] for args in tools.called("search_openalex")]
    assert queries[:2] == [REFINED, QUESTION]
    assert tools.called("search_library") == [{"query": REFINED}]


async def test_brief_correction_rewrites_it_once_and_starts_research() -> None:
    llm = script(brief=[brief(), brief(topic="Distilling VLMs for robots")])

    result, pauses = await run(llm, ("Focus on robotics", "ok"))

    assert [p["type"] for p in pauses] == ["brief"]
    second = llm.prompts_for(prompts.BRIEF)[1]
    assert "<user_correction>" in second and "Focus on robotics" in second
    assert result["brief"].topic == "Distilling VLMs for robots"
    assert result["brief_revisions"] == 1
    assert result["brief_feedback"] == ""
    assert result["brief_confirmed"] is False
    assert result["status"] == "complete"


@pytest.mark.parametrize(
    ("answer", "approved"),
    [
        ("ok", True),
        ("OK!", True),
        ("Yes, go ahead", True),
        ("looks good to me", True),
        ("", True),
        ("Oui", True),
        ("c'est bon", True),
        ("No other preference, thanks for asking", True),
        ("ok but only papers after 2023", False),
        ("Focus on robotics", False),
        ("no", False),
    ],
)
def test_approves(answer: str, approved: bool) -> None:
    assert approves(answer) is approved


async def test_supervisor_without_tool_call_falls_back_on_the_subtopics() -> None:
    llm = script(supervisor=["I would research both parts.", complete()])

    result, _ = await run(llm)

    assert [t.topic for t in result["research_log"]] == ["s1", "s2"]
    assert [t.instructions for t in result["research_log"]] == ["", ""]
    assert set(result["kept"]) == {A, B}


async def test_failing_supervisor_still_researches_the_subtopics() -> None:
    llm = script(supervisor=[ConnectionError("down"), complete()])

    result, _ = await run(llm)

    assert [t.topic for t in result["research_log"]] == ["s1", "s2"]
    assert any("Supervisor failed" in w for w in result["warnings"])


async def test_max_supervisor_rounds_stops_the_loop() -> None:
    llm = script(
        supervisor=[conduct("s1")],
        researcher=by_topic({"s1": researchers()["s1"]}),
        write=["A works [1]."],
    )

    result, _ = await run(llm, config=settings(max_supervisor_rounds=1, max_papers=1))

    assert result["round"] == 1
    assert len([name for name, _ in llm.calls if name == SUPERVISOR]) == 1
    assert result["status"] == "complete"


def repeat_round(**changes: Any) -> Any:
    """Round 2 keeps the same paper as round 1, and the supervisor wants round 3."""

    again = {
        "s1": [search("q1"), keep(A), finish("A.")],
        "s2": [search("q1"), keep(A), finish("A again.")],
        "s3": [search("q2"), keep(B), finish("B.")],
    }
    llm = script(
        supervisor=[conduct("s1"), conduct("s2"), conduct("s3"), complete()],
        researcher=by_topic(again),
        write=["A works [1]."],
    )
    return llm, run(llm, config=settings(**({"max_papers": 1} | changes)))


async def test_research_stops_when_a_round_keeps_nothing_new() -> None:
    llm, running = repeat_round(min_new_kept_papers=1)
    result, _ = await running

    assert result["new_kept_per_round"] == [1, 0]
    assert [t.topic for t in result["research_log"]] == ["s1", "s2"]
    # The supervisor is not even asked again.
    assert len([name for name, _ in llm.calls if name == SUPERVISOR]) == 2


@pytest.mark.parametrize(
    "changes",
    [
        {"min_new_kept_papers": 1, "max_papers": 2},  # too few papers for a report
        {"min_new_kept_papers": 0},  # rule off
    ],
)
async def test_research_goes_on_after_a_poor_round(changes: dict[str, int]) -> None:
    _, running = repeat_round(**changes)
    result, _ = await running

    assert [t.topic for t in result["research_log"]] == ["s1", "s2", "s3"]
    assert set(result["kept"]) == {A, B}


async def test_supervisor_cannot_start_more_researchers_than_allowed() -> None:
    llm = script(supervisor=[conduct("s1", "s2", "s3"), complete()])

    result, _ = await run(llm, config=settings(max_parallel_researchers=2))

    assert [t.topic for t in result["research_log"]] == ["s1", "s2"]


async def test_no_kept_paper_gives_an_honest_report_without_writing() -> None:
    nothing = {
        "s1": [search("q1"), finish("Nothing on s1.")],
        "s2": [search("q2"), finish("Nothing on s2.")],
    }
    llm = script(researcher=by_topic(nothing), write=[])

    result, _ = await run(llm)

    assert result["report"].startswith("No paper was kept for this question")
    assert "- s1: Nothing on s1." in result["report"]
    assert result["citations"] == []
    assert result["approved"] == []
    assert result["status"] == "incomplete"
    assert llm.prompts_for(prompts.WRITE) == []


async def test_failing_researcher_becomes_a_warning() -> None:
    work = researchers()
    work["s2"] = [ValueError("broken")]
    llm = script(researcher=by_topic(work), write=["A works [1]."])

    result, _ = await run(llm)

    assert set(result["kept"]) == {A}
    assert "Researcher on 's2' failed: ValueError" in result["warnings"]
    assert result["status"] == "incomplete"  # one paper, max_papers is 2


async def test_anchors_never_seen_are_dropped_and_titles_come_from_tools() -> None:
    anchors = [
        {"arxiv_id": f"{A}v1", "title": "wrong title", "why": "original"},
        {"arxiv_id": "2499.99999", "title": "Invented"},
    ]
    llm = script(brief=[brief(anchor_papers=anchors)])

    result, _ = await run(llm)

    [anchor] = result["brief"].anchor_papers
    assert (anchor.arxiv_id, anchor.title, anchor.why) == (
        A,
        f"Paper {A}v2",
        "original",
    )


async def test_period_from_clarify_wins_over_the_brief() -> None:
    clarify = CLEAR | {"period": {"start": "2024-01-01"}}
    llm = script(clarify=[clarify], brief=[brief(period={"start": "2020-01-01"})])
    tools = paper_tools()

    result, _ = await run(llm, tools=tools.tools())

    assert result["period"].start == date(2024, 1, 1)
    assert result["brief"].period.start == date(2024, 1, 1)
    assert tools.called("search_openalex")[0]["start_date"] == "2024-01-01"
    researcher_message = llm.prompts_for(prompts.RESEARCHER)[0]
    assert '"start_date": "2024-01-01"' in researcher_message


async def test_brief_falls_back_on_the_question_when_the_llm_fails() -> None:
    llm = script(
        brief=["not json", "still not json"],
        supervisor=[conduct("s1"), complete()],
        researcher=by_topic({"s1": researchers()["s1"]}),
        write=["A works [1]."],
    )

    result, _ = await run(llm, config=settings(max_papers=1))

    assert result["brief"].subtopics == [REFINED]
    assert any("Brief not written" in w for w in result["warnings"])


async def test_unknown_citation_is_removed_after_one_repair() -> None:
    llm = script(write=["A works [1][7].", "A works [1][7]."])

    result, _ = await run(llm)

    assert "[7]" not in result["report"]
    assert [c.number for c in result["citations"]] == [1]
    assert "Removed citations to unknown papers: [7]" in result["warnings"]


async def test_report_without_citation_is_replaced_by_the_paper_list() -> None:
    llm = script(write=["No sources here.", "Still none."])

    result, _ = await run(llm)

    assert result["report"].startswith("Papers found for this question")
    assert [c.number for c in result["citations"]] == [1, 2]
    assert result["status"] == "incomplete"


async def test_claim_without_a_source_is_repaired_then_reported() -> None:
    fixed, _ = await run(script(write=["A works [1]. B works [?].", "A works [1]."]))
    stuck, _ = await run(script(write=["A works [1]. B works [?]."] * 2))

    assert "[?]" not in fixed["report"] and fixed["warnings"] == []
    assert "1 claim(s) have no source, marked [?]" in stuck["warnings"]


async def test_tool_errors_in_scouting_become_warnings() -> None:
    tools = FakePaperTools(
        {"search_openalex": {REFINED: {"papers": [], "error": "OpenAlex refused"}}}
    )
    llm = script()

    result, _ = await run(llm, tools=tools.tools())

    assert "search_openalex: OpenAlex refused" in result["warnings"]


def test_supervisor_prompt_names_the_tools_it_gets() -> None:
    for tool in (ConductResearch, ResearchComplete):
        assert f"`{tool.__name__}`" in prompts.SUPERVISOR


async def test_doubtful_sentence_is_marked_and_explained_but_kept() -> None:
    def judge(messages: list[Any]) -> dict[str, Any]:
        verdicts = confirm_all(messages)["verdicts"]
        if sent_data(messages, "paper")["number"] == 2:
            verdicts[0] |= {"verdict": "not_found", "reason": "B is not about this."}
        return {"verdicts": verdicts}

    result, _ = await run(script(check=judge))

    report = result["report"]
    assert "A works [1]. B helps in part [2]. \u26a0" in report
    assert "not confirmed by [2] (B is not about this.)" in report
    assert "Claims: 1 of 2 cited sentences are confirmed." in report
    assert any("1 sentence(s)" in warning for warning in result["warnings"])
    assert result["status"] == "complete"


async def test_quote_credited_to_the_wrong_paper_is_marked() -> None:
    tools = FakePaperTools(
        {
            "search_openalex": {
                "q1": [make_paper(A, abstract="Pooling averages the whole series.")],
                "q2": [make_paper(B, abstract="Distillation needs a large teacher.")],
            }
        }
    )
    quote = "Pooling averages the whole series"
    llm = script(write=[f'It says "{quote}" [2]. It says "{quote}" [1].'])

    result, _ = await run(llm, tools=tools.tools())

    assert f'It says "{quote}" [2]. \u26a0 It says "{quote}" [1].\n' in result["report"]
    assert "the quoted words are in [1], not in [2]" in result["report"]
    assert "Quotes: 1 of 2 are word for word" in result["report"]


async def test_failing_judge_keeps_the_report_and_says_so() -> None:
    result, _ = await run(script(check=lambda _: ValueError("judge is down")))

    assert "A works [1]. B helps in part [2]." in result["report"]
    assert "Claims: 0 of 2" in result["report"]
    assert "2 could not be checked completely" in result["report"]


async def test_named_paper_is_in_the_report_and_fame_is_never_sent() -> None:
    tools = FakePaperTools(
        {
            "search_openalex": {
                REFINED: [make_paper(A, citation_count=123_456)],
                "q1": [make_paper(A, citation_count=123_456)],
                "q2": [make_paper(B, citation_count=1)],
            }
        }
    )
    llm = script(
        # A is marked as named with words the user never wrote: code refuses it.
        rank=rank_all(
            named={B: "VLM", A: "Famous Net"}, names=("vlm", "distill", "GPT-9")
        ),
        write=["B works [1]."],
    )

    result, _ = await run(llm, config=settings(report_papers=1), tools=tools.tools())

    assert [paper.arxiv_id for paper in result["approved"]] == [B]
    assert "You named 'distill', but its own paper was not kept" in result["warnings"]
    assert not any("GPT-9" in warning for warning in result["warnings"])
    for prompt in (prompts.BRIEF, prompts.RANK, prompts.WRITE):
        assert "123456" not in "".join(llm.prompts_for(prompt))


async def test_failed_ranking_falls_back_to_the_researchers_labels() -> None:
    llm = script(rank=["not json", "still not json"])

    result, _ = await run(llm)

    assert [paper.arxiv_id for paper in result["approved"]] == [A, B]  # direct, partial
    assert any("labels only" in warning for warning in result["warnings"])
