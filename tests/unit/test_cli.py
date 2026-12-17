import json
from datetime import date
from uuid import uuid4

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, LLMResult
from rich.console import Console

from app.cli import Recorder, View, _check_services, _short, question_panel
from app.config import Settings
from app.graph.state import ResearchBrief, ResearchTask
from app.models import PaperCandidate

LABEL = "R1.2 hallucination detection"


class NoTracing:
    enabled = False


def make_view() -> View:
    console = Console(record=True, width=160, color_system=None)
    return View(console, Settings(_env_file=None))


def make_paper(arxiv_id: str, title: str) -> PaperCandidate:
    return PaperCandidate(
        arxiv_id=arxiv_id,
        title=title,
        arxiv_url=f"https://arxiv.org/abs/{arxiv_id}",
        published_at=date(2024, 1, 2),
    )


async def call_tool(
    recorder: Recorder, name: str, args: dict, output, label: str = LABEL
) -> None:
    run_id = uuid4()
    metadata = {"researcher": label} if label else {}
    await recorder.on_tool_start(
        {"name": name}, json.dumps(args), run_id=run_id, metadata=metadata, inputs=args
    )
    await recorder.on_tool_end(output, run_id=run_id)


async def test_tool_lines_show_label_arguments_and_result():
    view = make_view()
    recorder = Recorder(view)
    result = json.dumps({"papers": [{}, {}, {}], "passages": [{}]})
    content = [{"type": "text", "text": result}]  # MCP tools return blocks
    await call_tool(
        recorder,
        "search_openalex",
        {"query": "hallucination detection", "max_results": 10},
        ToolMessage(content=content, tool_call_id="1"),
    )
    await call_tool(
        recorder,
        "read_paper",
        {"arxiv_id": "2401.00001", "question": "ablations"},
        json.dumps({"error": "PDF not found"}),
        label="R1.1 other topic",
    )

    out = view.console.export_text()
    first, second = out.strip().splitlines()
    assert first.startswith("│ [R1.2] ● search_openalex")
    assert '"hallucination detection" → 3 papers, 1 passages' in first
    assert second.startswith("│ [R1.1] ● read_paper")
    assert '2401.00001 "ablations" → error: PDF not found' in second
    assert view.colors["R1.2"] != view.colors["R1.1"]
    assert view.totals.tool_calls == 2


async def test_keep_and_finish_lines():
    view = make_view()
    recorder = Recorder(view)
    keep = {"arxiv_id": "2401.00001", "relevance": "direct", "reason": "r"}
    await call_tool(recorder, "keep_paper", keep, "Kept 2401.00001: T. 1 papers kept.")
    refused = "Not kept: 2401.9 was not returned by any tool in this research."
    await call_tool(recorder, "keep_paper", {"arxiv_id": "2401.9"}, refused)
    await call_tool(recorder, "finish", {"summary": "done"}, "Research finished.")

    out = view.console.export_text()
    assert "[R1.2] ✓ keep 2401.00001 (direct)" in out
    assert "[R1.2] ✗ Not kept: 2401.9 was not returned" in out
    assert "[R1.2] ■ finished" in out


async def test_tool_error_and_scout_call_without_label():
    view = make_view()
    recorder = Recorder(view)
    run_id = uuid4()
    await recorder.on_tool_start(
        {"name": "search_library"}, "", run_id=run_id, inputs={"query": "rag"}
    )
    await recorder.on_tool_error(TimeoutError(), run_id=run_id)

    line = view.console.export_text().strip()
    assert line.startswith("│ ● search_library")
    assert "error: TimeoutError" in line
    assert "[" not in line


async def test_llm_line_carries_the_researcher_label():
    view = make_view()
    recorder = Recorder(view)
    run_id = uuid4()
    metadata = {"researcher": LABEL, "ls_model_name": "deepseek"}
    await recorder.on_chat_model_start({}, [[]], run_id=run_id, metadata=metadata)
    usage = {"input_tokens": 1200, "output_tokens": 30, "total_tokens": 1230}
    message = AIMessage("ok", usage_metadata=usage)
    await recorder.on_llm_end(
        LLMResult(generations=[[ChatGeneration(message=message)]]), run_id=run_id
    )

    out = view.console.export_text()
    assert "[R1.2] ● LLM" in out
    assert "1,200 → 30 tokens" in out
    assert view.totals.llm_calls == 1


async def test_researcher_start_is_shown_but_not_its_inner_steps():
    view = make_view()
    recorder = Recorder(view)
    metadata = {"researcher": LABEL}
    await recorder.on_chain_start({}, {}, run_id=uuid4(), metadata=metadata, name=LABEL)
    tags = ["graph:step:1"]
    await recorder.on_chain_start(
        {}, {}, run_id=uuid4(), tags=tags, metadata=metadata, name="write"
    )

    out = view.console.export_text()
    assert "[R1.2] ▸ researcher on hallucination detection" in out
    assert "WRITE" not in out


def test_brief_and_scout_summaries():
    view = make_view()
    brief = ResearchBrief(
        topic="Detecting hallucinations in RAG",
        setting="LLM systems",
        answer_type="overview",
        subtopics=["metrics", "detectors"],
    )
    view.node_end("scout", {"scouted": [make_paper("2401.00001", "Paper one")]})
    view.node_end("brief", {"brief": brief})

    out = view.console.export_text()
    assert "1 papers found in a first look" in out
    assert "Paper one" in out
    assert "Research brief" in out
    assert "Topic: Detecting hallucinations in RAG" in out
    assert "Subtopics: metrics | detectors" in out


def test_supervise_and_research_summaries():
    view = make_view()
    pending = [ResearchTask(topic="metrics"), ResearchTask(topic="detectors")]
    view.node_end("supervise", {"pending": pending, "supervisor_done": False})
    done = [
        task.model_copy(
            update={"stop_reason": "finished", "tool_calls": 7, "kept": ["2401.1"]}
        )
        for task in pending
    ]
    values = {
        "round": 1,
        "research_log": done,
        "kept": {"2401.1": object()},
        "new_papers_per_round": [12],
        "new_kept_per_round": [1],
        "warnings": ["Researcher on 'x' failed: TimeoutError"],
    }
    view.node_end("research", values)
    view.node_end("research", values)  # nothing new the second time
    view.node_end("supervise", {"pending": [], "supervisor_done": True})

    out = view.console.export_text()
    assert "round 1: 2 topics assigned" in out
    assert "R1.1  metrics" in out and "R1.2  detectors" in out
    assert out.count("[R1.2]") == 1
    assert out.count("finished") == 2
    assert "1 papers kept in total (1 new), 12 new papers seen" in out
    assert out.count("failed: TimeoutError") == 1
    assert "research complete" in out


def test_question_panel_titles():
    console = Console(record=True, width=100, color_system=None)
    console.print(question_panel({"type": "clarification", "question": "Which?"}))
    brief = "Here is what I will research:\n\nTopic: x"
    console.print(question_panel({"type": "brief", "question": brief}))

    out = console.export_text()
    assert "Agent asks" in out and "Which?" in out
    assert "Research brief — reply OK or correct it" in out
    assert "Topic: x" in out


def test_check_services_requires_weaviate_and_langfuse():
    settings = Settings(_env_file=None, library_backend="memory")
    problems = _check_services(settings, NoTracing())
    assert any("LIBRARY_BACKEND" in problem for problem in problems)
    assert any("Langfuse" in problem for problem in problems)


def test_short_cuts_long_text():
    assert _short("a  b", 10) == "a b"
    assert _short("x" * 20, 5) == "xxxx…"
