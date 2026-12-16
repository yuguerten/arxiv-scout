"""The API with a small fake graph: same nodes and a real interrupt, no network."""

import asyncio
import json
import logging
from contextlib import asynccontextmanager
from itertools import pairwise
from uuid import uuid4

import httpx
import pytest
import uvicorn
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

import app.api.main as api
import app.api.runs as runs_module
from app.api.main import create_app
from app.checkpoints import open_checkpointer
from app.config import Settings
from app.graph.state import (
    Citation,
    KeptPaper,
    ResearchBrief,
    ResearchState,
    ResearchTask,
)

ASK_FIRST = "vague question"
CONFIRM_BRIEF = "question with a brief to confirm"
BRIEF_TEXT = (
    "Here is what I will research:\n\nTopic: x\n\n"
    "Reply OK to start, or say what to change."
)


@pytest.fixture(autouse=True)
def restore_logging():
    """`configure_logging` replaces the root handlers, pytest's included."""
    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    yield
    root.handlers[:] = handlers
    root.setLevel(level)


def make_settings(**values) -> Settings:
    defaults = {"langfuse_public_key": None, "api_auth_token": None}
    return Settings(_env_file=None, **{**defaults, **values})


def make_graph(research_gate: asyncio.Event | None = None, fail_in: str | None = None):
    """The real node names in a line, with both kinds of pause.

    `research_gate` holds the research node; `fail_in` names a node that raises.
    """
    failing = {fail_in}

    def maybe_fail(node: str) -> None:
        if node in failing:
            failing.clear()  # only the first call fails
            raise RuntimeError("secret internal detail")

    def clarify(state):
        answer = ""
        if state["question"] == ASK_FIRST:
            answer = interrupt({"type": "clarification", "question": "Which field?"})
            maybe_fail("clarify")
        return {"refined_question": f"{state['question']} {answer}"}

    def scout(state):
        return {"scouted": [], "candidates": {}}

    def brief(state):
        return {"brief": ResearchBrief(topic="x", setting="y", answer_type="z")}

    def confirm(state):
        if state["question"] == CONFIRM_BRIEF:
            answer = interrupt({"type": "brief", "question": BRIEF_TEXT})
            return {"refined_question": f"{state['question']} {answer}"}
        return {}

    def supervise(state):
        maybe_fail("supervise")
        return {"pending": [ResearchTask(topic="a"), ResearchTask(topic="b")]}

    async def research(state):
        if research_gate:
            await research_gate.wait()
        kept = KeptPaper(arxiv_id="2501.1", relevance="direct", reason="fits")
        return {"round": 1, "pending": [], "kept": {"2501.1": kept}}

    def write(state):
        source = Citation(
            number=1, arxiv_id="2501.1", title="T", url="https://arxiv.org/abs/2501.1"
        )
        return {
            "report": f"About {state['refined_question']} [1]",
            "citations": [source],
            "status": "complete",
            "warnings": ["No citation counts"],
        }

    builder = StateGraph(ResearchState)
    nodes = [clarify, scout, brief, confirm, supervise, research, write]
    for node in nodes:
        builder.add_node(node.__name__, node)
    names = [START, *(node.__name__ for node in nodes), END]
    for left, right in pairwise(names):
        builder.add_edge(left, right)
    return builder.compile(checkpointer=open_checkpointer())


@asynccontextmanager
async def open_client(graph=None, **settings):
    app = create_app(make_settings(**settings), graph or make_graph())
    transport = httpx.ASGITransport(app=app)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=transport, base_url="http://test") as client,
    ):
        yield client


def read_events(text: str) -> list[tuple[str, dict]]:
    events = []
    for block in text.strip().split("\n\n"):
        if block.startswith("event: "):
            name, data = block.split("\n")
            events.append((name[7:], json.loads(data[6:])))
    return events


async def ask(client, question="transformers") -> list[tuple[str, dict]]:
    response = await client.post("/research", json={"question": question})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    return read_events(response.text)


async def wait_for_status(client, thread_id: str, status: str) -> dict:
    async with asyncio.timeout(5):
        while True:
            view = (await client.get(f"/research/{thread_id}")).json()
            if view.get("status") == status:
                return view
            await asyncio.sleep(0.01)


async def test_run_streams_progress_then_report():
    async with open_client() as client:
        events = await ask(client)
        names = [name for name, _ in events]
        assert names == ["started", *["progress"] * 6, "report"]
        nodes = [data["node"] for name, data in events if name == "progress"]
        assert nodes == ["clarify", "scout", "brief", "supervise", "research", "write"]
        assert events[4][1] == {
            "node": "supervise",
            "message": "Chose what to research next",
            "counts": {"pending": 2},
        }
        assert events[5][1]["counts"] == {"kept": 1, "round": 1}
        report = events[-1][1]
        assert report["status"] == "complete"
        assert report["citations"][0]["arxiv_id"] == "2501.1"
        assert report["warnings"] == ["No citation counts"]

        view = (await client.get(f"/research/{events[0][1]['thread_id']}")).json()
        assert {key: view[key] for key in report} == report


async def test_clarification_pauses_then_answer_resumes():
    async with open_client() as client:
        events = await ask(client, ASK_FIRST)
        assert events[-1] == (
            "clarification",
            {"question": "Which field?", "type": "clarification"},
        )
        thread_id = events[0][1]["thread_id"]

        view = (await client.get(f"/research/{thread_id}")).json()
        assert (view["status"], view["question"]) == ("waiting", "Which field?")
        assert view["question_type"] == "clarification"

        url = f"/research/{thread_id}/answer"
        response = await client.post(url, json={"answer": "biology"})
        name, report = read_events(response.text)[-1]
        assert name == "report"
        assert "biology" in report["report"]

        again = await client.post(url, json={"answer": "biology"})
        assert again.status_code == 409


async def test_brief_is_sent_as_a_clarification_with_its_type():
    async with open_client() as client:
        events = await ask(client, CONFIRM_BRIEF)
        assert events[-1] == (
            "clarification",
            {"question": BRIEF_TEXT, "type": "brief"},
        )
        progress = [data["node"] for name, data in events if name == "progress"]
        assert progress == ["clarify", "scout", "brief"]
        thread_id = events[0][1]["thread_id"]

        view = (await client.get(f"/research/{thread_id}")).json()
        assert (view["status"], view["question_type"]) == ("waiting", "brief")

        url = f"/research/{thread_id}/answer"
        response = await client.post(url, json={"answer": "OK"})
        resumed = read_events(response.text)
        progress = [data["node"] for name, data in resumed if name == "progress"]
        assert progress == ["supervise", "research", "write"]
        assert resumed[-1][0] == "report"
        assert "OK" in resumed[-1][1]["report"]


def test_run_timeout_leaves_time_for_the_agents():
    assert runs_module.RUN_TIMEOUT_SECONDS == 40 * 60


async def test_two_answers_at_once_run_only_once():
    async with open_client() as client:
        thread_id = (await ask(client, ASK_FIRST))[0][1]["thread_id"]
        url = f"/research/{thread_id}/answer"
        responses = await asyncio.gather(
            *(client.post(url, json={"answer": "x"}) for _ in range(2))
        )
        assert sorted(r.status_code for r in responses) == [200, 409]


async def test_unknown_thread_is_404():
    async with open_client() as client:
        url = f"/research/{uuid4()}"
        assert (await client.get(url)).status_code == 404
        response = await client.post(f"{url}/answer", json={"answer": "x"})
        assert response.status_code == 404


@pytest.mark.parametrize("question", ["", "   ", "x" * 2001])
async def test_bad_question_is_refused(question):
    async with open_client() as client:
        response = await client.post("/research", json={"question": question})
        assert response.status_code == 422


async def test_huge_body_is_refused():
    async with open_client() as client:
        body = {"question": "x" * api.MAX_BODY_BYTES}
        response = await client.post("/research", json=body)
        assert response.status_code == 413


async def test_failure_is_reported_without_internals(capsys):
    async with open_client(make_graph(fail_in="supervise")) as client:
        events = await ask(client)
        assert events[-1][0] == "error"
        assert "secret" not in json.dumps(events)
        thread_id = events[0][1]["thread_id"]
        view = (await client.get(f"/research/{thread_id}")).json()
        assert view["status"] == "failed"
    logs = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    failure = next(log for log in logs if log["message"] == "Run failed")
    assert failure["thread_id"] == thread_id
    assert failure["error_type"] == "RuntimeError"


async def test_token_is_required_when_set():
    async with open_client(app_env="production", api_auth_token="right") as client:
        url = f"/research/{uuid4()}"
        assert (await client.get(url)).status_code == 401
        wrong = {"Authorization": "Bearer wröng".encode()}
        assert (await client.get(url, headers=wrong)).status_code == 401
        body = {"question": "x"}
        assert (await client.post("/research", json=body)).status_code == 401
        response = await client.post(f"{url}/answer", json={"answer": "x"})
        assert response.status_code == 401
        right = {"Authorization": "Bearer right"}
        assert (await client.get(url, headers=right)).status_code == 404
        assert (await client.get("/health")).json() == {"status": "ok"}
        assert (await client.get("/openapi.json")).status_code == 404


@pytest.mark.parametrize("token", [None, "", "  "])
def test_production_refuses_to_start_without_token(token):
    with pytest.raises(RuntimeError, match="API_AUTH_TOKEN"):
        create_app(
            make_settings(app_env="production", api_auth_token=token), make_graph()
        )


async def test_run_cap_heartbeat_and_running_thread(monkeypatch):
    monkeypatch.setattr(runs_module, "MAX_CONCURRENT_RUNS", 1)
    monkeypatch.setattr(api, "HEARTBEAT_SECONDS", 0.01)
    gate = asyncio.Event()
    async with open_client(make_graph(gate)) as client:
        body = {"question": "x"}
        first = asyncio.create_task(client.post("/research", json=body))
        await asyncio.sleep(0.1)
        second = await client.post("/research", json=body)
        assert second.status_code == 429
        gate.set()
        response = await first
        assert ": ping" in response.text
        assert read_events(response.text)[-1][0] == "report"
        assert (await ask(client))[-1][0] == "report"  # the slot is free again


async def test_stuck_run_times_out(monkeypatch):
    monkeypatch.setattr(runs_module, "RUN_TIMEOUT_SECONDS", 0.05)
    async with open_client(make_graph(asyncio.Event())) as client:
        assert (await ask(client))[-1][0] == "error"


async def test_run_continues_after_client_disconnects():
    """Uses a real server: the in-memory transport cannot disconnect."""
    gate = asyncio.Event()
    app = create_app(make_settings(), make_graph(gate))
    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=0, log_config=None)
    )
    task = asyncio.create_task(server.serve())
    while not server.started:
        await asyncio.sleep(0.01)
    port = server.servers[0].sockets[0].getsockname()[1]
    async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}") as client:
        body = {"question": "x"}
        async with client.stream("POST", "/research", json=body) as response:
            lines = response.aiter_lines()
            assert await anext(lines) == "event: started"
            thread_id = json.loads((await anext(lines))[6:])["thread_id"]

        await wait_for_status(client, thread_id, "running")
        answer = await client.post(
            f"/research/{thread_id}/answer", json={"answer": "x"}
        )
        assert answer.status_code == 409
        gate.set()
        view = await wait_for_status(client, thread_id, "complete")
        assert view["report"]
    server.should_exit = True
    await task


async def test_page_has_strict_policy_and_no_unsafe_html():
    async with open_client() as client:
        response = await client.get("/")
        policy = response.headers["content-security-policy"]
        nonce = policy.split("'nonce-")[1].split("'")[0]
        assert f'<script nonce="{nonce}">' in response.text
        assert "innerHTML" not in response.text
        assert "{{nonce}}" not in response.text


async def test_failed_resume_can_be_answered_again():
    async with open_client(make_graph(fail_in="clarify")) as client:
        thread_id = (await ask(client, ASK_FIRST))[0][1]["thread_id"]
        url = f"/research/{thread_id}/answer"
        failed = await client.post(url, json={"answer": "biology"})
        assert read_events(failed.text)[-1][0] == "error"
        view = (await client.get(f"/research/{thread_id}")).json()
        assert view["status"] == "waiting"
        retried = await client.post(url, json={"answer": "biology"})
        report = read_events(retried.text)[-1][1]
        assert "biology" in report["report"]
