import json
import logging
import sys
import time

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, StateGraph
from langgraph.types import Command, interrupt
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

import app.observability as observability
from app.config import Settings
from app.graph.state import ResearchState
from app.observability import JsonFormatter, Tracing, configure_logging


@pytest.fixture(autouse=True)
def restore_logging():
    """`configure_logging` replaces the root handlers, pytest's included."""
    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    yield
    root.handlers[:] = handlers
    root.setLevel(level)


def langfuse_settings(public_key: str) -> Settings:
    return Settings(
        _env_file=None,
        langfuse_public_key=public_key,
        langfuse_secret_key="sk-test",
        langfuse_host="http://127.0.0.1:9",  # nothing listens here
    )


def make_graph():
    def clarify(state):
        return {"refined_question": interrupt({"question": "Which?"})}

    builder = StateGraph(ResearchState)
    builder.add_node("clarify", clarify)
    builder.add_edge(START, "clarify")
    return builder.compile(checkpointer=InMemorySaver())


def test_log_line_is_json_with_short_error():
    try:
        raise ValueError("x" * 1000)
    except ValueError:
        record = logging.LogRecord(
            "app", logging.ERROR, "f.py", 1, "Run %s", ("failed",), sys.exc_info()
        )
    record.fields = {"thread_id": "t1"}
    entry = json.loads(JsonFormatter().format(record))
    assert entry["message"] == "Run failed"
    assert entry["thread_id"] == "t1"
    assert entry["error_type"] == "ValueError"
    assert len(entry["error"]) == observability.MAX_ERROR_LENGTH
    assert "x" * 1000 not in entry["trace"]


def test_debug_level_does_not_log_request_bodies(capsys):
    configure_logging("DEBUG")
    logging.getLogger("openai._base_client").debug("full prompt")
    logging.getLogger("httpx").info("full url")
    logging.getLogger("uvicorn.error").info("started")
    lines = capsys.readouterr().out.splitlines()
    assert [json.loads(line)["message"] for line in lines] == ["started"]


@pytest.mark.parametrize(("public", "secret"), [(None, None), ("pk", None), ("pk", "")])
def test_tracing_is_off_without_both_keys(public, secret):
    settings = Settings(
        _env_file=None, langfuse_public_key=public, langfuse_secret_key=secret
    )
    tracing = Tracing(settings)
    config = tracing.run_config("t1")
    assert config["callbacks"] == []
    assert config["configurable"] == {"thread_id": "t1"}
    tracing.close()


def test_setup_failure_disables_tracing(monkeypatch):
    def broken(**_):
        raise RuntimeError

    monkeypatch.setattr(observability, "Langfuse", broken)
    tracing = Tracing(langfuse_settings("pk-broken"))
    assert tracing.run_config("t1")["callbacks"] == []


async def test_pause_and_resume_share_one_session(monkeypatch):
    exporter = InMemorySpanExporter()
    real = observability.Langfuse
    monkeypatch.setattr(
        observability, "Langfuse", lambda **kw: real(**kw, span_exporter=exporter)
    )
    tracing = Tracing(langfuse_settings("pk-session"))
    graph = make_graph()
    await graph.ainvoke({"question": "q"}, tracing.run_config("t1"))
    await graph.ainvoke(Command(resume="this"), tracing.run_config("t1"))
    tracing.close()

    spans = exporter.get_finished_spans()
    assert spans
    assert {span.attributes.get("session.id") for span in spans} == {"t1"}


async def test_langfuse_outage_does_not_break_a_run():
    tracing = Tracing(langfuse_settings("pk-outage"))
    graph = make_graph()
    await graph.ainvoke({"question": "q"}, tracing.run_config("t1"))
    result = await graph.ainvoke(Command(resume="this"), tracing.run_config("t1"))
    assert result["refined_question"] == "this"
    start = time.monotonic()
    tracing.close()
    assert time.monotonic() - start < 10
