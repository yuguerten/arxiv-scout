import asyncio
import json
from contextlib import asynccontextmanager

import pytest
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel

from app.config import Settings
from app.llm import (
    NoAnswerError,
    ask_structured,
    ask_text,
    build_chat_model,
    build_report_model,
)
from tests.fakes import FakeChatModel


class Answer(BaseModel):
    value: int


MESSAGES = [SystemMessage("SYSTEM"), HumanMessage("question")]


def fake(*replies) -> FakeChatModel:
    return FakeChatModel(script={"SYSTEM": list(replies)})


@pytest.mark.parametrize(
    "reply",
    [
        '{"value": 3}',
        '```json\n{"value": 3}\n```',
        '<think>maybe {"value": 1}?</think>{"value": 3}',
        'reasoning {"value": 1}</think>\n{"value": 3}',
        'I first thought {"value": 1} with {x}, but: {"value": 3} Done.',
    ],
)
async def test_finds_the_answer_around_fences_and_reasoning(reply: str) -> None:
    assert await ask_structured(fake(reply), Answer, MESSAGES) == Answer(value=3)


async def test_retry_shows_the_validation_error_to_the_model() -> None:
    llm = fake('{"value": "many"}', '{"value": 3}')

    assert (await ask_structured(llm, Answer, MESSAGES)).value == 3

    _, retry = llm.calls[1]
    assert retry[-2].text == '{"value": "many"}'
    assert "valid integer" in retry[-1].text


async def test_gives_up_after_one_retry() -> None:
    llm = fake("no", "still no", '{"value": 3}')

    with pytest.raises(NoAnswerError):
        await ask_structured(llm, Answer, MESSAGES)

    assert len(llm.calls) == 2


async def test_fallback_answers_when_the_main_model_fails() -> None:
    main = fake(ConnectionError("down"), ConnectionError("down"))
    backup = fake("not json", '{"value": 3}')

    result = await ask_structured(main.with_fallbacks([backup]), Answer, MESSAGES)

    assert result.value == 3
    assert len(main.calls) == len(backup.calls) == 2


@pytest.mark.parametrize("missing", ["llm_api_key", "llm_base_url"])
def test_missing_key_or_address_is_a_clear_error(missing) -> None:
    values = {"llm_api_key": "test", "llm_base_url": "http://localhost/v1"}
    settings = Settings(_env_file=None, **{**values, missing: None})

    with pytest.raises(ValueError, match=missing.upper()):
        build_chat_model(settings)


@asynccontextmanager
async def chat_server(requests: list[dict]):
    """A local endpoint where `main` is always down and `backup` answers."""

    async def handle(reader, writer) -> None:
        head = (await reader.readuntil(b"\r\n\r\n")).decode().lower()
        length = int(head.split("content-length:")[1].split("\r\n")[0])
        body = json.loads(await reader.readexactly(length))
        requests.append(body)
        if body["model"] == "main":
            status, answer = "400 Bad Request", {"error": {"message": "down"}}
        else:
            message = {"role": "assistant", "content": '{"value": 3}'}
            choice = {"index": 0, "finish_reason": "stop", "message": message}
            status = "200 OK"
            answer = {
                "id": "1",
                "object": "chat.completion",
                "created": 0,
                "model": body["model"],
                "choices": [choice],
            }
        data = json.dumps(answer).encode()
        writer.write(
            f"HTTP/1.1 {status}\r\nContent-Type: application/json\r\n"
            f"Content-Length: {len(data)}\r\nConnection: close\r\n\r\n".encode()
            + data
        )
        await writer.drain()
        writer.close()

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    async with server:
        yield f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}/v1"


async def test_real_client_asks_for_json_without_tools_and_falls_back() -> None:
    requests: list[dict] = []
    async with chat_server(requests) as url:
        llm = build_chat_model(
            Settings(
                _env_file=None,
                llm_base_url=url,
                llm_api_key="test",
                llm_model="main",
                llm_fallback_model="backup",
            )
        )
        result = await ask_structured(llm, Answer, MESSAGES)

    assert result.value == 3
    assert [request["model"] for request in requests] == ["main", "backup"]
    for request in requests:
        assert request["response_format"]["type"] == "json_schema"
        assert "tools" not in request and "tool_choice" not in request


async def test_report_has_its_own_token_limit_and_temperature() -> None:
    requests: list[dict] = []
    async with chat_server(requests) as url:
        settings = Settings(
            _env_file=None,
            llm_base_url=url,
            llm_api_key="test",
            llm_model="backup",
            llm_max_tokens=100,
            report_max_tokens=200,
            report_temperature=0.7,
        )
        settings = settings.model_copy(update={"llm_fallback_model": None})
        for model in (build_chat_model(settings), build_report_model(settings)):
            await model.ainvoke(MESSAGES)

    sent = [r.get("max_tokens") or r.get("max_completion_tokens") for r in requests]
    assert sent == [100, 200]
    assert [r.get("temperature") for r in requests] == [0.0, 0.7]


async def test_only_the_main_model_gets_the_report_effort() -> None:
    requests: list[dict] = []
    async with chat_server(requests) as url:
        settings = Settings(
            _env_file=None,
            llm_base_url=url,
            llm_api_key="test",
            llm_model="main",  # this server refuses it: the second model answers
            llm_fallback_model="backup",
        )
        await build_report_model(settings, "low").ainvoke(MESSAGES)

    efforts = {r["model"]: r.get("reasoning_effort") for r in requests}
    assert efforts == {"main": "low", "backup": None}


@pytest.mark.parametrize("failure", ["timeout", "cut off"])
async def test_report_switches_model_after_one_failed_try(failure: str) -> None:
    models: list[str] = []

    async def handle(reader, writer) -> None:
        head = (await reader.readuntil(b"\r\n\r\n")).decode().lower()
        size = int(head.split("content-length: ")[1].split("\r\n")[0])
        models.append(json.loads(await reader.readexactly(size))["model"])
        if models[-1] == "main" and failure == "timeout":
            await asyncio.sleep(1)  # longer than the client waits
        else:
            cut = models[-1] == "main"
            message = {"role": "assistant", "content": "The" if cut else "The report."}
            reason = "length" if cut else "stop"
            choice = {"index": 0, "finish_reason": reason, "message": message}
            data = json.dumps(
                {"id": "1", "object": "chat.completion", "choices": [choice]}
            ).encode()
            writer.write(
                b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                + f"Content-Length: {len(data)}\r\nConnection: close\r\n\r\n".encode()
                + data
            )
        writer.close()

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    async with server:
        settings = Settings(
            _env_file=None,
            llm_base_url=f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}/v1",
            llm_api_key="test",
            llm_model="main",
            llm_fallback_model="backup",
            report_timeout_seconds=0.2,
        )
        text = await ask_text(build_report_model(settings), MESSAGES)

    assert text == "The report."
    assert models == ["main", "backup"]
