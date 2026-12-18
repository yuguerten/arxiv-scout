"""The chat model, and one helper to get validated JSON out of it."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Any, TypeVar, cast

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableLambda
from langchain_openai import ChatOpenAI
from openai import LengthFinishReasonError, RateLimitError
from pydantic import BaseModel, ValidationError

from app.config import Settings
from app.rate_limit import shared_budget

T = TypeVar("T", bound=BaseModel)

MAX_RETRIES = 4  # with backoff: APIs limit requests per minute


class NoAnswerError(Exception):
    """No usable answer: invalid JSON twice, or a rate limit that did not clear.

    The graph can go on without one answer, so it turns this into a warning. Other
    errors, such as a wrong key or an outage, are not converted and stop the run.
    """


class CutOffError(Exception):
    """The model stopped in the middle of its answer."""


def build_chat_model(settings: Settings) -> BaseChatModel:
    """Build the main model, with a second one that answers when the first fails."""

    model, fallback = build_chat_models(settings)
    if fallback is None:
        return model
    # LangChain's wrapper has the same `ainvoke` but is not a BaseChatModel
    # subclass, hence the cast. Structured calls only ever use `ainvoke`.
    return cast(BaseChatModel, model.with_fallbacks([fallback]))


def build_report_model(
    settings: Settings, reasoning_effort: str | None = None
) -> BaseChatModel:
    """The main model gets one try at the report, then the second model writes it.

    A slow report used to take 5 timeouts before the second model was asked. A report
    cut off by the token limit counts as a failed try too. The report has its own
    limits, because it needs more time than the other answers, and its own temperature.

    `reasoning_effort` is for the main model only: the second keeps its default.
    """

    settings = settings.model_copy(
        update={
            "llm_max_tokens": settings.report_max_tokens,
            "llm_timeout_seconds": settings.report_timeout_seconds,
            "llm_temperature": settings.report_temperature,
        }
    )
    model, fallback = build_chat_models(settings, retries=0)
    if reasoning_effort:
        model = model.model_copy(update={"reasoning_effort": reasoning_effort})
    if fallback is None:
        return model
    one_try = model | RunnableLambda(_complete)
    return cast(BaseChatModel, one_try.with_fallbacks([fallback]))


def _complete(reply: AIMessage) -> AIMessage:
    if reply.response_metadata.get("finish_reason") == "length":
        raise CutOffError("the answer reached the token limit")
    return reply


def build_chat_models(
    settings: Settings, retries: int = MAX_RETRIES
) -> tuple[ChatOpenAI, ChatOpenAI | None]:
    """The main model and its fallback, unwrapped: agents bind tools to them.

    `retries` is how often the main model is asked again before the fallback.
    """

    if settings.llm_api_key is None or not settings.llm_base_url:
        # Without this check the OpenAI client would silently use OPENAI_API_KEY or
        # its own address, and send a key to the wrong provider.
        raise ValueError("set LLM_BASE_URL and LLM_API_KEY")

    budget = shared_budget(
        settings.llm_base_url,
        settings.llm_tokens_per_minute,
        settings.llm_requests_per_minute,
    )

    def chat_model(name: str, max_retries: int) -> ChatOpenAI:
        return ChatOpenAI(
            http_async_client=budget.http_client() if budget else None,
            model=name,
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
            timeout=settings.llm_timeout_seconds,
            max_retries=max_retries,
            use_responses_api=False,
        )

    if not settings.llm_fallback_model:
        return chat_model(settings.llm_model, MAX_RETRIES), None
    # The second model is the last chance, so it always gets its retries.
    return (
        chat_model(settings.llm_model, retries),
        chat_model(settings.llm_fallback_model, MAX_RETRIES),
    )


async def ask_text(
    llm: BaseChatModel, messages: Sequence[BaseMessage], **options: Any
) -> str:
    """Return the answer without the reasoning some models put before it."""

    try:
        reply = await llm.ainvoke(list(messages), **options)
    except RateLimitError as error:  # after the client's own retries and fallback
        raise NoAnswerError("LLM rate limit reached") from error
    return without_reasoning(reply.text)


async def ask_structured(
    llm: BaseChatModel, schema: type[T], messages: Sequence[BaseMessage]
) -> T:
    """Ask for JSON matching `schema`, and retry once with the validation error.

    This replaces `with_structured_output`, which can force a function call:
    not every server allows that for every model. Here the schema goes in
    `response_format` and in the prompt, so a server that ignores the first still
    gets the second. Each call goes through the fallback model. Give `schema` at
    least one required field, otherwise any JSON object would be accepted.
    """

    conversation = _with_instructions(messages, schema)
    response_format = {
        "type": "json_schema",
        "json_schema": {"name": schema.__name__, "schema": schema.model_json_schema()},
    }
    problem: Exception | None = None
    for _ in range(2):
        text = ""
        try:
            text = await ask_text(llm, conversation, response_format=response_format)
            return _parse(text, schema)
        except (ValueError, LengthFinishReasonError) as error:
            problem = error
            conversation += [
                AIMessage(text or "(no answer)"),
                HumanMessage(
                    f"That answer is not valid: {error}\n"
                    "Send the corrected JSON object only."
                ),
            ]
    raise NoAnswerError(f"no valid {schema.__name__} after one retry") from problem


def _with_instructions(
    messages: Sequence[BaseMessage], schema: type[BaseModel]
) -> list[BaseMessage]:
    """Add the schema to the system message: some models accept only one."""

    instructions = (
        "Answer with one JSON object and nothing else. It must match this JSON "
        f"schema:\n{json.dumps(schema.model_json_schema())}"
    )
    first, *rest = messages
    if isinstance(first, SystemMessage):
        return [SystemMessage(f"{first.text}\n\n{instructions}"), *rest]
    return [SystemMessage(instructions), first, *rest]


def without_reasoning(text: str) -> str:
    # Some servers drop the opening tag, so cut at the last closing one.
    return re.split(r"</think(?:ing)?>", text)[-1].strip()


def _parse(text: str, schema: type[T]) -> T:
    """Validate the last matching JSON object: drafts come before the answer."""

    error: ValueError = ValueError("no JSON object found")
    for candidate in reversed(_json_objects(text)):
        try:
            return schema.model_validate(candidate)
        except ValidationError as exc:
            error = exc
    raise error


def _json_objects(text: str) -> list[dict]:
    """Find JSON objects anywhere in the text, so code fences do not matter."""

    decoder = json.JSONDecoder(strict=False)  # allow raw line breaks in strings
    found: list[dict] = []
    position = text.find("{")
    while position != -1:
        try:
            value, end = decoder.raw_decode(text, position)
            found.append(value)
        except json.JSONDecodeError:
            end = position + 1
        position = text.find("{", end)
    return found
