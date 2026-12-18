import httpx
import pytest

from app.config import Settings
from app.llm import build_chat_model
from app.rate_limit import ANSWER_RESERVE, ModelBudget, TokenBucket, shared_budget
from tests.unit.test_llm import MESSAGES, chat_server


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def test_calls_wait_only_when_the_budget_is_used_up() -> None:
    clock = Clock()
    bucket = TokenBucket(600, clock)  # 10 a second

    assert bucket.book(400) == 0  # 200 left
    assert bucket.book(200) == 0  # 0 left
    assert bucket.book(50) == pytest.approx(5.0)  # 5 s to earn 50
    assert bucket.book(50) == pytest.approx(10.0)  # served after the one before

    clock.now = 100.0  # the budget refills, never above its size
    assert bucket.level == 600


def test_the_real_size_corrects_the_estimate() -> None:
    bucket = TokenBucket(600, Clock())
    bucket.book(100)

    bucket.correct(300)  # the call used 400, not 100
    assert bucket.level == 200
    bucket.correct(-1000)  # never above its size
    assert bucket.level == 600


def test_a_refusal_empties_the_budget() -> None:
    bucket = TokenBucket(600, Clock())
    bucket.empty()

    assert bucket.book(60) == pytest.approx(6.0)


def answer(status: int, usage: dict | None = None) -> httpx.Response:
    body = {"choices": [], "usage": usage} if usage else {"error": "slow down"}
    return httpx.Response(status, json=body)


async def send(budget: ModelBudget, reply: httpx.Response, path: str) -> None:
    hooks = {"request": [budget.before], "response": [budget.after]}
    transport = httpx.MockTransport(lambda _: reply)
    async with httpx.AsyncClient(transport=transport, event_hooks=hooks) as client:
        await client.post("https://api.test/v1" + path, content=b"x" * 400)


async def test_model_calls_book_their_size_and_pay_what_they_used() -> None:
    budget = ModelBudget(tokens_per_minute=60_000, requests_per_minute=60)
    used = {"prompt_tokens": 900, "completion_tokens": 100}

    await send(budget, answer(200, used), "/chat/completions")

    assert budget.tokens.level == pytest.approx(59_000, abs=50)
    assert budget.requests.level == pytest.approx(59, abs=0.1)


async def test_a_429_stops_the_next_calls_until_the_budget_refills() -> None:
    budget = ModelBudget(tokens_per_minute=60_000, requests_per_minute=60)

    await send(budget, answer(429), "/chat/completions")

    assert budget.tokens.level < 1


async def test_other_calls_are_not_counted() -> None:
    budget = ModelBudget(tokens_per_minute=60_000, requests_per_minute=60)

    await send(budget, answer(200, {"prompt_tokens": 5000}), "/embeddings")

    assert budget.tokens.level == pytest.approx(60_000, abs=50)


async def test_every_chat_model_shares_one_budget() -> None:
    async with chat_server([]) as url:
        settings = Settings(
            _env_file=None,
            llm_base_url=url,
            llm_api_key="test",
            llm_model="backup",
            llm_fallback_model=None,
            llm_tokens_per_minute=123_000,
            llm_requests_per_minute=7,
        )
        for _ in range(2):
            await build_chat_model(settings).ainvoke(MESSAGES)

    budget = shared_budget(url, 123_000, 7)
    assert budget is not None
    assert budget.requests.level == pytest.approx(5, abs=0.1)
    # The test server sends no token count: the estimate stays booked.
    assert budget.tokens.level < 123_000 - 2 * ANSWER_RESERVE


def test_limits_can_be_turned_off() -> None:
    assert shared_budget("http://x", 0, 40) is None
