"""Stay under the model API's limits per minute, instead of being refused.

The API counts every call of one key together: tokens per minute (cached tokens too)
and requests per minute. Over either limit it answers 429 and the call fails. Here
every model call of the process first takes its share from two budgets that refill
steadily; when a budget is empty, the call waits the seconds needed instead.

A call's size is only known at the end, so it reserves an estimate (the request's
length, plus a little for the answer) and the real count from the answer corrects it.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Callable

import httpx

logger = logging.getLogger(__name__)

CHARS_PER_TOKEN = 4  # rough, and on the high side for JSON: better wait than be refused
ANSWER_RESERVE = 500  # tokens kept for the answer until the real count is known


class TokenBucket:
    """A budget that refills at `per_minute / 60` a second, up to `per_minute`.

    `take` books the amount at once, so callers are served in order, and waits until
    the budget is no longer below zero. No lock: nothing awaits between reading and
    booking.
    """

    def __init__(
        self, per_minute: float, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self.capacity = float(per_minute)
        self.rate = per_minute / 60.0
        self._clock = clock
        self._level = self.capacity
        self._last = clock()

    @property
    def level(self) -> float:
        self._refill()
        return self._level

    def book(self, amount: float) -> float:
        """Take `amount` and return the seconds to wait before using it."""
        self._refill()
        self._level -= min(amount, self.capacity)
        return max(-self._level / self.rate, 0.0)

    async def take(self, amount: float) -> None:
        wait = self.book(amount)
        if wait > 0:
            await asyncio.sleep(wait)

    def correct(self, extra: float) -> None:
        """The call used `extra` more than booked (or less, when negative)."""
        self._refill()
        self._level = min(self._level - extra, self.capacity)

    def empty(self) -> None:
        """The API refused a call: nothing is left this minute."""
        self._refill()
        self._level = min(self._level, 0.0)

    def _refill(self) -> None:
        now = self._clock()
        self._level = min(self.capacity, self._level + (now - self._last) * self.rate)
        self._last = now


class ModelBudget:
    """Both limits of one API key: tokens and requests per minute."""

    def __init__(self, tokens_per_minute: int, requests_per_minute: int) -> None:
        self.tokens = TokenBucket(tokens_per_minute)
        self.requests = TokenBucket(requests_per_minute)

    async def before(self, request: httpx.Request) -> None:
        if not request.url.path.endswith("/chat/completions"):
            return
        estimate = len(request.content) // CHARS_PER_TOKEN + ANSWER_RESERVE
        request.extensions["booked_tokens"] = estimate
        await self.requests.take(1)
        await self.tokens.take(estimate)

    async def after(self, response: httpx.Response) -> None:
        booked = response.request.extensions.get("booked_tokens")
        if booked is None:
            return
        if response.status_code == 429:
            logger.warning("Model API refused a call (429): waiting for the budget")
            self.tokens.empty()
            return
        if response.status_code != 200 or "json" not in response.headers.get(
            "content-type", ""
        ):
            return
        try:
            await response.aread()
            usage = json.loads(response.content).get("usage") or {}
            used = int(usage["prompt_tokens"]) + int(usage.get("completion_tokens", 0))
        except (ValueError, KeyError, TypeError):
            return
        self.tokens.correct(used - booked)

    def http_client(self) -> httpx.AsyncClient:
        """An HTTP client for the OpenAI SDK whose calls go through this budget."""
        from openai import DefaultAsyncHttpxClient

        return DefaultAsyncHttpxClient(
            event_hooks={"request": [self.before], "response": [self.after]}
        )


_budgets: dict[tuple[str, int, int], ModelBudget] = {}


def shared_budget(
    base_url: str, tokens_per_minute: int, requests_per_minute: int
) -> ModelBudget | None:
    """One budget per API address in this process. None when the limits are off."""

    if tokens_per_minute <= 0 or requests_per_minute <= 0:
        return None
    key = (base_url, tokens_per_minute, requests_per_minute)
    if key not in _budgets:
        _budgets[key] = ModelBudget(tokens_per_minute, requests_per_minute)
    return _budgets[key]
