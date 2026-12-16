from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from typing import Any

import httpx


class RequestPacer:
    """Let one request through at a time, with a minimum delay between starts.

    Usage: `async with pacer: ...`. Create one per API and per process.
    """

    def __init__(self, min_interval: float) -> None:
        self._min_interval = min_interval
        self._lock = asyncio.Lock()
        self._last_start: float | None = None

    async def __aenter__(self) -> None:
        await self._lock.acquire()
        try:
            if self._last_start is not None:
                elapsed = time.monotonic() - self._last_start
                await asyncio.sleep(max(self._min_interval - elapsed, 0.0))
        except BaseException:  # cancelled while waiting: let the next one in
            self._lock.release()
            raise
        self._last_start = time.monotonic()

    async def __aexit__(self, *exc_info: object) -> None:
        self._lock.release()


def retry_after_seconds(response: httpx.Response) -> float | None:
    """Read the delay asked by the server; the header can also be a date."""

    try:
        return max(float(response.headers["retry-after"]), 0.0)
    except (KeyError, ValueError):
        return None


async def request_with_retries(
    client: httpx.AsyncClient,
    method: str,
    url: str,
    *,
    retries: int = 3,
    rate_limit_delay: float = 10.0,
    retry_statuses: set[int] | None = None,
    give_up: Callable[[httpx.Response], bool] = lambda _: False,
    **kwargs: Any,
) -> httpx.Response:
    """Run a bounded retry loop for transient scholarly API failures.

    `give_up` returns a reply at once when waiting a little cannot help.
    """

    retry_statuses = retry_statuses or {408, 429, 500, 502, 503, 504}
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            response = await client.request(method, url, **kwargs)
            if response.status_code not in retry_statuses or give_up(response):
                return response
            last_error = httpx.HTTPStatusError(
                f"Transient HTTP status {response.status_code}",
                request=response.request,
                response=response,
            )
            if attempt == retries - 1:
                return response
            retry_after = retry_after_seconds(response)
            if retry_after is not None:
                delay = retry_after
            elif response.status_code == 429:
                delay = rate_limit_delay * (attempt + 1)
            else:
                delay = 2**attempt
        except (httpx.TimeoutException, httpx.NetworkError) as exc:
            last_error = exc
            if attempt == retries - 1:
                raise
            delay = 2**attempt
        await asyncio.sleep(min(delay, 60.0))

    if last_error:
        raise last_error
    raise RuntimeError("request retry loop ended unexpectedly")
