import asyncio
import time

import httpx
import pytest

from app.tools.http import RequestPacer, request_with_retries


async def test_pacer_spaces_parallel_requests() -> None:
    pacer = RequestPacer(0.05)
    starts: list[float] = []

    async def request() -> None:
        async with pacer:
            starts.append(time.monotonic())

    await asyncio.gather(*(request() for _ in range(3)))

    assert starts[1] - starts[0] >= 0.049
    assert starts[2] - starts[1] >= 0.049


@pytest.mark.parametrize("retry_after", ["0", "Wed, 21 Oct 2026 07:28:00 GMT"])
async def test_retries_a_temporary_failure(monkeypatch, retry_after: str) -> None:
    async def no_sleep(delay: float) -> None: ...

    monkeypatch.setattr("app.tools.http.asyncio.sleep", no_sleep)
    replies = [httpx.Response(503, headers={"retry-after": retry_after})]
    replies.append(httpx.Response(200))
    transport = httpx.MockTransport(lambda request: replies.pop(0))

    async with httpx.AsyncClient(transport=transport) as client:
        response = await request_with_retries(client, "GET", "https://example.test")

    assert response.status_code == 200
