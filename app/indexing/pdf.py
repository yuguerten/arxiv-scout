"""Download arXiv PDFs politely and extract their text."""

from __future__ import annotations

import asyncio
import io
import logging
import re
import time

import httpx
from pypdf import PdfReader

logger = logging.getLogger(__name__)

_ARXIV_HOSTS = {"arxiv.org", "www.arxiv.org", "export.arxiv.org"}
_TEMPORARY_ERRORS = {429, 500, 502, 503, 504}
_ATTEMPTS = 3


class PdfDownloader:
    """Downloads one file at a time, and only from arXiv."""

    def __init__(
        self,
        *,
        min_interval: float = 3.0,
        retry_delay: float = 10.0,
        max_bytes: int = 50 * 1024 * 1024,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._min_interval = min_interval
        self._retry_delay = retry_delay
        self._max_bytes = max_bytes
        self._transport = transport
        self._lock = asyncio.Lock()
        self._last_request = float("-inf")

    async def download(self, url: str) -> bytes:
        # The arXiv API still returns some http:// links.
        url = re.sub(r"^http://", "https://", url)
        async with (
            self._lock,
            httpx.AsyncClient(
                transport=self._transport,
                timeout=60.0,
                follow_redirects=True,
                headers={"User-Agent": "agentic-literature-researcher/0.1"},
                event_hooks={"request": [self._before_request]},
            ) as client,
        ):
            for attempt in range(1, _ATTEMPTS + 1):
                try:
                    return await self._fetch(client, url)
                except (httpx.TransportError, httpx.HTTPStatusError) as error:
                    if attempt == _ATTEMPTS or not _is_temporary(error):
                        raise
                    logger.warning("Retrying %s after %r", url, error)
                    await asyncio.sleep(self._retry_delay * attempt)
        raise AssertionError("unreachable")

    async def _before_request(self, request: httpx.Request) -> None:
        """Runs before every request, redirects included."""

        if request.url.scheme != "https" or request.url.host not in _ARXIV_HOSTS:
            raise ValueError(f"Refusing to download from {request.url}")
        wait = self._last_request + self._min_interval - time.monotonic()
        if wait > 0:
            await asyncio.sleep(wait)
        self._last_request = time.monotonic()

    async def _fetch(self, client: httpx.AsyncClient, url: str) -> bytes:
        content = bytearray()
        async with client.stream("GET", url) as response:
            response.raise_for_status()
            async for chunk in response.aiter_bytes():
                content += chunk
                if len(content) > self._max_bytes:
                    raise ValueError(f"{url} is larger than {self._max_bytes} bytes")
        if not content.startswith(b"%PDF-"):
            raise ValueError(f"{url} did not return a PDF")
        return bytes(content)


def _is_temporary(error: httpx.TransportError | httpx.HTTPStatusError) -> bool:
    if isinstance(error, httpx.HTTPStatusError):
        return error.response.status_code in _TEMPORARY_ERRORS
    return True


def extract_text(content: bytes) -> str:
    """Return the text of a PDF, or "" when it cannot be read."""

    try:
        reader = PdfReader(io.BytesIO(content))
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
    except Exception:
        # pypdf raises many different errors on damaged files.
        logger.warning("Could not read the PDF", exc_info=True)
        return ""
    # Broken fonts give characters that cannot be sent to an API.
    text = text.replace("\x00", "").encode("utf-8", "ignore").decode("utf-8")
    return re.sub(r"(\w)-\n(\w)", r"\1\2", text).strip()
