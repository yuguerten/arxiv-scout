"""Logs for CloudWatch and traces for Langfuse."""

from __future__ import annotations

import json
import logging
import sys
import traceback
from datetime import UTC, datetime

from langchain_core.runnables import RunnableConfig
from langfuse import Langfuse
from langfuse.langchain import CallbackHandler

from app.config import Settings

logger = logging.getLogger(__name__)

# These log full URLs, request bodies or prompts at INFO or DEBUG.
NOISY_LOGGERS = ("httpx", "httpcore", "openai", "boto3", "botocore", "urllib3")
MAX_ERROR_LENGTH = 300


class JsonFormatter(logging.Formatter):
    """One JSON object per line, which CloudWatch Logs Insights can query.

    Extra data goes through `extra={"fields": {...}}`.
    """

    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "time": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            **getattr(record, "fields", {}),
        }
        if record.exc_info and record.exc_info[0]:
            error_type, error, trace = record.exc_info
            entry["error_type"] = error_type.__name__
            # Parsing errors can quote a whole prompt or answer: keep the start only.
            entry["error"] = str(error)[:MAX_ERROR_LENGTH]
            entry["trace"] = "".join(traceback.format_tb(trace))
        return json.dumps(entry, ensure_ascii=False, default=str)


def configure_logging(level: str = "INFO") -> None:
    """Send every log, Uvicorn's included, to stdout as JSON."""
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    logging.basicConfig(level=level.upper(), handlers=[handler], force=True)
    for name in ("uvicorn", "uvicorn.error"):
        logging.getLogger(name).handlers.clear()
        logging.getLogger(name).propagate = True
    for name in NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)


class Tracing:
    """Langfuse traces, or nothing when the keys are missing.

    Tracing is optional: no failure here may reach a run. Langfuse sends in the
    background, and LangChain swallows errors raised by callbacks.
    """

    def __init__(self, settings: Settings) -> None:
        self._client: Langfuse | None = None
        self._callbacks: list[CallbackHandler] = []
        secret = settings.langfuse_secret_key
        if not (settings.langfuse_public_key and secret and secret.get_secret_value()):
            return
        try:
            self._client = Langfuse(
                public_key=settings.langfuse_public_key,
                secret_key=secret.get_secret_value(),
                base_url=settings.langfuse_host,
                environment=settings.app_env,
            )
            self._callbacks = [CallbackHandler(public_key=settings.langfuse_public_key)]
        except Exception:
            logger.warning("Langfuse is disabled: setup failed", exc_info=True)

    def run_config(self, thread_id: str) -> RunnableConfig:
        """Config of one graph run.

        A question and the run after its
        clarification are two Langfuse traces in one session.
        """
        return {
            "configurable": {"thread_id": thread_id},
            "callbacks": list(self._callbacks),
            "metadata": {
                "thread_id": thread_id,
                "langfuse_session_id": thread_id,
                "langfuse_trace_name": "research",
            },
        }

    @property
    def enabled(self) -> bool:
        return self._client is not None

    def last_trace_url(self) -> str | None:
        """Link to the trace of the last graph run, or None when unknown."""
        if self._client is None or not self._callbacks:
            return None
        trace_id = self._callbacks[0].last_trace_id
        if not trace_id:
            return None
        try:
            return self._client.get_trace_url(trace_id=trace_id)
        except Exception:
            logger.warning("Langfuse trace link unavailable", exc_info=True)
            return None

    def close(self) -> None:
        """Send what is still in memory. Blocks: call it once, at shutdown."""
        if self._client is None:
            return
        try:
            self._client.shutdown()
        except Exception:
            logger.warning("Langfuse flush failed", exc_info=True)
