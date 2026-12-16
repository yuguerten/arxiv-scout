"""Where LangGraph saves the state of a run, so it can pause and resume.

The state stays in memory: everything is lost when the process stops.
"""

from __future__ import annotations

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

from app.graph.state import (
    AnchorPaper,
    Citation,
    Clarification,
    Finding,
    KeptPaper,
    ResearchBrief,
    ResearchTask,
)
from app.models import PaperCandidate, Passage, Period

# The only project classes that may be rebuilt from stored bytes. Anything else comes
# back as plain data, so stored bytes cannot run code here.
# A new Pydantic type in ResearchState must be added to this list.
STATE_TYPES = (
    AnchorPaper,
    Citation,
    Clarification,
    Finding,
    KeptPaper,
    PaperCandidate,
    Passage,
    Period,
    ResearchBrief,
    ResearchTask,
)


def open_checkpointer() -> BaseCheckpointSaver:
    """Return the checkpointer of the app. Nothing to close."""
    return InMemorySaver(serde=JsonPlusSerializer(allowed_msgpack_modules=STATE_TYPES))
