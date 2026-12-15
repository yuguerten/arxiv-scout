import logging
import os
from datetime import UTC, date, datetime

import boto3
import pytest
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from moto import mock_aws
from pydantic import BaseModel

from app.checkpoints import open_checkpointer
from app.config import Settings
from app.graph.state import (
    AnchorPaper,
    Citation,
    Clarification,
    KeptPaper,
    ResearchBrief,
    ResearchState,
    ResearchTask,
)
from app.models import PaperCandidate, Passage, Period

REGION = "eu-west-3"
TABLE = "checkpoints-test"
BUCKET = "papers-test"
CONFIG = {"configurable": {"thread_id": "thread-1"}}

PAPER = PaperCandidate(
    arxiv_id="2501.00001",
    title="A paper",
    arxiv_url="https://arxiv.org/abs/2501.00001",
    published_at=date(2025, 1, 1),
    citation_retrieved_at=datetime(2025, 2, 1, tzinfo=UTC),
)
PASSAGE = Passage(arxiv_id="2501.00001", title="A paper", text="Some text")
TASK = ResearchTask(
    topic="t",
    instructions="i",
    summary="s",
    kept=[PAPER.arxiv_id],
    tool_calls=3,
    stop_reason="finished",
)
BRIEF = ResearchBrief(
    topic="t",
    setting="s",
    answer_type="evidence",
    key_terms=["k"],
    anchor_papers=[AnchorPaper(arxiv_id=PAPER.arxiv_id, title="A paper", why="w")],
    subtopics=["a"],
    exclusions=["b"],
    period=Period(start=date(2023, 1, 1)),
    prefer_recent=True,
)
FULL_STATE: ResearchState = {
    "question": "q",
    "clarifications": [Clarification(question="Which?", answer="This")],
    "refined_question": "q, this",
    "period": Period(start=date(2023, 1, 1)),
    "prefer_recent": True,
    "scouted": [PAPER],
    "brief": BRIEF,
    "brief_feedback": "",
    "brief_revisions": 1,
    "brief_confirmed": True,
    "round": 1,
    "pending": [TASK],
    "research_log": [TASK],
    "supervisor_done": True,
    "candidates": {PAPER.arxiv_id: PAPER},
    "kept": {
        PAPER.arxiv_id: KeptPaper(
            arxiv_id=PAPER.arxiv_id,
            relevance="direct",
            reason="fits",
            evidence="e",
            topic="t",
        )
    },
    "passages": {PAPER.arxiv_id: [PASSAGE]},
    "new_papers_per_round": [1],
    "approved": [PAPER],
    "report": "Report [1]",
    "citations": [
        Citation(number=1, arxiv_id=PAPER.arxiv_id, title="A", url=PAPER.arxiv_url)
    ],
    "status": "complete",
    "warnings": ["w"],
}


class NotAllowed(BaseModel):
    value: int = 1


@pytest.fixture
def aws(monkeypatch):
    """The table and bucket exactly as the docstring of app.checkpoints asks."""
    for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN"):
        monkeypatch.setenv(name, "testing")
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    monkeypatch.setenv("AWS_CONFIG_FILE", os.devnull)
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", os.devnull)
    with mock_aws():
        dynamodb = boto3.client("dynamodb", region_name=REGION)
        dynamodb.create_table(
            TableName=TABLE,
            KeySchema=[
                {"AttributeName": "PK", "KeyType": "HASH"},
                {"AttributeName": "SK", "KeyType": "RANGE"},
            ],
            AttributeDefinitions=[
                {"AttributeName": "PK", "AttributeType": "S"},
                {"AttributeName": "SK", "AttributeType": "S"},
            ],
            BillingMode="PAY_PER_REQUEST",
        )
        s3 = boto3.client("s3", region_name=REGION)
        s3.create_bucket(
            Bucket=BUCKET, CreateBucketConfiguration={"LocationConstraint": REGION}
        )
        s3.put_bucket_lifecycle_configuration(
            Bucket=BUCKET, LifecycleConfiguration={"Rules": [LIFECYCLE_RULE]}
        )
        yield dynamodb, s3


LIFECYCLE_RULE = {
    "ID": "checkpoints-ttl-expiration-30d",
    "Status": "Enabled",
    "Filter": {
        "And": {
            "Prefix": "checkpoints/",
            "Tags": [{"Key": "ttl-days", "Value": "30"}],
        }
    },
    "Expiration": {"Days": 30},
}


def dynamodb_settings() -> Settings:
    return Settings(
        _env_file=None,
        checkpoint_backend="dynamodb",
        checkpoint_table=TABLE,
        papers_bucket=BUCKET,
        aws_region=REGION,
    )


def make_graph(checkpointer, result):
    def clarify(state):
        interrupt({"type": "clarification", "question": "Which?"})
        return result

    builder = StateGraph(ResearchState)
    builder.add_node("clarify", clarify)
    builder.add_edge(START, "clarify")
    builder.add_edge("clarify", END)
    return builder.compile(checkpointer=checkpointer)


def test_every_state_field_survives_serialization(caplog):
    assert set(FULL_STATE) == set(ResearchState.__annotations__), "update FULL_STATE"
    serde = open_checkpointer(Settings(_env_file=None)).serde
    with caplog.at_level(logging.WARNING):
        assert serde.loads_typed(serde.dumps_typed(FULL_STATE)) == FULL_STATE
    assert not caplog.records


def test_unknown_class_is_not_rebuilt():
    serde = open_checkpointer(Settings(_env_file=None)).serde
    loaded = serde.loads_typed(serde.dumps_typed(NotAllowed()))
    assert not isinstance(loaded, NotAllowed)


async def test_dynamodb_resumes_in_a_new_process(aws, caplog):
    dynamodb, _ = aws
    first = make_graph(open_checkpointer(dynamodb_settings()), FULL_STATE)
    await first.ainvoke({"question": "q"}, CONFIG)

    second = make_graph(open_checkpointer(dynamodb_settings()), FULL_STATE)
    assert (await second.aget_state(CONFIG)).interrupts[0].value["question"] == "Which?"
    with caplog.at_level(logging.WARNING):
        await second.ainvoke(Command(resume="This"), CONFIG)

    third = make_graph(open_checkpointer(dynamodb_settings()), FULL_STATE)
    assert (await third.aget_state(CONFIG)).values == FULL_STATE
    assert not caplog.records

    items = dynamodb.scan(TableName=TABLE)["Items"]
    assert items
    assert all("ttl" in item for item in items)


async def test_large_state_goes_to_s3(aws):
    _, s3 = aws
    # Random text: compression alone must not bring it under 350 KB.
    text = os.urandom(1_000_000).hex()
    large = {
        **FULL_STATE,
        "passages": {"x": [PASSAGE.model_copy(update={"text": text})]},
    }
    graph = make_graph(open_checkpointer(dynamodb_settings()), large)
    await graph.ainvoke({"question": "q"}, CONFIG)
    await graph.ainvoke(Command(resume="This"), CONFIG)

    fresh = make_graph(open_checkpointer(dynamodb_settings()), large)
    assert (await fresh.aget_state(CONFIG)).values == large

    keys = [item["Key"] for item in s3.list_objects_v2(Bucket=BUCKET)["Contents"]]
    assert keys
    assert all(key.startswith("checkpoints/thread-1/") for key in keys)
    tags = s3.get_object_tagging(Bucket=BUCKET, Key=keys[0])["TagSet"]
    assert tags == [{"Key": "ttl-days", "Value": "30"}]


def test_documented_lifecycle_rule_is_left_alone(aws):
    _, s3 = aws
    open_checkpointer(dynamodb_settings())
    rules = s3.get_bucket_lifecycle_configuration(Bucket=BUCKET)["Rules"]
    assert [rule["ID"] for rule in rules] == [LIFECYCLE_RULE["ID"]]
