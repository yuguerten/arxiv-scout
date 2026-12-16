"""Where LangGraph saves the state of a run, so it can pause and resume.

`memory` is for tests and a laptop: everything is lost when the process stops.
`dynamodb` survives restarts. It needs these resources (created by Terraform, the
app never creates them):

DynamoDB table `settings.checkpoint_table`
    - partition key `PK` (S), sort key `SK` (S), no secondary index
    - billing mode: on demand
    - TTL enabled on the attribute `ttl` (N, seconds since 1970)
    One table holds checkpoints, pending writes and their payloads.

S3 bucket `settings.papers_bucket`, only under the prefix `checkpoints/`
    DynamoDB refuses items over 400 KB, so the saver puts any payload over 350 KB in
    S3 and keeps a reference in the table. Without a bucket, such a state fails.
    Objects carry the tag `ttl-days=<checkpoint_ttl_days>`. The bucket needs this
    lifecycle rule (the ID matters: the saver looks for it at startup and, if it
    is missing, tries to add it by rewriting the bucket's whole configuration):
    - ID `checkpoints-ttl-expiration-30d` (30 = checkpoint_ttl_days)
    - filter: prefix `checkpoints/` AND tag `ttl-days` = `30`
    - expiration: 30 days

IAM actions for the API task role
    - on the table: dynamodb:GetItem, dynamodb:PutItem, dynamodb:Query
    - on `<bucket>/checkpoints/*`: s3:GetObject, s3:PutObject, s3:PutObjectTagging
    - on `<bucket>`: s3:GetLifecycleConfiguration, and s3:ListBucket limited to the
      prefix `checkpoints/*`. Without ListBucket, S3 answers 403 instead of 404 for a
      missing object and the saver fails instead of using the previous checkpoint.
    Do not grant s3:PutLifecycleConfiguration: Terraform owns that configuration.
"""

from __future__ import annotations

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph_checkpoint_aws import DynamoDBSaver

from app.config import Settings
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

S3_PREFIX = "checkpoints"
SECONDS_PER_DAY = 86_400

# The only project classes that may be rebuilt from stored bytes. Anything else comes
# back as plain data, so someone who can write to the table cannot run code here.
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


def open_checkpointer(settings: Settings) -> BaseCheckpointSaver:
    """Return the checkpointer chosen in the settings. Nothing to close."""
    serde = JsonPlusSerializer(allowed_msgpack_modules=STATE_TYPES)
    if settings.checkpoint_backend == "memory":
        return InMemorySaver(serde=serde)

    offload = None
    if settings.papers_bucket:
        offload = {"bucket_name": settings.papers_bucket, "key_prefix": S3_PREFIX}
    saver = DynamoDBSaver(
        table_name=settings.checkpoint_table,
        region_name=settings.aws_region,
        ttl_seconds=settings.checkpoint_ttl_days * SECONDS_PER_DAY,
        enable_checkpoint_compression=True,
        s3_offload_config=offload,
        # A resume may reach another task right after the pause was written.
        consistent_read=True,
    )
    # DynamoDBSaver has no `serde` argument and keeps its own reference to the default
    # one, so both places must be replaced.
    saver.serde = serde
    saver.serializer.serde = serde
    return saver
