"""Run infra/deploy.sh against a fake `aws` command. Nothing reaches AWS."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[2] / "infra" / "deploy.sh"

# Logs every call and answers just enough for the script. FAKE_HEALTHY=no acts like
# ECS when its circuit breaker has gone back to the old version.
FAKE_AWS = """#!/usr/bin/env bash
args="$*"
echo "$args" >> "$FAKE_LOG"
case "$args" in
  *describe-task-definition*)
    echo '{"tags": [{"key": "Project", "value": "p"}], "taskDefinition": {
      "family": "f", "revision": 1, "status": "ACTIVE", "cpu": "512",
      "containerDefinitions": [{"name": "c", "image": "host:5000/repo:old",
        "environment": [{"name": "A", "value": "1"}]}]}}' ;;
  *register-task-definition*--cli-input-json*)
    file="${args#*file://}"; file="${file%% *}"
    cp "$file" "$FAKE_LOG.$(basename "$file")"
    echo "new:$(basename "$file" .json)" ;;
  *deployments*)
    if [[ "$FAKE_HEALTHY" == yes ]]; then echo new:research-agent-api; else echo old:1; fi ;;
  *desiredCount*) echo "$FAKE_COUNT" ;;
  *services[[]0].taskDefinition*) echo old:1 ;;
esac
"""


def deploy(tmp_path: Path, *, healthy: bool, count: int = 1) -> tuple[int, list[str]]:
    if shutil.which("jq") is None:
        pytest.skip("jq is not installed")
    fake = tmp_path / "aws"
    fake.write_text(FAKE_AWS)
    fake.chmod(0o755)
    log = tmp_path / "calls"
    env = {
        "PATH": f"{tmp_path}:{os.environ['PATH']}",
        "FAKE_LOG": str(log),
        "FAKE_HEALTHY": "yes" if healthy else "no",
        "FAKE_COUNT": str(count),
    }
    result = subprocess.run([SCRIPT, "abc123"], env=env, capture_output=True, text=True)
    return result.returncode, log.read_text().splitlines()


def test_healthy_release_changes_only_the_image(tmp_path: Path) -> None:
    code, calls = deploy(tmp_path, healthy=True)

    assert code == 0
    for family in ("api", "indexer"):
        sent = json.loads(
            (tmp_path / f"calls.research-agent-{family}.json").read_text()
        )
        assert sent == {
            "family": "f",
            "cpu": "512",
            "containerDefinitions": [
                {
                    "name": "c",
                    "image": "host:5000/repo:abc123",
                    "environment": [{"name": "A", "value": "1"}],
                }
            ],
            "tags": [{"key": "Project", "value": "p"}],
        }
    assert "ssm put-parameter" in calls[-1]
    assert "--value abc123" in calls[-1]


def test_unhealthy_release_restores_the_previous_version(tmp_path: Path) -> None:
    code, calls = deploy(tmp_path, healthy=False, count=0)

    assert code == 1
    updates = [call for call in calls if "update-service" in call]
    assert "--task-definition old:1 --desired-count 0" in updates[-1]
    assert "deregister-task-definition --task-definition new:" in calls[-1]
    assert not any("put-parameter" in call for call in calls)
    assert not (tmp_path / "calls.research-agent-indexer.json").exists()
