#!/usr/bin/env bash
# Put one image into service: ./infra/deploy.sh <image tag>
#
# Used by GitHub Actions and, if you like, from a laptop. The image must already be in
# ECR. It copies the latest task definitions and changes only their image, so Terraform
# stays in charge of every other setting. If the new version does not become healthy,
# the previous one is put back and the script fails.
set -euo pipefail

tag="${1:?Usage: deploy.sh <image tag>}"
project=research-agent
service=(--cluster "$project" --service api)

# Register a copy of the latest task definition with the new image. Prints its ARN.
register() {
  aws ecs describe-task-definition --task-definition "$1" --include TAGS --output json |
    jq --arg tag "$tag" '
      .tags as $tags | .taskDefinition
      | {family, taskRoleArn, executionRoleArn, networkMode, containerDefinitions, volumes,
         placementConstraints, requiresCompatibilities, cpu, memory, runtimePlatform}
      | .containerDefinitions[0].image |= sub(":[^:/]+$"; ":" + $tag)
      | if ($tags | length) > 0 then .tags = $tags else . end
      | with_entries(select(.value != null))' > "$work/$1.json"
  aws ecs register-task-definition --cli-input-json "file://$work/$1.json" \
    --query taskDefinition.taskDefinitionArn --output text
}

describe() {
  aws ecs describe-services --cluster "$project" --services api --query "$1" --output text
}

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

before="$(describe 'services[0].taskDefinition')"
tasks_before="$(describe 'services[0].desiredCount')"

new="$(register "$project-api")"
echo "Starting $new"
aws ecs update-service "${service[@]}" --task-definition "$new" --desired-count 1 > /dev/null

# The wait also succeeds after ECS has gone back to the old version by itself, so check
# which version is running.
aws ecs wait services-stable --cluster "$project" --services api || true
running="$(describe "services[0].deployments[?status=='PRIMARY' && rolloutState=='COMPLETED'].taskDefinition")"

if [[ "$running" != "$new" ]]; then
  echo "The new version did not become healthy. Going back to $before." >&2
  aws ecs describe-services --cluster "$project" --services api \
    --query 'services[0].events[:5].message' --output text >&2
  aws ecs update-service "${service[@]}" --task-definition "$before" \
    --desired-count "$tasks_before" > /dev/null
  # Terraform and the next release start from the latest version: do not leave a bad one.
  aws ecs deregister-task-definition --task-definition "$new" > /dev/null
  exit 1
fi

# The indexer has no service. The API always starts its latest version.
register "$project-indexer" > /dev/null
aws ssm put-parameter --name "/$project/image-tag" --value "$tag" --overwrite > /dev/null
echo "Version $tag is live."
