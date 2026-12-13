# Runs without an AWS account: `terraform test`. The provider is a fake.

mock_provider "aws" {
  mock_data "aws_availability_zones" {
    defaults = { names = ["eu-west-3a", "eu-west-3b", "eu-west-3c"] }
  }
  mock_resource "aws_lb" {
    defaults = { arn = "arn:aws:elasticloadbalancing:eu-west-3:123456789012:loadbalancer/app/x/1" }
  }
  mock_resource "aws_lb_target_group" {
    defaults = { arn = "arn:aws:elasticloadbalancing:eu-west-3:123456789012:targetgroup/x/1" }
  }
  mock_resource "aws_lb_listener" {
    defaults = { arn = "arn:aws:elasticloadbalancing:eu-west-3:123456789012:listener/app/x/1/2" }
  }
  mock_resource "aws_iam_role" {
    defaults = { arn = "arn:aws:iam::123456789012:role/x" }
  }
  mock_resource "aws_iam_openid_connect_provider" {
    defaults = { arn = "arn:aws:iam::123456789012:oidc-provider/token.actions.githubusercontent.com" }
  }
  mock_resource "aws_ecs_task_definition" {
    defaults = { arn = "arn:aws:ecs:eu-west-3:123456789012:task-definition/x:1" }
  }
  mock_resource "aws_secretsmanager_secret" {
    defaults = { arn = "arn:aws:secretsmanager:eu-west-3:123456789012:secret:x" }
  }
}

variables {
  budget_email      = "owner@example.com"
  github_repository = "octo-org/octo-repo"
  weaviate_url      = "https://cluster.example.com"
}

run "without_a_domain" {
  assert {
    condition     = aws_lb.main.internal && length(aws_cloudfront_distribution.main) == 1
    error_message = "The load balancer must be private, behind CloudFront."
  }
  assert {
    condition     = length(aws_vpc_security_group_ingress_rule.alb_from_internet) == 0
    error_message = "The load balancer must not accept traffic from the internet."
  }
  assert {
    condition     = aws_cloudfront_distribution.main[0].default_cache_behavior[0].viewer_protocol_policy == "https-only"
    error_message = "Users must not be able to send their token over HTTP."
  }
  assert {
    condition     = aws_ecs_service.api.desired_count == 0
    error_message = "No task can start before the first image exists."
  }
  assert {
    condition     = aws_ecs_service.api.deployment_maximum_percent == 100
    error_message = "Two API tasks must never run at the same time."
  }
  assert {
    condition     = aws_s3_bucket_lifecycle_configuration.papers.rule[0].id == "checkpoints-ttl-expiration-30d"
    error_message = "DynamoDBSaver looks for exactly this rule."
  }
  assert {
    condition = [for s in jsondecode(aws_ecs_task_definition.api.container_definitions)[0].secrets : s.name] == [
      "API_AUTH_TOKEN", "LLM_API_KEY", "WEAVIATE_API_KEY",
    ]
    error_message = "Only the required secrets are referenced by default."
  }
  assert {
    condition     = jsondecode(aws_ecs_task_definition.indexer.container_definitions)[0].name == "indexer"
    error_message = "The app starts the container named indexer."
  }
}

run "with_a_domain" {
  variables {
    domain_name     = "research.example.com"
    certificate_arn = "arn:aws:acm:eu-west-3:123456789012:certificate/x"
  }
  assert {
    condition     = !aws_lb.main.internal && aws_lb_listener.main.protocol == "HTTPS" && aws_lb_listener.main.port == 443
    error_message = "The public load balancer must use HTTPS."
  }
  assert {
    condition     = length(aws_cloudfront_distribution.main) == 0 && length(aws_vpc_security_group_ingress_rule.alb_from_cloudfront) == 0
    error_message = "CloudFront is not needed with a domain."
  }
}

run "optional_secrets" {
  command = plan
  variables {
    optional_secrets = ["EMBEDDING_API_KEY", "LANGFUSE_SECRET_KEY"]
  }
  override_resource {
    target          = aws_secretsmanager_secret.app
    override_during = plan
    values          = { arn = "arn:aws:secretsmanager:eu-west-3:123456789012:secret:x" }
  }
  assert {
    condition     = local.containers.indexer.secrets == toset(["EMBEDDING_API_KEY", "LLM_API_KEY", "WEAVIATE_API_KEY"])
    error_message = "The indexer gets only the keys that it uses."
  }
  assert {
    condition     = contains(local.containers.api.secrets, "LANGFUSE_SECRET_KEY")
    error_message = "The API gets every optional key."
  }
}

run "refuses_a_domain_without_certificate" {
  command = plan
  variables { domain_name = "research.example.com" }
  expect_failures = [var.certificate_arn]
}

run "refuses_secrets_in_plain_settings" {
  command = plan
  variables { extra_environment = { LLM_API_KEY = "x" } }
  expect_failures = [var.extra_environment]
}
