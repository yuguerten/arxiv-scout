locals {
  name                = "research-agent" # also written in .github/workflows/deploy.yml
  api_port            = 8000
  checkpoint_ttl_days = 30

  # The service stays at zero tasks until deploy.sh has sent a first image.
  no_image_yet = "none"
  image_tag    = aws_ssm_parameter.image_tag.insecure_value
  image        = "${aws_ecr_repository.app.repository_url}:${local.image_tag}"

  # Same names as in app/config.py.
  shared_environment = merge({
    APP_ENV             = "aws"
    AWS_REGION          = var.aws_region
    LIBRARY_BACKEND     = "weaviate"
    PAPER_STORE_BACKEND = "s3"
    PAPERS_BUCKET       = aws_s3_bucket.papers.bucket
    WEAVIATE_URL        = var.weaviate_url
  }, var.extra_environment)

  containers = {
    api = {
      environment = merge(local.shared_environment, {
        CHECKPOINT_BACKEND          = "dynamodb"
        CHECKPOINT_TABLE            = aws_dynamodb_table.checkpoints.name
        CHECKPOINT_TTL_DAYS         = tostring(local.checkpoint_ttl_days)
        INDEXER_BACKEND             = "ecs"
        ECS_CLUSTER                 = aws_ecs_cluster.main.name
        ECS_INDEXER_TASK_DEFINITION = local.indexer_family
        ECS_INDEXER_CONTAINER       = "indexer"
        ECS_SUBNETS                 = join(",", aws_subnet.public[*].id)
        ECS_SECURITY_GROUPS         = aws_security_group.indexer.id
      })
      secrets = setunion(["LLM_API_KEY", "WEAVIATE_API_KEY", "API_AUTH_TOKEN"], var.optional_secrets)
    }
    indexer = {
      environment = local.shared_environment
      secrets     = setunion(["LLM_API_KEY", "WEAVIATE_API_KEY"], setintersection(["EMBEDDING_API_KEY"], var.optional_secrets))
    }
  }

  # The parts of a container definition that both tasks have in common.
  container_definitions = {
    for name, container in local.containers : name => {
      name        = name
      image       = local.image
      essential   = true
      environment = [for key in sort(keys(container.environment)) : { name = key, value = container.environment[key] }]
      # ECS reads one key of the JSON secret: <secret arn>:<json key>::
      secrets = [for key in sort(container.secrets) : { name = key, valueFrom = "${aws_secretsmanager_secret.app.arn}:${key}::" }]
      # Forwards the stop signal and removes finished child processes.
      linuxParameters = { initProcessEnabled = true }
      logConfiguration = {
        logDriver = "awslogs"
        options = {
          awslogs-group         = aws_cloudwatch_log_group.app[name].name
          awslogs-region        = var.aws_region
          awslogs-stream-prefix = "app"
        }
      }
    }
  }

  indexer_family = "${local.name}-indexer"
}

# Which image is live. deploy.sh writes it after a successful release and Terraform
# reads it, so an infrastructure change never puts an old image back.
resource "aws_ssm_parameter" "image_tag" {
  name           = "/${local.name}/image-tag"
  type           = "String"
  insecure_value = local.no_image_yet # a commit hash, not a secret

  lifecycle {
    ignore_changes = [insecure_value]
  }
}

resource "aws_cloudwatch_log_group" "app" {
  for_each          = toset(["api", "indexer"])
  name              = "/ecs/${local.name}/${each.key}"
  retention_in_days = 7
}

resource "aws_ecs_cluster" "main" {
  name = local.name

  setting {
    name  = "containerInsights"
    value = "disabled" # extra paid metrics
  }
}

resource "aws_ecs_task_definition" "api" {
  family                   = "${local.name}-api"
  requires_compatibilities = ["FARGATE"]
  network_mode             = "awsvpc"
  cpu                      = 512
  memory                   = 1024
  execution_role_arn       = aws_iam_role.execution.arn
  task_role_arn            = aws_iam_role.api.arn
  track_latest             = true # follow the versions that deploy.sh registers

  runtime_platform {
    operating_system_family = "LINUX"
    cpu_architecture        = "ARM64" # about 20% cheaper than Intel
  }

  container_definitions = jsonencode([merge(local.container_definitions.api, {
    portMappings = [{ containerPort = local.api_port, hostPort = local.api_port, protocol = "tcp" }]
    stopTimeout  = 30 # Uvicorn uses up to 15 s to close streams
  })])
}

# Started by the API with RunTask, one task per batch of papers. The API supplies the
# paper ids; run without them, the program prints its usage and stops.
resource "aws_ecs_task_definition" "indexer" {
  family                   = local.indexer_family
  requires_compatibilities = ["FARGATE"]
  network_mode             = "awsvpc"
  cpu                      = 512
  memory                   = 1024
  execution_role_arn       = aws_iam_role.execution.arn
  task_role_arn            = aws_iam_role.indexer.arn
  track_latest             = true

  runtime_platform {
    operating_system_family = "LINUX"
    cpu_architecture        = "ARM64"
  }

  container_definitions = jsonencode([merge(local.container_definitions.indexer, {
    command = ["python", "-m", "app.indexing"]
  })])
}

resource "aws_ecs_service" "api" {
  name                              = "api"
  cluster                           = aws_ecs_cluster.main.id
  task_definition                   = aws_ecs_task_definition.api.arn
  desired_count                     = local.image_tag == local.no_image_yet ? 0 : 1 # never more
  launch_type                       = "FARGATE"
  health_check_grace_period_seconds = 60

  # Each API process tracks its own runs in memory, and a second one would show them as
  # failed. So a release stops the old task first, at the price of a short interruption.
  deployment_minimum_healthy_percent = 0
  deployment_maximum_percent         = 100
  availability_zone_rebalancing      = "DISABLED" # it needs two tasks side by side

  # Go back to the previous version if the new one does not become healthy.

  deployment_circuit_breaker {
    enable   = true
    rollback = true
  }

  network_configuration {
    subnets          = aws_subnet.public[*].id
    security_groups  = [aws_security_group.api.id]
    assign_public_ip = true # see network.tf
  }

  load_balancer {
    target_group_arn = aws_lb_target_group.api.arn
    container_name   = "api"
    container_port   = local.api_port
  }

  # Roles and routes must outlive the tasks, or a destroy waits for them in vain.
  depends_on = [
    aws_lb_listener.main,
    aws_route_table_association.public,
    aws_iam_role_policy.execution,
    aws_iam_role_policy.api,
  ]
}
