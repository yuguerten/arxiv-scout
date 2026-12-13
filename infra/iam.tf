# Four roles:
# - execution: used by ECS itself to pull the image, read the secret and write logs
# - api, indexer: used by our code, with only what each one needs
# - deploy: used by GitHub Actions

locals {
  ecs_trust = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { Service = "ecs-tasks.amazonaws.com" }
      Action    = "sts:AssumeRole"
    }]
  })

  papers_statements = [
    {
      Sid      = "ReadAndWritePapers"
      Effect   = "Allow"
      Action   = ["s3:GetObject", "s3:PutObject"]
      Resource = ["${aws_s3_bucket.papers.arn}/papers/*", "${aws_s3_bucket.papers.arn}/raw/*"]
    },
    {
      # Without it, S3 answers "forbidden" instead of "not found" for a missing file.
      Sid      = "ListPapers"
      Effect   = "Allow"
      Action   = "s3:ListBucket"
      Resource = aws_s3_bucket.papers.arn
    },
  ]
}

resource "aws_iam_role" "execution" {
  name               = "${local.name}-execution"
  assume_role_policy = local.ecs_trust
}

resource "aws_iam_role_policy" "execution" {
  name = "start-tasks"
  role = aws_iam_role.execution.id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Sid      = "LogInToRegistry"
        Effect   = "Allow"
        Action   = "ecr:GetAuthorizationToken"
        Resource = "*" # this action has no narrower scope
      },
      {
        Sid      = "PullImage"
        Effect   = "Allow"
        Action   = ["ecr:BatchCheckLayerAvailability", "ecr:BatchGetImage", "ecr:GetDownloadUrlForLayer"]
        Resource = aws_ecr_repository.app.arn
      },
      {
        Sid      = "ReadSecret"
        Effect   = "Allow"
        Action   = "secretsmanager:GetSecretValue"
        Resource = aws_secretsmanager_secret.app.arn
      },
      {
        Sid      = "WriteLogs"
        Effect   = "Allow"
        Action   = ["logs:CreateLogStream", "logs:PutLogEvents"]
        Resource = [for group in aws_cloudwatch_log_group.app : "${group.arn}:*"]
      },
    ]
  })
}

resource "aws_iam_role" "api" {
  name               = "${local.name}-api"
  assume_role_policy = local.ecs_trust
}

resource "aws_iam_role_policy" "api" {
  name = "api"
  role = aws_iam_role.api.id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = concat(local.papers_statements, [
      {
        Sid    = "SaveAndResumeRuns"
        Effect = "Allow"
        # DynamoDBSaver also has batch calls, used only to delete a conversation.
        Action   = ["dynamodb:GetItem", "dynamodb:PutItem", "dynamodb:Query"]
        Resource = aws_dynamodb_table.checkpoints.arn
      },
      {
        Sid      = "SaveLargeCheckpoints"
        Effect   = "Allow"
        Action   = ["s3:GetObject", "s3:PutObject", "s3:PutObjectTagging"]
        Resource = "${aws_s3_bucket.papers.arn}/checkpoints/*"
      },
      {
        Sid      = "CheckExpirationRule"
        Effect   = "Allow"
        Action   = "s3:GetLifecycleConfiguration"
        Resource = aws_s3_bucket.papers.arn
      },
      {
        Sid    = "StartIndexer"
        Effect = "Allow"
        Action = "ecs:RunTask"
        # The app names the family without a revision, which means "the latest one".
        Resource = [
          aws_ecs_task_definition.indexer.arn_without_revision,
          "${aws_ecs_task_definition.indexer.arn_without_revision}:*",
        ]
        Condition = { ArnEquals = { "ecs:cluster" = aws_ecs_cluster.main.arn } }
      },
      {
        Sid       = "GiveIndexerItsRoles"
        Effect    = "Allow"
        Action    = "iam:PassRole"
        Resource  = [aws_iam_role.execution.arn, aws_iam_role.indexer.arn]
        Condition = { StringEquals = { "iam:PassedToService" = "ecs-tasks.amazonaws.com" } }
      },
    ])
  })
}

resource "aws_iam_role" "indexer" {
  name               = "${local.name}-indexer"
  assume_role_policy = local.ecs_trust
}

resource "aws_iam_role_policy" "indexer" {
  name = "indexer"
  role = aws_iam_role.indexer.id

  policy = jsonencode({
    Version   = "2012-10-17"
    Statement = local.papers_statements
  })
}

# ---- Deployment from GitHub Actions, without any stored AWS key ----

# AWS allows one provider for this address per account.
resource "aws_iam_openid_connect_provider" "github" {
  url            = "https://token.actions.githubusercontent.com"
  client_id_list = ["sts.amazonaws.com"]
}

locals {
  github_owner = split("/", var.github_repository)[0]
  github_name  = try(split("/", var.github_repository)[1], "")
  github_claim = "token.actions.githubusercontent.com"
}

resource "aws_iam_role" "deploy" {
  name                 = "${local.name}-deploy"
  max_session_duration = 3600

  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { Federated = aws_iam_openid_connect_provider.github.arn }
      Action    = "sts:AssumeRoleWithWebIdentity"
      Condition = {
        StringEquals = {
          "${local.github_claim}:aud"        = "sts.amazonaws.com"
          "${local.github_claim}:repository" = var.github_repository
          "${local.github_claim}:ref"        = "refs/heads/${var.github_branch}"
        }
        # Repositories created after 15 July 2026 have their numeric ids in the subject.
        # "@" is not allowed in GitHub names, so the second form matches only this repository.
        StringLike = {
          "${local.github_claim}:sub" = [
            "repo:${var.github_repository}:environment:${var.github_environment}",
            "repo:${local.github_owner}@*/${local.github_name}@*:environment:${var.github_environment}",
          ]
        }
      }
    }]
  })
}

resource "aws_iam_role_policy" "deploy" {
  name = "deploy"
  role = aws_iam_role.deploy.id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        # AWS offers no narrower scope for these actions.
        Sid    = "ActionsWithoutScope"
        Effect = "Allow"
        Action = [
          "ecr:GetAuthorizationToken",
          "ecs:DescribeTaskDefinition",
          "ecs:DeregisterTaskDefinition",
        ]
        Resource = "*"
      },
      {
        Sid    = "PushImage"
        Effect = "Allow"
        Action = [
          "ecr:BatchCheckLayerAvailability",
          "ecr:BatchGetImage",
          "ecr:CompleteLayerUpload",
          "ecr:DescribeImages",
          "ecr:InitiateLayerUpload",
          "ecr:PutImage",
          "ecr:UploadLayerPart",
        ]
        Resource = aws_ecr_repository.app.arn
      },
      {
        Sid    = "RegisterVersions"
        Effect = "Allow"
        Action = ["ecs:RegisterTaskDefinition", "ecs:TagResource"]
        Resource = [
          "${aws_ecs_task_definition.api.arn_without_revision}:*",
          "${aws_ecs_task_definition.indexer.arn_without_revision}:*",
        ]
      },
      {
        Sid      = "UpdateService"
        Effect   = "Allow"
        Action   = ["ecs:DescribeServices", "ecs:UpdateService"]
        Resource = aws_ecs_service.api.arn
      },
      {
        Sid       = "PassTaskRoles"
        Effect    = "Allow"
        Action    = "iam:PassRole"
        Resource  = [aws_iam_role.execution.arn, aws_iam_role.api.arn, aws_iam_role.indexer.arn]
        Condition = { StringEquals = { "iam:PassedToService" = "ecs-tasks.amazonaws.com" } }
      },
      {
        Sid      = "RecordLiveImage"
        Effect   = "Allow"
        Action   = "ssm:PutParameter"
        Resource = aws_ssm_parameter.image_tag.arn
      },
    ]
  })
}
