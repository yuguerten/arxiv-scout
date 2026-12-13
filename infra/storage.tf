# `terraform destroy` deletes everything in this file, including the papers.

# Schema required by DynamoDBSaver in langgraph_checkpoint_aws.
resource "aws_dynamodb_table" "checkpoints" {
  name         = "${local.name}-checkpoints"
  billing_mode = "PAY_PER_REQUEST"
  hash_key     = "PK"
  range_key    = "SK"

  attribute {
    name = "PK"
    type = "S"
  }

  attribute {
    name = "SK"
    type = "S"
  }

  ttl {
    attribute_name = "ttl"
    enabled        = true
  }
}

# No versioning: a paper never changes and can be downloaded again from arXiv, so old
# copies would only cost money.
resource "aws_s3_bucket" "papers" {
  bucket_prefix = "${local.name}-papers-" # bucket names are unique across all of AWS
  force_destroy = true
}

resource "aws_s3_bucket_public_access_block" "papers" {
  bucket                  = aws_s3_bucket.papers.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket_server_side_encryption_configuration" "papers" {
  bucket = aws_s3_bucket.papers.id

  rule {
    apply_server_side_encryption_by_default {
      sse_algorithm = "AES256"
    }
  }
}

resource "aws_s3_bucket_policy" "papers" {
  bucket = aws_s3_bucket.papers.id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Sid       = "RefuseUnencryptedConnections"
      Effect    = "Deny"
      Principal = "*"
      Action    = "s3:*"
      Resource  = [aws_s3_bucket.papers.arn, "${aws_s3_bucket.papers.arn}/*"]
      Condition = { Bool = { "aws:SecureTransport" = "false" } }
    }]
  })

  depends_on = [aws_s3_bucket_public_access_block.papers]
}

resource "aws_s3_bucket_lifecycle_configuration" "papers" {
  bucket = aws_s3_bucket.papers.id

  # Checkpoints over 350 KB do not fit in DynamoDB, so the saver writes them here.
  # It looks for exactly this rule ID and would try to create the rule without it.
  rule {
    id     = "checkpoints-ttl-expiration-${local.checkpoint_ttl_days}d"
    status = "Enabled"

    filter {
      and {
        prefix = "checkpoints/"
        tags   = { "ttl-days" = tostring(local.checkpoint_ttl_days) }
      }
    }

    expiration {
      days = local.checkpoint_ttl_days
    }
  }

  rule {
    id     = "clean-failed-uploads"
    status = "Enabled"
    filter {}

    abort_incomplete_multipart_upload {
      days_after_initiation = 1
    }
  }
}

# One JSON secret instead of seven: AWS charges $0.40 per secret per month.
# Terraform creates it empty, so no key ever reaches the state file. See docs/deploy.md.
resource "aws_secretsmanager_secret" "app" {
  name                    = "${local.name}/app"
  description             = "API keys of the research agent, as one JSON object"
  recovery_window_in_days = 0 # delete at once, so the name is free for the next demo
}

resource "aws_ecr_repository" "app" {
  name                 = local.name
  image_tag_mutability = "IMMUTABLE" # a commit always means the same image
  force_delete         = true

  image_scanning_configuration {
    scan_on_push = true
  }
}

resource "aws_ecr_lifecycle_policy" "app" {
  repository = aws_ecr_repository.app.name

  policy = jsonencode({
    rules = [{
      rulePriority = 1
      description  = "Keep the five latest images"
      selection    = { tagStatus = "any", countType = "imageCountMoreThan", countNumber = 5 }
      action       = { type = "expire" }
    }]
  })
}
