output "app_url" {
  description = "Public HTTPS address of the API."
  value       = local.has_domain ? "https://${var.domain_name}" : "https://${aws_cloudfront_distribution.main[0].domain_name}"
}

output "secret_name" {
  description = "Secret to fill by hand with the API keys."
  value       = aws_secretsmanager_secret.app.name
}

output "github_deploy_role_arn" {
  description = "Value of the GitHub variable AWS_DEPLOY_ROLE_ARN."
  value       = aws_iam_role.deploy.arn
}

output "ecr_repository_url" {
  description = "Where the Docker images go."
  value       = aws_ecr_repository.app.repository_url
}

output "papers_bucket" {
  description = "Bucket with the papers. A destroy deletes them."
  value       = aws_s3_bucket.papers.bucket
}

output "load_balancer_dns_name" {
  description = "With a domain: target of the CNAME record."
  value       = aws_lb.main.dns_name
}
