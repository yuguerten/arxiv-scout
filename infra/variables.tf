# ---- You must set these ----

variable "budget_email" {
  description = "Address that receives the monthly budget alerts."
  type        = string
}

variable "github_repository" {
  description = "Repository allowed to deploy, as owner/name."
  type        = string

  validation {
    condition     = can(regex("^[A-Za-z0-9-]+/[A-Za-z0-9._-]+$", var.github_repository))
    error_message = "Write it as owner/name, without https:// and without wildcards."
  }
}

variable "weaviate_url" {
  description = "HTTPS address of the Weaviate Cloud cluster."
  type        = string

  validation {
    condition     = startswith(var.weaviate_url, "https://")
    error_message = "The Weaviate key would travel unencrypted: use an https:// address."
  }
}

# ---- Everything below has a working default ----

variable "aws_region" {
  description = "AWS region. Paris by default."
  type        = string
  default     = "eu-west-3"
}

variable "monthly_budget_usd" {
  description = "Alerts are sent relative to this amount. AWS does not stop at this limit."
  type        = number
  default     = 50
}

variable "optional_secrets" {
  description = "Optional keys that you stored in the secret. ECS refuses to start a task that names a missing key, so list only those you filled."
  type        = set(string)
  default     = []

  validation {
    condition = length(setsubtract(var.optional_secrets, [
      "EMBEDDING_API_KEY", "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "SEMANTIC_SCHOLAR_API_KEY",
    ])) == 0
    error_message = "Allowed: EMBEDDING_API_KEY, LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, SEMANTIC_SCHOLAR_API_KEY."
  }
}

variable "extra_environment" {
  description = "More settings from app/config.py, for example { MAX_PAPERS = \"8\" }. Never put a key here: it would be readable in the Terraform state."
  type        = map(string)
  default     = {}

  validation {
    condition     = alltrue([for name in keys(var.extra_environment) : !can(regex("(KEY|TOKEN|PASSWORD|SECRET)$", upper(name)))])
    error_message = "Secrets belong in Secrets Manager, not in extra_environment."
  }
}

variable "domain_name" {
  description = "Optional domain, such as research.example.com. Empty: use a free CloudFront address."
  type        = string
  default     = ""
}

variable "certificate_arn" {
  description = "ACM certificate for domain_name, already issued, in aws_region."
  type        = string
  default     = ""

  validation {
    condition     = (var.certificate_arn == "") == (var.domain_name == "")
    error_message = "Set domain_name and certificate_arn together, or neither."
  }
}

variable "github_environment" {
  description = "GitHub environment that the deploy job runs in."
  type        = string
  default     = "production"
}

variable "github_branch" {
  description = "The only branch that can deploy."
  type        = string
  default     = "master"
}
