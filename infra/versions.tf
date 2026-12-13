terraform {
  required_version = ">= 1.11"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 6.75"
    }
  }
}

provider "aws" {
  region = var.aws_region

  # Every resource carries this tag, so leftovers are easy to find after a destroy.
  default_tags {
    tags = { Project = local.name }
  }
}
