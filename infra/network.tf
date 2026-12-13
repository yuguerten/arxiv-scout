# Tasks run in public subnets with a public IP. A NAT gateway would hide them, but it
# costs about $36/month in Paris, as much as the rest of the system. A public IP here
# only serves outgoing calls: the security groups below refuse incoming traffic that
# does not come from the load balancer.

locals {
  has_domain = var.domain_name != ""
  anywhere   = "0.0.0.0/0"
}

data "aws_availability_zones" "available" {
  state = "available"
}

resource "aws_vpc" "main" {
  cidr_block           = "10.0.0.0/16"
  enable_dns_hostnames = true
  tags                 = { Name = local.name }
}

resource "aws_internet_gateway" "main" {
  vpc_id = aws_vpc.main.id
}

# A load balancer needs two zones.
resource "aws_subnet" "public" {
  count             = 2
  vpc_id            = aws_vpc.main.id
  cidr_block        = cidrsubnet(aws_vpc.main.cidr_block, 8, count.index)
  availability_zone = data.aws_availability_zones.available.names[count.index]
  tags              = { Name = "${local.name}-public-${count.index}" }
}

resource "aws_route_table" "public" {
  vpc_id = aws_vpc.main.id

  route {
    cidr_block = local.anywhere
    gateway_id = aws_internet_gateway.main.id
  }
}

resource "aws_route_table_association" "public" {
  count          = 2
  subnet_id      = aws_subnet.public[count.index].id
  route_table_id = aws_route_table.public.id
}

# AWS creates this group open between its members. Without rules it allows nothing.
resource "aws_default_security_group" "unused" {
  vpc_id = aws_vpc.main.id
}

# ---- Load balancer ----

resource "aws_security_group" "alb" {
  name        = "${local.name}-alb"
  description = "Load balancer"
  vpc_id      = aws_vpc.main.id
}

# Addresses that CloudFront uses to call origins. AWS keeps the list up to date.
data "aws_ec2_managed_prefix_list" "cloudfront" {
  count = local.has_domain ? 0 : 1
  name  = "com.amazonaws.global.cloudfront.origin-facing"
}

resource "aws_vpc_security_group_ingress_rule" "alb_from_cloudfront" {
  count             = local.has_domain ? 0 : 1
  security_group_id = aws_security_group.alb.id
  description       = "CloudFront only"
  prefix_list_id    = data.aws_ec2_managed_prefix_list.cloudfront[0].id
  ip_protocol       = "tcp"
  from_port         = 80
  to_port           = 80
}

resource "aws_vpc_security_group_ingress_rule" "alb_from_internet" {
  count             = local.has_domain ? 1 : 0
  security_group_id = aws_security_group.alb.id
  description       = "HTTPS from users"
  cidr_ipv4         = local.anywhere
  ip_protocol       = "tcp"
  from_port         = 443
  to_port           = 443
}

resource "aws_vpc_security_group_egress_rule" "alb_to_api" {
  security_group_id            = aws_security_group.alb.id
  description                  = "API tasks"
  referenced_security_group_id = aws_security_group.api.id
  ip_protocol                  = "tcp"
  from_port                    = local.api_port
  to_port                      = local.api_port
}

# ---- Tasks ----

resource "aws_security_group" "api" {
  name        = "${local.name}-api"
  description = "API tasks"
  vpc_id      = aws_vpc.main.id
}

resource "aws_vpc_security_group_ingress_rule" "api_from_alb" {
  security_group_id            = aws_security_group.api.id
  description                  = "Load balancer only"
  referenced_security_group_id = aws_security_group.alb.id
  ip_protocol                  = "tcp"
  from_port                    = local.api_port
  to_port                      = local.api_port
}

# The indexer receives no traffic at all.
resource "aws_security_group" "indexer" {
  name        = "${local.name}-indexer"
  description = "Indexer tasks"
  vpc_id      = aws_vpc.main.id
}

# Every service we call (AWS, arXiv, Albert, Weaviate, Langfuse) uses HTTPS.
resource "aws_vpc_security_group_egress_rule" "https" {
  for_each = {
    api     = aws_security_group.api.id
    indexer = aws_security_group.indexer.id
  }
  security_group_id = each.value
  description       = "HTTPS to outside APIs"
  cidr_ipv4         = local.anywhere
  ip_protocol       = "tcp"
  from_port         = 443
  to_port           = 443
}
