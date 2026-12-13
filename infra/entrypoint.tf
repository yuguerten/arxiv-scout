# The public HTTPS address. Two cases:
#
# - No domain (default): CloudFront gives a free https://xxxx.cloudfront.net address
#   with a certificate. It reaches the load balancer through a "VPC origin", so the
#   load balancer has no public address. The hop from CloudFront to the load balancer
#   is HTTP inside the AWS private network: CloudFront accepts only a certificate from
#   a public authority there, and that needs a domain.
# - With a domain: users reach the load balancer directly, with your ACM certificate.
#
# In both cases nothing listens for HTTP on the internet.

resource "aws_lb" "main" {
  name               = local.name
  load_balancer_type = "application"
  internal           = !local.has_domain
  security_groups    = [aws_security_group.alb.id]
  subnets            = aws_subnet.public[*].id

  # A stream is cut after this much silence. The API sends a heartbeat every 15 s.
  idle_timeout               = 120
  drop_invalid_header_fields = true

  # The internet gateway must exist first for a public load balancer or a VPC origin.
  depends_on = [aws_internet_gateway.main]
}

resource "aws_lb_target_group" "api" {
  name        = "${local.name}-api"
  vpc_id      = aws_vpc.main.id
  target_type = "ip"
  protocol    = "HTTP"
  port        = local.api_port

  # Time left to open requests before the old version is stopped.
  deregistration_delay = 30

  health_check {
    path                = "/health"
    matcher             = "200"
    interval            = 15
    timeout             = 5
    healthy_threshold   = 2
    unhealthy_threshold = 3
  }
}

resource "aws_lb_listener" "main" {
  load_balancer_arn = aws_lb.main.arn
  port              = local.has_domain ? 443 : 80
  protocol          = local.has_domain ? "HTTPS" : "HTTP"
  certificate_arn   = local.has_domain ? var.certificate_arn : null
  ssl_policy        = local.has_domain ? "ELBSecurityPolicy-TLS13-1-2-2021-06" : null

  default_action {
    type             = "forward"
    target_group_arn = aws_lb_target_group.api.arn
  }
}

# ---- CloudFront, only without a domain ----

resource "aws_cloudfront_vpc_origin" "alb" {
  count = local.has_domain ? 0 : 1

  vpc_origin_endpoint_config {
    name                   = local.name
    arn                    = aws_lb.main.arn
    http_port              = 80
    https_port             = 443 # required by the API, unused
    origin_protocol_policy = "http-only"

    origin_ssl_protocols {
      items    = ["TLSv1.2"]
      quantity = 1
    }
  }

  # CloudFront may only use a load balancer that is ready.
  depends_on = [aws_lb_listener.main]
}

data "aws_cloudfront_cache_policy" "disabled" {
  count = local.has_domain ? 0 : 1
  name  = "Managed-CachingDisabled"
}

# Passes the Authorization header through to the API.
data "aws_cloudfront_origin_request_policy" "all_viewer" {
  count = local.has_domain ? 0 : 1
  name  = "Managed-AllViewer"
}

resource "aws_cloudfront_distribution" "main" {
  count = local.has_domain ? 0 : 1

  comment         = local.name
  enabled         = true
  is_ipv6_enabled = true
  price_class     = "PriceClass_100" # Europe and North America

  origin {
    origin_id   = "alb"
    domain_name = aws_lb.main.dns_name

    vpc_origin_config {
      vpc_origin_id = aws_cloudfront_vpc_origin.alb[0].id
      # Longest silence, first byte included. The default is 30 s.
      origin_read_timeout = 60
    }
  }

  default_cache_behavior {
    target_origin_id         = "alb"
    viewer_protocol_policy   = "https-only"
    allowed_methods          = ["GET", "HEAD", "OPTIONS", "PUT", "POST", "PATCH", "DELETE"]
    cached_methods           = ["GET", "HEAD"]
    cache_policy_id          = data.aws_cloudfront_cache_policy.disabled[0].id
    origin_request_policy_id = data.aws_cloudfront_origin_request_policy.all_viewer[0].id
    compress                 = false # events must leave as soon as they are written
  }

  restrictions {
    geo_restriction {
      restriction_type = "none"
    }
  }

  viewer_certificate {
    cloudfront_default_certificate = true
  }
}
