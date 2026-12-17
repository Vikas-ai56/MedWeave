# The console's front door: an internet-facing load balancer in the Mumbai VPC, in front of the console on
# an existing hospital host. It carries browser traffic only; hospital-to-hospital traffic keeps its own
# mutual-TLS path and never goes through a layer-7 balancer.
#
#   browser --443--> ALB (two public subnets) --console_port--> existing host (private subnet)
#
# Created: two public subnets, a route table to the VPC's internet gateway, the balancer with its target
# group and listeners, and the balancer's security group. Changed: one ingress rule added to the host's
# security group. Not created: instances, NAT gateways, volumes, IAM. `tofu plan` first; apply only with
# the project owner's explicit approval.

terraform {
  required_version = ">= 1.9.0"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = ">= 5.80.0, < 7.0.0"
    }
  }
}

provider "aws" {
  region = var.region
  default_tags {
    tags = {
      Project               = "medweave"
      ManagedBy             = "opentofu"
      "medweave:run"        = var.run_id
      "medweave:stage"      = "console"
      "medweave:owner"      = var.owner
      "medweave:expires-at" = var.expires_at
    }
  }
}

data "aws_vpc" "this" {
  id = var.vpc_id
}

data "aws_internet_gateway" "this" {
  filter {
    name   = "attachment.vpc-id"
    values = [var.vpc_id]
  }
}

resource "aws_subnet" "public" {
  count                   = 2
  vpc_id                  = var.vpc_id
  cidr_block              = var.public_subnet_cidrs[count.index]
  availability_zone_id    = var.availability_zone_ids[count.index]
  map_public_ip_on_launch = false
  tags                    = { Name = "${var.run_id}-public-${count.index}" }

  lifecycle {
    precondition {
      condition     = alltrue([for cidr in var.public_subnet_cidrs : cidrcontains(data.aws_vpc.this.cidr_block, cidr)])
      error_message = "the public ranges must lie inside the VPC's ${data.aws_vpc.this.cidr_block}"
    }
  }
}

resource "aws_route_table" "public" {
  vpc_id = var.vpc_id
  tags   = { Name = "${var.run_id}-public" }
}

resource "aws_route" "internet" {
  route_table_id         = aws_route_table.public.id
  destination_cidr_block = "0.0.0.0/0"
  gateway_id             = data.aws_internet_gateway.this.id
}

resource "aws_route_table_association" "public" {
  count          = 2
  subnet_id      = aws_subnet.public[count.index].id
  route_table_id = aws_route_table.public.id
}

resource "aws_security_group" "alb" {
  name        = "${var.run_id}-alb"
  description = "MedWeave console load balancer: listed networks in, the console host out"
  vpc_id      = var.vpc_id
}

resource "aws_vpc_security_group_ingress_rule" "https" {
  for_each          = toset(var.allowed_cidrs)
  security_group_id = aws_security_group.alb.id
  description       = "console, HTTPS"
  ip_protocol       = "tcp"
  from_port         = 443
  to_port           = 443
  cidr_ipv4         = each.value
}

resource "aws_vpc_security_group_ingress_rule" "http_redirect" {
  for_each          = toset(var.allowed_cidrs)
  security_group_id = aws_security_group.alb.id
  description       = "console, HTTP (redirected to HTTPS)"
  ip_protocol       = "tcp"
  from_port         = 80
  to_port           = 80
  cidr_ipv4         = each.value
}

resource "aws_vpc_security_group_egress_rule" "to_console" {
  security_group_id            = aws_security_group.alb.id
  description                  = "console host"
  ip_protocol                  = "tcp"
  from_port                    = var.console_port
  to_port                      = var.console_port
  referenced_security_group_id = var.instance_security_group_id
}

# The one change to an existing resource: the host's security group admits the console port from the
# balancer's group and nothing else.
resource "aws_vpc_security_group_ingress_rule" "console_from_alb" {
  security_group_id            = var.instance_security_group_id
  description                  = "console, from the load balancer"
  ip_protocol                  = "tcp"
  from_port                    = var.console_port
  to_port                      = var.console_port
  referenced_security_group_id = aws_security_group.alb.id
}

resource "aws_lb" "console" {
  name                       = "${var.run_id}-alb"
  load_balancer_type         = "application"
  internal                   = false
  security_groups            = [aws_security_group.alb.id]
  subnets                    = aws_subnet.public[*].id
  drop_invalid_header_fields = true
  idle_timeout               = 60
  enable_deletion_protection = false # the run's expiry must be able to tear it down
}

resource "aws_lb_target_group" "console" {
  name        = "${var.run_id}-tg"
  vpc_id      = var.vpc_id
  protocol    = "HTTP"
  port        = var.console_port
  target_type = "instance"

  health_check {
    path                = var.health_check_path
    matcher             = "200"
    interval            = 15
    timeout             = 5
    healthy_threshold   = 2
    unhealthy_threshold = 3
  }
}

resource "aws_lb_target_group_attachment" "console" {
  target_group_arn = aws_lb_target_group.console.arn
  target_id        = var.instance_id
  port             = var.console_port
}

resource "aws_lb_listener" "https" {
  load_balancer_arn = aws_lb.console.arn
  port              = 443
  protocol          = "HTTPS"
  ssl_policy        = "ELBSecurityPolicy-TLS13-1-2-2021-06"
  certificate_arn   = var.certificate_arn

  default_action {
    type             = "forward"
    target_group_arn = aws_lb_target_group.console.arn
  }
}

resource "aws_lb_listener" "http" {
  load_balancer_arn = aws_lb.console.arn
  port              = 80
  protocol          = "HTTP"

  default_action {
    type = "redirect"
    redirect {
      port        = "443"
      protocol    = "HTTPS"
      status_code = "HTTP_301"
    }
  }
}
