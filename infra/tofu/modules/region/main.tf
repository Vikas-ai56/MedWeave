# One site's private network in its region: VPC, one subnet, an internet gateway for egress only (SSM,
# package and bootstrap downloads), and a security group that admits nothing from the internet.
# Application ports are open only to the peer VPCs' CIDRs, by role.

terraform {
  required_providers {
    aws = {
      source = "hashicorp/aws"
    }
  }
}

variable "name" {
  type = string
}

variable "role" {
  type = string
  validation {
    condition     = contains(["hospital", "witness"], var.role)
    error_message = "role is hospital or witness"
  }
}

variable "cidr" {
  type = string
}

variable "availability_zone_id" {
  description = "zone *id* pinned by the preflight (zone names map to different zones in each account)"
  type        = string
}

variable "hospital_peer_cidrs" {
  description = "CIDRs of the other hospital VPCs: agent, split-step and etcd peer traffic"
  type        = list(string)
}

variable "witness_peer_cidrs" {
  description = "CIDRs of witness VPCs: etcd peer traffic only"
  type        = list(string)
}

variable "ports" {
  type = object({
    agent      = number
    split_step = number
    etcd_peer  = number
  })
}

resource "aws_vpc" "this" {
  cidr_block           = var.cidr
  enable_dns_support   = true
  enable_dns_hostnames = true
  tags                 = { Name = var.name }
}

resource "aws_subnet" "this" {
  vpc_id                  = aws_vpc.this.id
  cidr_block              = cidrsubnet(var.cidr, 8, 1)
  availability_zone_id    = var.availability_zone_id
  map_public_ip_on_launch = true # egress only: the security group admits no internet traffic
  tags                    = { Name = var.name }
}

resource "aws_internet_gateway" "this" {
  vpc_id = aws_vpc.this.id
  tags   = { Name = var.name }
}

resource "aws_route_table" "this" {
  vpc_id = aws_vpc.this.id
  tags   = { Name = var.name }
}

resource "aws_route" "egress" {
  route_table_id         = aws_route_table.this.id
  destination_cidr_block = "0.0.0.0/0"
  gateway_id             = aws_internet_gateway.this.id
}

resource "aws_route_table_association" "this" {
  subnet_id      = aws_subnet.this.id
  route_table_id = aws_route_table.this.id
}

resource "aws_security_group" "this" {
  name        = "${var.name}-${var.role}"
  description = "MedWeave ${var.role}: peers only, no internet ingress"
  vpc_id      = aws_vpc.this.id

  egress {
    description = "SSM, package mirrors, regional S3, peers"
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }

  dynamic "ingress" {
    for_each = var.role == "hospital" && length(var.hospital_peer_cidrs) > 0 ? [
      { port = var.ports.agent, description = "site agent (mTLS), from hospitals" },
      { port = var.ports.split_step, description = "split-step (mTLS), from hospitals" },
    ] : []
    content {
      description = ingress.value.description
      from_port   = ingress.value.port
      to_port     = ingress.value.port
      protocol    = "tcp"
      cidr_blocks = var.hospital_peer_cidrs
    }
  }

  dynamic "ingress" {
    for_each = length(concat(var.hospital_peer_cidrs, var.witness_peer_cidrs)) > 0 ? [1] : []
    content {
      description = "etcd peer (mTLS), from the other voters"
      from_port   = var.ports.etcd_peer
      to_port     = var.ports.etcd_peer
      protocol    = "tcp"
      cidr_blocks = concat(var.hospital_peer_cidrs, var.witness_peer_cidrs)
    }
  }

  dynamic "ingress" {
    for_each = length(concat(var.hospital_peer_cidrs, var.witness_peer_cidrs)) > 0 ? [1] : []
    content {
      description = "ICMP echo for the RTT matrix (P5)"
      from_port   = 8
      to_port     = 0
      protocol    = "icmp"
      cidr_blocks = concat(var.hospital_peer_cidrs, var.witness_peer_cidrs)
    }
  }

  tags = { Name = var.name }
}

output "vpc_id" {
  value = aws_vpc.this.id
}

output "subnet_id" {
  value = aws_subnet.this.id
}

output "route_table_id" {
  value = aws_route_table.this.id
}

output "security_group_id" {
  value = aws_security_group.this.id
}
