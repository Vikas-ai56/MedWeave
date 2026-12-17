variable "region" {
  type    = string
  default = "ap-south-1"
}

variable "vpc_id" {
  description = "the existing Mumbai VPC that holds the console host"
  type        = string
}

variable "instance_id" {
  description = "the existing Mumbai hospital host that runs the console; nothing new is launched"
  type        = string
}

variable "instance_security_group_id" {
  description = "that host's security group; one ingress rule is added to it, from the load balancer only"
  type        = string
}

variable "public_subnet_cidrs" {
  description = "two unused ranges inside the VPC, one per availability zone, for the load balancer"
  type        = list(string)
  validation {
    condition     = length(var.public_subnet_cidrs) == 2 && alltrue([for cidr in var.public_subnet_cidrs : can(cidrhost(cidr, 0))])
    error_message = "give exactly two CIDR ranges"
  }
}

variable "availability_zone_ids" {
  description = "two different zone ids (for example aps1-az1, aps1-az2); zone names differ between accounts"
  type        = list(string)
  validation {
    condition     = length(var.availability_zone_ids) == 2 && var.availability_zone_ids[0] != var.availability_zone_ids[1]
    error_message = "give two different zone ids"
  }
}

variable "allowed_cidrs" {
  description = "who may reach the console, for example [\"203.0.113.7/32\"]. No default: nothing is open until you choose."
  type        = list(string)
  validation {
    condition     = length(var.allowed_cidrs) > 0 && !contains(var.allowed_cidrs, "0.0.0.0/0")
    error_message = "name the networks that may connect; the whole internet is not allowed"
  }
}

variable "certificate_arn" {
  description = "ACM certificate for the HTTPS listener (infra/pki/make_console_cert.sh imports a self-signed one)"
  type        = string
}

variable "console_port" {
  description = "8095 for the control plane dashboard behind the login gate (python -m console.dashboard)"
  type        = number
  default     = 8095
}

variable "health_check_path" {
  description = "an open path the gate answers without a session"
  type        = string
  default     = "/api/healthz"
}

variable "run_id" {
  description = "lowercase, 3-16 characters; part of every name and the medweave:run tag"
  type        = string
  default     = "console"
  validation {
    condition     = can(regex("^[a-z0-9][a-z0-9-]{2,15}$", var.run_id))
    error_message = "run_id must be 3-16 lowercase letters, digits or hyphens"
  }
}

variable "expires_at" {
  description = "RFC 3339 UTC time after which the load balancer must be torn down; it bills every hour it exists"
  type        = string
  validation {
    condition     = can(regex("^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z$", var.expires_at))
    error_message = "expires_at must look like 2026-12-20T18:00:00Z"
  }
}

variable "owner" {
  type = string
}
