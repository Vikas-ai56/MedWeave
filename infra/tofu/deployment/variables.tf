variable "sites" {
  description = "catalog keys to deploy: a-d are hospital regions, w the witness"
  type        = list(string)
  validation {
    condition     = length(var.sites) > 0 && alltrue([for key in var.sites : contains(["a", "b", "c", "d", "w"], key)])
    error_message = "sites must be keys of the catalog: a, b, c, d, w"
  }
}

variable "stage" {
  type = string
  validation {
    condition     = contains(["smoke-2r", "full-4r"], var.stage)
    error_message = "stage is smoke-2r or full-4r"
  }
}

variable "run_id" {
  description = "lowercase, 3-16 characters; part of every name and the medweave:run tag"
  type        = string
  validation {
    condition     = can(regex("^[a-z0-9][a-z0-9-]{2,15}$", var.run_id))
    error_message = "run_id must be 3-16 lowercase letters, digits or hyphens"
  }
}

variable "expires_at" {
  description = "RFC 3339 UTC time after which anything still tagged with this run must be torn down"
  type        = string
  validation {
    condition     = can(regex("^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z$", var.expires_at))
    error_message = "expires_at must look like 2026-12-02T18:00:00Z"
  }
}

variable "owner" {
  type = string
}

variable "alert_email" {
  description = "budget alert recipient; pass at apply time, never commit it"
  type        = string
  sensitive   = true
}

variable "budget_limit_usd" {
  type    = number
  default = 10
}

variable "instance_type" {
  type    = string
  default = "c7i.xlarge"
}

variable "witness_instance_type" {
  type    = string
  default = "t3.small"
}

variable "root_volume_gb" {
  type    = number
  default = 30
}

variable "ami_ids" {
  description = "catalog key -> AMI pinned by the preflight (its pins file); every deployed site needs one"
  type        = map(string)
}

variable "availability_zone_ids" {
  description = "catalog key -> zone id pinned by the preflight, offering the site's instance type"
  type        = map(string)
}

variable "max_runtime_minutes" {
  description = "each host powers itself off (and so terminates) this long after first boot"
  type        = number
  validation {
    condition     = var.max_runtime_minutes >= 30 && var.max_runtime_minutes <= 360
    error_message = "max_runtime_minutes must be between 30 and 360"
  }
}

variable "ports" {
  type = object({
    agent      = number
    split_step = number
    etcd_peer  = number
  })
  default = {
    agent      = 7400
    split_step = 7443
    etcd_peer  = 2380
  }
}
