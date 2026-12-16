# One host: an EC2 instance reached only through SSM, with an encrypted root volume and a role scoped to
# its site. A hospital also gets
#   - a private bucket (SSE-KMS with the site's own key) for its bootstrap bundle (own certificate pair,
#     own shard) and private backups; only this site's role can read it;
#   - a shared-artifact bucket (SSE-S3) for content-addressed model artifacts, which every hospital role of
#     the run may read and write by name pattern.
# The witness gets neither bucket and no S3 or KMS permission: its role is SSM only.

terraform {
  required_providers {
    aws = {
      source = "hashicorp/aws"
    }
  }
}

variable "run_id" {
  type = string
}

variable "site" {
  type = string
}

variable "role" {
  type = string
}

variable "subnet_id" {
  type = string
}

variable "security_group_id" {
  type = string
}

variable "instance_type" {
  type = string
}

variable "root_volume_gb" {
  type = number
}

variable "ami_id" {
  description = "AMI pinned by the preflight (Ubuntu 24.04, Canonical, x86_64)"
  type        = string
  validation {
    condition     = can(regex("^ami-[0-9a-f]{8,17}$", var.ami_id))
    error_message = "ami_id must be a pinned AMI id"
  }
}

variable "max_runtime_minutes" {
  description = "minutes after first boot at which the host powers itself off; shutdown terminates it"
  type        = number
}

locals {
  hospital = var.role == "hospital"
  prefix   = "mw-${var.run_id}-${var.site}"
}

data "aws_partition" "current" {}

data "aws_iam_policy_document" "assume" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["ec2.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "this" {
  name               = "${local.prefix}-node"
  assume_role_policy = data.aws_iam_policy_document.assume.json
}

resource "aws_iam_role_policy_attachment" "ssm" {
  role       = aws_iam_role.this.name
  policy_arn = "arn:${data.aws_partition.current.partition}:iam::aws:policy/AmazonSSMManagedInstanceCore"
}

resource "aws_iam_instance_profile" "this" {
  name = "${local.prefix}-node"
  role = aws_iam_role.this.name
}

resource "aws_kms_key" "private" {
  count                   = local.hospital ? 1 : 0
  description             = "${local.prefix} private state"
  deletion_window_in_days = 7
  enable_key_rotation     = true
}

resource "aws_s3_bucket" "private" {
  count         = local.hospital ? 1 : 0
  bucket_prefix = "${local.prefix}-pv-"
  force_destroy = true # teardown removes the bundle and backups with the bucket
}

resource "aws_s3_bucket" "shared" {
  count         = local.hospital ? 1 : 0
  bucket_prefix = "${local.prefix}-sh-"
  force_destroy = true
}

resource "aws_s3_bucket_public_access_block" "private" {
  count                   = local.hospital ? 1 : 0
  bucket                  = aws_s3_bucket.private[0].id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket_public_access_block" "shared" {
  count                   = local.hospital ? 1 : 0
  bucket                  = aws_s3_bucket.shared[0].id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket_server_side_encryption_configuration" "private" {
  count  = local.hospital ? 1 : 0
  bucket = aws_s3_bucket.private[0].id
  rule {
    apply_server_side_encryption_by_default {
      sse_algorithm     = "aws:kms"
      kms_master_key_id = aws_kms_key.private[0].arn
    }
    bucket_key_enabled = true
  }
}

resource "aws_s3_bucket_server_side_encryption_configuration" "shared" {
  count  = local.hospital ? 1 : 0
  bucket = aws_s3_bucket.shared[0].id
  rule {
    apply_server_side_encryption_by_default {
      sse_algorithm = "AES256"
    }
  }
}

data "aws_iam_policy_document" "site" {
  count = local.hospital ? 1 : 0
  statement {
    sid       = "OwnPrivateBucket"
    actions   = ["s3:GetObject", "s3:PutObject", "s3:ListBucket"]
    resources = [aws_s3_bucket.private[0].arn, "${aws_s3_bucket.private[0].arn}/*"]
  }
  statement {
    sid       = "OwnPrivateKey"
    actions   = ["kms:Decrypt", "kms:Encrypt", "kms:GenerateDataKey"]
    resources = [aws_kms_key.private[0].arn]
  }
  statement {
    sid     = "RunSharedArtifacts"
    actions = ["s3:GetObject", "s3:PutObject", "s3:DeleteObject", "s3:ListBucket", "s3:GetBucketLocation"]
    resources = [
      "arn:${data.aws_partition.current.partition}:s3:::mw-${var.run_id}-*-sh-*",
      "arn:${data.aws_partition.current.partition}:s3:::mw-${var.run_id}-*-sh-*/*",
    ]
  }
}

resource "aws_iam_role_policy" "site" {
  count  = local.hospital ? 1 : 0
  name   = "${local.prefix}-site"
  role   = aws_iam_role.this.id
  policy = data.aws_iam_policy_document.site[0].json
}

resource "aws_instance" "this" {
  ami                    = var.ami_id
  instance_type          = var.instance_type
  subnet_id              = var.subnet_id
  vpc_security_group_ids = [var.security_group_id]
  iam_instance_profile   = aws_iam_instance_profile.this.name

  instance_initiated_shutdown_behavior = "terminate" # the on-host deadline's poweroff ends the instance and its disk

  metadata_options {
    http_tokens = "required" # IMDSv2 only
  }

  root_block_device {
    volume_type           = "gp3"
    volume_size           = var.root_volume_gb
    encrypted             = true
    delete_on_termination = true
  }

  user_data = templatefile("${path.module}/bootstrap.sh.tftpl", {
    site                = var.site
    role                = var.role
    private_bucket      = local.hospital ? aws_s3_bucket.private[0].id : ""
    max_runtime_minutes = var.max_runtime_minutes
  })

  tags = { Name = "${local.prefix}-${var.role}" }
}

output "instance_id" {
  value = aws_instance.this.id
}

output "private_ip" {
  value = aws_instance.this.private_ip
}

output "ami_id" {
  value = aws_instance.this.ami
}

output "private_bucket" {
  value = local.hospital ? aws_s3_bucket.private[0].id : null
}

output "shared_bucket" {
  value = local.hospital ? aws_s3_bucket.shared[0].id : null
}
