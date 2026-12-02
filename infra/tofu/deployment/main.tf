# The MedWeave AWS deployment: one root, the stage chosen by `sites`.
#
#   smoke-2r.tfvars   sites a, b                 two hospital regions, one peering link: the data-path smoke
#   full-4r.tfvars    sites a, b, c, d, w        four hospital regions, the witness, 6 + 4 peering links
#
# Keep each stage in its own workspace (`tofu workspace select -or-create smoke-2r`). Every resource carries
# the run's tags through `default_tags`, including `medweave:expires-at`; the teardown inventory
# (experiments/distributed/aws_inventory.py) finds anything left with `medweave:run`.

terraform {
  required_version = ">= 1.9.0" # provider for_each
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = ">= 5.80.0, < 7.0.0"
    }
  }
}

locals {
  catalog = {
    a = { region = "ap-south-1", site = "inst-1", role = "hospital", cidr = "10.10.0.0/16" }
    b = { region = "ap-southeast-1", site = "inst-2", role = "hospital", cidr = "10.20.0.0/16" }
    c = { region = "ap-northeast-1", site = "inst-3", role = "hospital", cidr = "10.30.0.0/16" }
    d = { region = "ap-southeast-2", site = "inst-4", role = "hospital", cidr = "10.40.0.0/16" }
    w = { region = "ap-northeast-2", site = "witness-w", role = "witness", cidr = "10.50.0.0/16" }
  }
  sites     = { for key in var.sites : key => local.catalog[key] }
  hospitals = { for key, site in local.sites : key => site if site.role == "hospital" }
  witnesses = { for key, site in local.sites : key => site if site.role == "witness" }
  # Every hospital pair, and every hospital with the witness; never witness with witness.
  # HCL compares numbers only, so each unordered pair is taken once by its position in the sorted keys.
  site_keys = sort(keys(local.sites))
  pairs = {
    for pair in setproduct(range(length(local.site_keys)), range(length(local.site_keys))) :
    "${local.site_keys[pair[0]]}-${local.site_keys[pair[1]]}" => { requester = local.site_keys[pair[0]], accepter = local.site_keys[pair[1]] }
    if pair[0] < pair[1] && (local.sites[local.site_keys[pair[0]]].role == "hospital" || local.sites[local.site_keys[pair[1]]].role == "hospital")
  }
  tags = {
    Project               = "medweave"
    ManagedBy             = "opentofu"
    "medweave:run"        = var.run_id
    "medweave:stage"      = var.stage
    "medweave:owner"      = var.owner
    "medweave:expires-at" = var.expires_at
  }
}

# Over the whole catalog, not the selected sites: a provider instance must outlive the resources it
# destroys, so shrinking `sites` never removes the provider of a site still being torn down.
provider "aws" {
  alias    = "by_site"
  for_each = local.catalog
  region   = each.value.region
  default_tags {
    tags = local.tags
  }
}

provider "aws" {
  alias  = "billing"
  region = "us-east-1"
  default_tags {
    tags = local.tags
  }
}

module "region" {
  for_each  = local.sites
  source    = "../modules/region"
  providers = { aws = aws.by_site[each.key] }

  name                 = "mw-${var.run_id}-${each.value.site}"
  role                 = each.value.role
  cidr                 = each.value.cidr
  availability_zone_id = var.availability_zone_ids[each.key]
  hospital_peer_cidrs  = [for key, site in local.hospitals : site.cidr if key != each.key]
  witness_peer_cidrs   = each.value.role == "hospital" ? [for site in values(local.witnesses) : site.cidr] : []
  ports                = var.ports
}

module "node" {
  for_each  = local.sites
  source    = "../modules/node"
  providers = { aws = aws.by_site[each.key] }

  run_id              = var.run_id
  site                = each.value.site
  role                = each.value.role
  subnet_id           = module.region[each.key].subnet_id
  security_group_id   = module.region[each.key].security_group_id
  instance_type       = each.value.role == "witness" ? var.witness_instance_type : var.instance_type
  root_volume_gb      = var.root_volume_gb
  ami_id              = var.ami_ids[each.key]
  max_runtime_minutes = var.max_runtime_minutes
}

module "peering" {
  for_each = local.pairs
  source   = "../modules/peering"
  providers = {
    aws.requester = aws.by_site[each.value.requester]
    aws.accepter  = aws.by_site[each.value.accepter]
  }

  name = "mw-${var.run_id}-${each.key}"
  requester = {
    vpc_id         = module.region[each.value.requester].vpc_id
    route_table_id = module.region[each.value.requester].route_table_id
    cidr           = local.sites[each.value.requester].cidr
  }
  accepter = {
    vpc_id         = module.region[each.value.accepter].vpc_id
    route_table_id = module.region[each.value.accepter].route_table_id
    cidr           = local.sites[each.value.accepter].cidr
    region         = local.sites[each.value.accepter].region
  }
}

module "budget" {
  source    = "../modules/budget"
  providers = { aws = aws.billing }

  name        = "medweave-${var.run_id}"
  limit_usd   = var.budget_limit_usd
  alert_email = var.alert_email
}
