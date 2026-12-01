output "nodes" {
  description = "per site: region, instance, private address, AMI and buckets"
  value = {
    for key, site in local.sites : site.site => {
      region         = site.region
      instance_id    = module.node[key].instance_id
      private_ip     = module.node[key].private_ip
      ami_id         = module.node[key].ami_id
      private_bucket = module.node[key].private_bucket
      shared_bucket  = module.node[key].shared_bucket
    }
  }
}

output "peering" {
  value = { for key, link in module.peering : key => link.id }
}

output "regions" {
  value = sort(distinct([for site in values(local.sites) : site.region]))
}

output "teardown" {
  description = "the two commands that end the run and prove it"
  value = {
    destroy   = "tofu -chdir=infra/tofu/deployment destroy -var-file=${var.stage}.tfvars -var run_id=${var.run_id}"
    inventory = "python -m experiments.distributed.aws_inventory --run ${var.run_id} --regions ${join(" ", sort(distinct([for site in values(local.sites) : site.region])))}"
  }
}
