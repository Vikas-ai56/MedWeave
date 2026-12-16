"""P1: read-only AWS preflight for a MedWeave stage. Every call is a Describe/Get/List; nothing is created.

    python -m experiments.distributed.aws_preflight --stage smoke-2r --profile medweave-readonly \
        --out preflight.json --pins smoke-2r.pins.tfvars.json

For each site of the stage (the deployment's catalog key, region and role) it checks and pins what the
plan needs:

- **availability zone**: the zones offering the site's instance type, by zone *ID* (names map to different
  zones in each account); the first available one, in sorted order, is pinned;
- **AMI**: the current Ubuntu 24.04 image from the public SSM parameter, verified with `DescribeImages`
  (Canonical's owner id, x86_64, `available`, EBS root) and pinned;
- **vCPU headroom**: the Running On-Demand Standard instances quota (L-1216C47A) minus the vCPUs of the
  account's running and pending On-Demand instances in the standard families (A, C, D, H, I, M, R, T, Z);
- **VPC and internet gateway headroom**: their quotas (L-F678F1CE, L-A4707A72) minus those in use.

A check the profile cannot answer is `unknown` with the reason, never assumed to pass. `ready` is true only
when every check is `ok`. The pins file (`availability_zone_ids`, `ami_ids`) is a tfvars JSON for
`tofu plan`; it stays local. The account id is reported masked. Calls go through `client(service,
region)`; production passes boto3 clients from the named profile.
"""

import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from experiments.distributed.aws_inventory import pages

CATALOG = {
    "a": ("ap-south-1", "hospital"), "b": ("ap-southeast-1", "hospital"), "c": ("ap-northeast-1", "hospital"),
    "d": ("ap-southeast-2", "hospital"), "w": ("ap-northeast-2", "witness"),
}  # fmt: skip
STAGES = {"smoke-2r": ["a", "b"], "full-4r": ["a", "b", "c", "d", "w"]}
INSTANCE_TYPES = {"hospital": "c7i.xlarge", "witness": "t3.small"}
VCPU_QUOTA, VPC_QUOTA, IGW_QUOTA = "L-1216C47A", "L-F678F1CE", "L-A4707A72"
STANDARD_FAMILIES = frozenset("acdhimrtz")
UBUNTU_AMI = "/aws/service/canonical/ubuntu/server/24.04/stable/current/amd64/hvm/ebs-gp3/ami-id"
CANONICAL_OWNER = "099720109477"

Client = Callable[[str, str], Any]


def mask(account: str) -> str:
    return f"********{account[-4:]}"


def check(fn: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    """Run one check; an error the profile cannot get past makes it `unknown`, with the reason."""
    try:
        return fn()
    except Exception as error:  # noqa: BLE001 - reported, never treated as a pass
        return {"status": "unknown", "reason": f"{type(error).__name__}: {error}"}


def quota(client: Client, region: str, service: str, code: str) -> float:
    return float(client("service-quotas", region).get_service_quota(ServiceCode=service, QuotaCode=code)["Quota"]["Value"])


def zone_check(client: Client, region: str, instance_type: str) -> dict[str, Any]:
    ec2 = client("ec2", region)
    zones = {z["ZoneId"]: z["ZoneName"] for z in ec2.describe_availability_zones(Filters=[{"Name": "state", "Values": ["available"]}])["AvailabilityZones"]
             if z.get("ZoneType", "availability-zone") == "availability-zone"}  # fmt: skip
    offered = pages(ec2.describe_instance_type_offerings, "InstanceTypeOfferings", LocationType="availability-zone-id",
                    Filters=[{"Name": "instance-type", "Values": [instance_type]}])  # fmt: skip
    usable = sorted(o["Location"] for o in offered if o["Location"] in zones)
    if not usable:
        return {"status": "problem", "reason": f"{instance_type} is offered in no available zone", "offered_zone_ids": []}
    return {"status": "ok", "zone_id": usable[0], "zone_name": zones[usable[0]], "offered_zone_ids": usable}


def ami_check(client: Client, region: str) -> dict[str, Any]:
    ami = client("ssm", region).get_parameter(Name=UBUNTU_AMI)["Parameter"]["Value"]
    images = client("ec2", region).describe_images(ImageIds=[ami])["Images"]
    if len(images) != 1:
        return {"status": "problem", "reason": f"{ami} not found", "ami_id": ami}
    image = images[0]
    facts = {"owner": image.get("OwnerId"), "architecture": image.get("Architecture"), "state": image.get("State"),
             "root": image.get("RootDeviceType"), "name": image.get("Name"), "created": image.get("CreationDate")}  # fmt: skip
    wrong = [k for k, v in (("owner", CANONICAL_OWNER), ("architecture", "x86_64"), ("state", "available"), ("root", "ebs")) if facts[k] != v]
    return {"status": "problem" if wrong else "ok", "ami_id": ami, **facts} | ({"reason": f"unexpected {wrong}"} if wrong else {})


def vcpu_check(client: Client, region: str, needed: int) -> dict[str, Any]:
    ec2 = client("ec2", region)
    limit = quota(client, region, "ec2", VCPU_QUOTA)
    running = [i for r in pages(ec2.describe_instances, "Reservations", Filters=[{"Name": "instance-state-name", "Values": ["pending", "running"]}])
               for i in r["Instances"] if i.get("InstanceLifecycle") != "spot" and i["InstanceType"][0] in STANDARD_FAMILIES]  # fmt: skip
    types = sorted({i["InstanceType"] for i in running})
    vcpus = {t["InstanceType"]: t["VCpuInfo"]["DefaultVCpus"] for t in pages(ec2.describe_instance_types, "InstanceTypes", InstanceTypes=types)} if types else {}
    used = sum(vcpus[i["InstanceType"]] for i in running)
    headroom = limit - used
    return {"status": "ok" if headroom >= needed else "problem", "quota": limit, "used": used, "headroom": headroom, "needed": needed}


def network_check(client: Client, region: str) -> dict[str, Any]:
    ec2 = client("ec2", region)
    vpcs, igws = len(pages(ec2.describe_vpcs, "Vpcs")), len(pages(ec2.describe_internet_gateways, "InternetGateways"))
    vpc_limit, igw_limit = quota(client, region, "vpc", VPC_QUOTA), quota(client, region, "vpc", IGW_QUOTA)
    result = {"vpcs": vpcs, "vpc_quota": vpc_limit, "vpc_headroom": vpc_limit - vpcs,
              "internet_gateways": igws, "igw_quota": igw_limit, "igw_headroom": igw_limit - igws}  # fmt: skip
    return {"status": "ok" if min(result["vpc_headroom"], result["igw_headroom"]) >= 1 else "problem", **result}


def check_site(client: Client, key: str, opt_in: str) -> dict[str, Any]:
    region, role = CATALOG[key]
    instance_type = INSTANCE_TYPES[role]
    needed = 4 if role == "hospital" else 2
    return {
        "region": region, "role": role, "instance_type": instance_type,
        "region_enabled": {"status": "ok" if opt_in in ("opt-in-not-required", "opted-in") else ("unknown" if opt_in == "unknown" else "problem"), "opt_in": opt_in},
        "zone": check(lambda: zone_check(client, region, instance_type)),
        "ami": check(lambda: ami_check(client, region)),
        "vcpu": check(lambda: vcpu_check(client, region, needed)),
        "network": check(lambda: network_check(client, region)),
    }  # fmt: skip


CHECKS = ("region_enabled", "zone", "ami", "vcpu", "network")


def preflight(client: Client, stage: str) -> dict[str, Any]:
    keys = STAGES[stage]
    first = CATALOG[keys[0]][0]
    identity = check(lambda: {"status": "ok", "account": mask(client("sts", first).get_caller_identity()["Account"])})
    regions = check(lambda: {"status": "ok", "opt_in": {r["RegionName"]: r.get("OptInStatus", "opt-in-not-required")
                                                        for r in client("ec2", first).describe_regions(AllRegions=True)["Regions"]}})  # fmt: skip
    sites = {key: check_site(client, key, regions.get("opt_in", {}).get(CATALOG[key][0], "unknown")) for key in keys}
    statuses = [identity["status"]] + [site[name]["status"] for site in sites.values() for name in CHECKS]
    pins = {
        "availability_zone_ids": {k: s["zone"]["zone_id"] for k, s in sites.items() if s["zone"]["status"] == "ok"},
        "ami_ids": {k: s["ami"]["ami_id"] for k, s in sites.items() if s["ami"]["status"] == "ok"},
    }  # fmt: skip
    return {
        "stage": stage, "account": identity.get("account", "unknown"), "identity": identity, "sites": sites, "pins": pins,
        "unknown": [f"{k}.{n}: {s[n].get('reason', '')}" for k, s in sites.items() for n in CHECKS if s[n]["status"] == "unknown"],
        "problems": [f"{k}.{n}: {s[n].get('reason', s[n])}" for k, s in sites.items() for n in CHECKS if s[n]["status"] == "problem"],
        "ready": all(status == "ok" for status in statuses),
    }  # fmt: skip


def boto3_client(profile: str | None) -> Client:
    import boto3  # the operator's machine only: pip install -r infra/requirements-operator.txt

    session = boto3.Session(profile_name=profile)
    return lambda service, region: session.client(service, region_name=region)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Read-only AWS preflight for a MedWeave stage")
    parser.add_argument("--stage", choices=sorted(STAGES), required=True)
    parser.add_argument("--profile")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pins", type=Path, required=True, help="tfvars JSON with the pinned zone ids and AMIs, for tofu plan")
    args = parser.parse_args(argv)
    result = preflight(boto3_client(args.profile), args.stage)
    args.out.write_text(json.dumps(result, indent=2))
    args.pins.write_text(json.dumps(result["pins"], indent=2))
    print(json.dumps(result, indent=2))
    return 0 if result["ready"] else 1


if __name__ == "__main__":
    sys.exit(main())
