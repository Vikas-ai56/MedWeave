"""P1: read-only AWS preflight for a MedWeave stage. Every call is a Describe/Get/List; nothing is created.

    python -m experiments.distributed.aws_preflight --stage smoke-2r [--profile <p>] --out preflight.json

For each region of the stage it records the region's opt-in status, which availability zones offer the
instance types, the account's running On-Demand standard-family vCPU quota (L-1216C47A) and VPC quota
(L-F678F1CE), the VPCs already in the region, and the current Ubuntu 24.04 AMI from the public SSM
parameter. It also lists the account's budgets. The account id is recorded masked. Calls go through
`client(service, region)`; production passes boto3 clients (installed with `pip install boto3`).
"""

import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

STAGES = {
    "smoke-2r": {"regions": ["ap-south-1", "ap-southeast-1"], "hospital_instances": 2, "witness_instances": 0},
    "full-4r": {"regions": ["ap-south-1", "ap-southeast-1", "ap-northeast-1", "ap-southeast-2", "ap-northeast-2"],
                "hospital_instances": 4, "witness_instances": 1},
}  # fmt: skip
INSTANCE_TYPES = {"hospital": "c7i.xlarge", "witness": "t3.small"}
VCPUS = {"c7i.xlarge": 4, "t3.small": 2}
STANDARD_VCPU_QUOTA, VPC_QUOTA = "L-1216C47A", "L-F678F1CE"
UBUNTU_AMI = "/aws/service/canonical/ubuntu/server/24.04/stable/current/amd64/hvm/ebs-gp3/ami-id"

Client = Callable[[str, str], Any]


def mask(account: str) -> str:
    return f"********{account[-4:]}"


def quota(client: Client, region: str, code: str) -> float | None:
    try:
        return client("service-quotas", region).get_service_quota(ServiceCode="ec2" if code == STANDARD_VCPU_QUOTA else "vpc",
                                                                   QuotaCode=code)["Quota"]["Value"]  # fmt: skip
    except Exception:  # noqa: BLE001 - a quota the account cannot read is reported, not fatal
        return None


def check_region(client: Client, region: str, stage: dict[str, Any], opt_in: str) -> dict[str, Any]:
    ec2 = client("ec2", region)
    offered = {}
    for instance_type in sorted(set(INSTANCE_TYPES.values())):
        response = ec2.describe_instance_type_offerings(LocationType="availability-zone", Filters=[{"Name": "instance-type", "Values": [instance_type]}])
        offered[instance_type] = sorted(o["Location"] for o in response["InstanceTypeOfferings"])
    needed = VCPUS[INSTANCE_TYPES["hospital"]] + (VCPUS[INSTANCE_TYPES["witness"]] if region == "ap-northeast-2" and stage["witness_instances"] else 0)
    vcpu_quota, vpc_quota = quota(client, region, STANDARD_VCPU_QUOTA), quota(client, region, VPC_QUOTA)
    vpcs = len(ec2.describe_vpcs()["Vpcs"])
    ami = client("ssm", region).get_parameter(Name=UBUNTU_AMI)["Parameter"]["Value"]
    problems = []
    if opt_in not in ("opt-in-not-required", "opted-in"):
        problems.append(f"region not enabled ({opt_in})")
    problems += [f"{t} not offered" for t, zones in offered.items() if not zones and (t == INSTANCE_TYPES["hospital"] or region == "ap-northeast-2")]
    if vcpu_quota is not None and vcpu_quota < needed:
        problems.append(f"vCPU quota {vcpu_quota} < {needed}")
    if vpc_quota is not None and vpcs + 1 > vpc_quota:
        problems.append(f"VPC quota {vpc_quota} with {vpcs} in use")
    return {"opt_in": opt_in, "offered": offered, "vcpus_needed": needed, "vcpu_quota": vcpu_quota, "vpcs": vpcs,
            "vpc_quota": vpc_quota, "ubuntu_ami": ami, "problems": problems}  # fmt: skip


def preflight(client: Client, stage_name: str) -> dict[str, Any]:
    stage = STAGES[stage_name]
    identity = client("sts", stage["regions"][0]).get_caller_identity()
    regions = {r["RegionName"]: r.get("OptInStatus", "opt-in-not-required")
               for r in client("ec2", stage["regions"][0]).describe_regions(AllRegions=True)["Regions"]}  # fmt: skip
    checked = {region: check_region(client, region, stage, regions.get(region, "unknown")) for region in stage["regions"]}
    budgets = client("budgets", "us-east-1").describe_budgets(AccountId=identity["Account"]).get("Budgets", [])
    return {
        "stage": stage_name, "account": mask(identity["Account"]), "regions": checked,
        "budgets": [b["BudgetName"] for b in budgets],
        "ready": not any(r["problems"] for r in checked.values()),
    }  # fmt: skip


def boto3_client(profile: str | None) -> Client:
    import boto3  # the operator's machine; not a test or runtime dependency

    session = boto3.Session(profile_name=profile)
    return lambda service, region: session.client(service, region_name=region)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Read-only AWS preflight for a MedWeave stage")
    parser.add_argument("--stage", choices=sorted(STAGES), required=True)
    parser.add_argument("--profile")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    result = preflight(boto3_client(args.profile), args.stage)
    args.out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return 0 if result["ready"] else 1


if __name__ == "__main__":
    sys.exit(main())
