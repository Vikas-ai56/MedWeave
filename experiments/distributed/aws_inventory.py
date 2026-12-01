"""P2: the teardown inventory. What of a run still exists, read-only, after `tofu destroy`.

    python -m experiments.distributed.aws_inventory --run <run_id> --regions ap-south-1 ap-southeast-1 [--profile <p>]

Teardown is verified when this exits 0. It looks two ways, so a resource missed by one is caught by the other:

- by tag: every resource the Resource Groups Tagging API still lists with `medweave:run=<run>` in each
  region (the tagging API can list recently deleted resources, so EC2 and S3 are rechecked directly);
- by kind: EC2 instances not terminated, volumes, VPCs, peering connections not deleted/rejected, and
  KMS keys, in each region; then account-wide S3 buckets and IAM roles named `mw-<run>-` and the budget
  `medweave-<run>`.

A KMS key in `PendingDeletion` (deleted keys wait 7 days) is reported as `scheduled`, not remaining.
Calls go through `client(service, region)`; production passes boto3 clients.
"""

import argparse
import json
import sys
from collections.abc import Callable
from typing import Any

Client = Callable[[str, str], Any]
TAG = "medweave:run"
GONE_PEERING = {"deleted", "rejected", "failed", "expired"}


def tagged(client: Client, region: str, run_id: str) -> list[str]:
    api, arns, token = client("resourcegroupstaggingapi", region), [], ""
    while True:
        response = api.get_resources(TagFilters=[{"Key": TAG, "Values": [run_id]}], **({"PaginationToken": token} if token else {}))
        arns += [r["ResourceARN"] for r in response.get("ResourceTagMappingList", [])]
        if not (token := response.get("PaginationToken", "")):
            return arns


def region_inventory(client: Client, region: str, run_id: str) -> tuple[list[str], list[str]]:
    ec2, by_tag = client("ec2", region), [{"Name": f"tag:{TAG}", "Values": [run_id]}]
    remaining = [f"{region} instance {i['InstanceId']} {i['State']['Name']}"
                 for r in ec2.describe_instances(Filters=by_tag)["Reservations"] for i in r["Instances"] if i["State"]["Name"] != "terminated"]  # fmt: skip
    remaining += [f"{region} volume {v['VolumeId']}" for v in ec2.describe_volumes(Filters=by_tag)["Volumes"]]
    remaining += [f"{region} vpc {v['VpcId']}" for v in ec2.describe_vpcs(Filters=by_tag)["Vpcs"]]
    remaining += [f"{region} peering {p['VpcPeeringConnectionId']} {p['Status']['Code']}"
                  for p in ec2.describe_vpc_peering_connections(Filters=by_tag)["VpcPeeringConnections"]
                  if p["Status"]["Code"] not in GONE_PEERING]  # fmt: skip
    scheduled = []
    kms = client("kms", region)
    for arn in tagged(client, region, run_id):
        if ":kms:" in arn:
            state = kms.describe_key(KeyId=arn)["KeyMetadata"]["KeyState"]
            (scheduled if state == "PendingDeletion" else remaining).append(f"{region} kms {arn} {state}")
        elif not any(kind in arn for kind in (":instance/", ":volume/", ":vpc/", ":vpc-peering-connection/", ":s3:::")):
            remaining.append(f"{region} tagged {arn}")  # subnets, gateways, route tables, security groups, ...
    return remaining, scheduled


def inventory(client: Client, run_id: str, regions: list[str]) -> dict[str, Any]:
    remaining, scheduled = [], []
    for region in regions:
        left, waiting = region_inventory(client, region, run_id)
        remaining += left
        scheduled += waiting
    prefix = f"mw-{run_id}-"
    remaining += [f"s3 bucket {b['Name']}" for b in client("s3", regions[0]).list_buckets()["Buckets"] if b["Name"].startswith(prefix)]
    iam = client("iam", regions[0])
    roles, marker = [], None
    while True:
        response = iam.list_roles(**({"Marker": marker} if marker else {}))
        roles += [r["RoleName"] for r in response["Roles"]]
        if not response.get("IsTruncated"):
            break
        marker = response["Marker"]
    remaining += [f"iam role {name}" for name in roles if name.startswith(prefix)]
    account = client("sts", regions[0]).get_caller_identity()["Account"]
    budgets = client("budgets", "us-east-1").describe_budgets(AccountId=account).get("Budgets", [])
    remaining += [f"budget {b['BudgetName']}" for b in budgets if b["BudgetName"] == f"medweave-{run_id}"]
    return {"run": run_id, "regions": regions, "remaining": remaining, "scheduled": scheduled, "clean": not remaining}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="What of a MedWeave run still exists on AWS (read-only)")
    parser.add_argument("--run", required=True)
    parser.add_argument("--regions", nargs="+", required=True)
    parser.add_argument("--profile")
    args = parser.parse_args(argv)
    from experiments.distributed.aws_preflight import boto3_client

    result = inventory(boto3_client(args.profile), args.run, args.regions)
    print(json.dumps(result, indent=2))
    return 0 if result["clean"] else 1


if __name__ == "__main__":
    sys.exit(main())
