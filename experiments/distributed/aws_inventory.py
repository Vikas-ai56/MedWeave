"""P2: the teardown inventory. What of a run still exists, read-only, after `tofu destroy`.

    python -m experiments.distributed.aws_inventory --run <run_id> --regions ap-south-1 ap-southeast-1 [--profile <p>]

Teardown is verified when this exits 0. It looks two ways, so a resource missed by one is caught by the other:

- by tag: every resource the Resource Groups Tagging API still lists with `medweave:run=<run>` in each
  region (the tagging API can list recently deleted resources, so EC2 and S3 are rechecked directly);
- by kind: EC2 instances not terminated, volumes, VPCs, peering connections not deleted/rejected, and
  KMS keys, in each region; then account-wide S3 buckets, IAM roles and instance profiles named
  `mw-<run>-` and the budget `medweave-<run>`.

Every list is read to its last page. A call that fails (for example, access denied) is reported under
`errors` and the run is not `clean`: an unanswered check never counts as an empty one.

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


def pages(call: Callable[..., dict], key: str, token: str = "NextToken", request_token: str | None = None, **kwargs) -> list[Any]:
    """Every item under `key` across all pages: a truncated first page must never read as "nothing left"."""
    items, next_token = [], None
    while True:
        response = call(**kwargs, **({request_token or token: next_token} if next_token else {}))
        items += response.get(key, [])
        next_token = response.get(token)
        if not next_token:
            return items


def tagged(client: Client, region: str, run_id: str) -> list[str]:
    api = client("resourcegroupstaggingapi", region)
    mappings = pages(api.get_resources, "ResourceTagMappingList", "PaginationToken", TagFilters=[{"Key": TAG, "Values": [run_id]}])
    return [m["ResourceARN"] for m in mappings]


def region_inventory(client: Client, region: str, run_id: str) -> tuple[list[str], list[str]]:
    ec2, by_tag = client("ec2", region), [{"Name": f"tag:{TAG}", "Values": [run_id]}]
    remaining = [f"{region} instance {i['InstanceId']} {i['State']['Name']}"
                 for r in pages(ec2.describe_instances, "Reservations", Filters=by_tag) for i in r["Instances"]
                 if i["State"]["Name"] != "terminated"]  # fmt: skip
    remaining += [f"{region} volume {v['VolumeId']}" for v in pages(ec2.describe_volumes, "Volumes", Filters=by_tag)]
    remaining += [f"{region} vpc {v['VpcId']}" for v in pages(ec2.describe_vpcs, "Vpcs", Filters=by_tag)]
    remaining += [f"{region} peering {p['VpcPeeringConnectionId']} {p['Status']['Code']}"
                  for p in pages(ec2.describe_vpc_peering_connections, "VpcPeeringConnections", Filters=by_tag)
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


def account_inventory(client: Client, run_id: str, region: str) -> list[str]:
    prefix = f"mw-{run_id}-"
    buckets = pages(client("s3", region).list_buckets, "Buckets", "ContinuationToken")
    remaining = [f"s3 bucket {b['Name']}" for b in buckets if b["Name"].startswith(prefix)]
    iam = client("iam", region)
    for kind, call, key, name in (("role", iam.list_roles, "Roles", "RoleName"),
                                  ("instance profile", iam.list_instance_profiles, "InstanceProfiles", "InstanceProfileName")):  # fmt: skip
        remaining += [f"iam {kind} {item[name]}" for item in pages(call, key, "Marker") if item[name].startswith(prefix)]
    account = client("sts", region).get_caller_identity()["Account"]
    budgets = pages(client("budgets", "us-east-1").describe_budgets, "Budgets", AccountId=account)
    remaining += [f"budget {b['BudgetName']}" for b in budgets if b["BudgetName"] == f"medweave-{run_id}"]
    return remaining


def inventory(client: Client, run_id: str, regions: list[str]) -> dict[str, Any]:
    """`clean` only when every call answered and nothing of the run is left; a failed call is never "clean"."""
    remaining, scheduled, errors = [], [], []
    checks = [(region, lambda r=region: region_inventory(client, r, run_id)) for region in regions]
    checks.append(("account", lambda: (account_inventory(client, run_id, regions[0]), [])))
    for scope, check in checks:
        try:
            left, waiting = check()
        except Exception as error:  # noqa: BLE001 - an unanswered check is reported as unknown, not as empty
            errors.append(f"{scope}: {type(error).__name__}: {error}")
            continue
        remaining += left
        scheduled += waiting
    return {"run": run_id, "regions": regions, "remaining": remaining, "scheduled": scheduled, "errors": errors,
            "clean": not remaining and not errors}  # fmt: skip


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
