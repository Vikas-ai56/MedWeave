"""P1 preflight and P2 teardown inventory against fake AWS clients: read-only calls, and what counts as left."""

import pytest

from experiments.distributed.aws_inventory import inventory
from experiments.distributed.aws_preflight import preflight

READ_ONLY = ("describe_", "get_", "list_")


class Fake:
    """Answers only the read calls given to it, records every call, and refuses anything else."""

    def __init__(self, calls: list, service: str, region: str, answers: dict) -> None:
        self._calls, self._service, self._region, self._answers = calls, service, region, answers

    def __getattr__(self, name):
        assert name.startswith(READ_ONLY), f"{self._service}.{name} is not a read-only call"

        def call(**kwargs):
            self._calls.append((self._service, self._region, name))
            answer = self._answers[(self._service, name)]
            return answer(self._region, kwargs) if callable(answer) else answer

        return call


def factory(answers: dict):
    calls: list = []
    return (lambda service, region: Fake(calls, service, region, answers)), calls


def preflight_answers(overrides: dict | None = None) -> dict:
    answers = {
        ("sts", "get_caller_identity"): {"Account": "123456789012"},
        ("ec2", "describe_regions"): {"Regions": [{"RegionName": r, "OptInStatus": "opt-in-not-required"}
                                                  for r in ("ap-south-1", "ap-southeast-1", "ap-northeast-1", "ap-southeast-2", "ap-northeast-2")]},
        ("ec2", "describe_instance_type_offerings"): lambda region, kw: {"InstanceTypeOfferings": [{"Location": f"{region}a"}]},
        ("ec2", "describe_vpcs"): {"Vpcs": [{"VpcId": "vpc-default"}]},
        ("service-quotas", "get_service_quota"): lambda region, kw: {"Quota": {"Value": 32.0 if kw["QuotaCode"] == "L-1216C47A" else 5.0}},
        ("ssm", "get_parameter"): lambda region, kw: {"Parameter": {"Value": f"ami-{region}"}},
        ("budgets", "describe_budgets"): {"Budgets": [{"BudgetName": "existing"}]},
    }  # fmt: skip
    return answers | (overrides or {})


def test_preflight_reads_only_and_reports_each_region():
    client, calls = factory(preflight_answers())
    result = preflight(client, "smoke-2r")
    assert result["ready"] and result["account"] == "********9012"  # the account id is masked
    assert sorted(result["regions"]) == ["ap-south-1", "ap-southeast-1"]
    assert result["regions"]["ap-south-1"]["ubuntu_ami"] == "ami-ap-south-1" and result["budgets"] == ["existing"]
    assert all(name.startswith(READ_ONLY) for _, _, name in calls)


def test_preflight_names_a_low_quota_and_a_disabled_region():
    answers = preflight_answers({
        ("service-quotas", "get_service_quota"): lambda region, kw: {"Quota": {"Value": 2.0 if kw["QuotaCode"] == "L-1216C47A" else 5.0}},
        ("ec2", "describe_regions"): {"Regions": [{"RegionName": "ap-south-1", "OptInStatus": "opt-in-not-required"},
                                                  {"RegionName": "ap-southeast-1", "OptInStatus": "not-opted-in"}]},
    })  # fmt: skip
    result = preflight(factory(answers)[0], "smoke-2r")
    assert not result["ready"]
    assert result["regions"]["ap-south-1"]["problems"] == ["vCPU quota 2.0 < 4"]
    assert "region not enabled (not-opted-in)" in result["regions"]["ap-southeast-1"]["problems"]


def inventory_answers(overrides: dict | None = None) -> dict:
    empty = {
        ("ec2", "describe_instances"): {"Reservations": [{"Instances": [{"InstanceId": "i-1", "State": {"Name": "terminated"}}]}]},
        ("ec2", "describe_volumes"): {"Volumes": []},
        ("ec2", "describe_vpcs"): {"Vpcs": []},
        ("ec2", "describe_vpc_peering_connections"): {"VpcPeeringConnections": [{"VpcPeeringConnectionId": "pcx-1", "Status": {"Code": "deleted"}}]},
        ("resourcegroupstaggingapi", "get_resources"): {"ResourceTagMappingList": []},
        ("kms", "describe_key"): {"KeyMetadata": {"KeyState": "PendingDeletion"}},
        ("s3", "list_buckets"): {"Buckets": [{"Name": "someone-else"}]},
        ("iam", "list_roles"): {"Roles": [{"RoleName": "unrelated"}], "IsTruncated": False},
        ("sts", "get_caller_identity"): {"Account": "123456789012"},
        ("budgets", "describe_budgets"): {"Budgets": []},
    }  # fmt: skip
    return empty | (overrides or {})


def test_a_torn_down_run_is_clean_with_terminated_instances_and_deleted_peerings():
    kms_arn = "arn:aws:kms:ap-south-1:123456789012:key/k1"
    answers = inventory_answers({("resourcegroupstaggingapi", "get_resources"): lambda region, kw: {
        "ResourceTagMappingList": [{"ResourceARN": kms_arn}] if region == "ap-south-1" else []}})  # fmt: skip
    client, calls = factory(answers)
    result = inventory(client, "smoke1", ["ap-south-1", "ap-southeast-1"])
    assert result["clean"] and result["remaining"] == []
    assert result["scheduled"] == [f"ap-south-1 kms {kms_arn} PendingDeletion"]  # waits 7 days; not a leftover
    assert all(name.startswith(READ_ONLY) for _, _, name in calls)


def test_anything_still_there_is_named():
    answers = inventory_answers({
        ("ec2", "describe_instances"): {"Reservations": [{"Instances": [{"InstanceId": "i-2", "State": {"Name": "running"}}]}]},
        ("resourcegroupstaggingapi", "get_resources"): {"ResourceTagMappingList": [{"ResourceARN": "arn:aws:ec2:ap-south-1:1:subnet/subnet-9"}]},
        ("s3", "list_buckets"): {"Buckets": [{"Name": "mw-smoke1-inst-1-pv-abc"}]},
        ("iam", "list_roles"): {"Roles": [{"RoleName": "mw-smoke1-inst-1-node"}], "IsTruncated": False},
        ("budgets", "describe_budgets"): {"Budgets": [{"BudgetName": "medweave-smoke1"}]},
    })  # fmt: skip
    result = inventory(factory(answers)[0], "smoke1", ["ap-south-1"])
    assert not result["clean"]
    assert result["remaining"] == [
        "ap-south-1 instance i-2 running", "ap-south-1 tagged arn:aws:ec2:ap-south-1:1:subnet/subnet-9",
        "s3 bucket mw-smoke1-inst-1-pv-abc", "iam role mw-smoke1-inst-1-node", "budget medweave-smoke1",
    ]  # fmt: skip


def test_the_fake_refuses_a_write_so_the_read_only_tests_mean_something():
    client, _ = factory({})
    with pytest.raises(AssertionError, match="not a read-only call"):
        client("ec2", "ap-south-1").terminate_instances(InstanceIds=["i-1"])
