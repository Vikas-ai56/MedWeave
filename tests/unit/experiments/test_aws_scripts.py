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


ZONES = {"ap-south-1": [("aps1-az1", "ap-south-1a"), ("aps1-az2", "ap-south-1b"), ("aps1-az3", "ap-south-1c")],
         "ap-southeast-1": [("apse1-az1", "ap-southeast-1a"), ("apse1-az2", "ap-southeast-1b")]}
QUOTAS = {"L-1216C47A": 32.0, "L-F678F1CE": 5.0, "L-A4707A72": 5.0}


def preflight_answers(overrides: dict | None = None) -> dict:
    answers = {
        ("sts", "get_caller_identity"): {"Account": "123456789012"},
        ("ec2", "describe_regions"): {"Regions": [{"RegionName": r, "OptInStatus": "opt-in-not-required"} for r in ZONES]},
        ("ec2", "describe_availability_zones"): lambda region, kw: {"AvailabilityZones": [
            {"ZoneId": zid, "ZoneName": name, "ZoneType": "availability-zone"} for zid, name in ZONES[region]]},
        # c7i.xlarge offered in the second and third zone of Mumbai only (by zone id), every zone in Singapore
        ("ec2", "describe_instance_type_offerings"): lambda region, kw: {"InstanceTypeOfferings": [
            {"Location": zid} for zid, _ in ZONES[region] if region != "ap-south-1" or zid != "aps1-az1"]},
        ("ssm", "get_parameter"): lambda region, kw: {"Parameter": {"Value": f"ami-{region}"}},
        ("ec2", "describe_images"): lambda region, kw: {"Images": [{
            "ImageId": kw["ImageIds"][0], "OwnerId": "099720109477", "Architecture": "x86_64", "State": "available",
            "RootDeviceType": "ebs", "Name": "ubuntu/images/hvm-ssd-gp3/ubuntu-noble-24.04-amd64-server-20261120", "CreationDate": "2026-11-20"}]},
        ("ec2", "describe_instances"): lambda region, kw: {"Reservations": [{"Instances": [
            {"InstanceType": "m7i.2xlarge"}, {"InstanceType": "m7i.2xlarge", "InstanceLifecycle": "spot"}, {"InstanceType": "g5.xlarge"}]}]},
        ("ec2", "describe_instance_types"): lambda region, kw: {"InstanceTypes": [
            {"InstanceType": t, "VCpuInfo": {"DefaultVCpus": 8}} for t in kw["InstanceTypes"]]},
        ("ec2", "describe_vpcs"): {"Vpcs": [{"VpcId": "vpc-default"}]},
        ("ec2", "describe_internet_gateways"): {"InternetGateways": [{"InternetGatewayId": "igw-default"}]},
        ("service-quotas", "get_service_quota"): lambda region, kw: {"Quota": {"Value": QUOTAS[kw["QuotaCode"]]}},
    }  # fmt: skip
    return answers | (overrides or {})


def test_preflight_pins_a_zone_offering_the_type_and_a_verified_ami_and_measures_headroom():
    client, calls = factory(preflight_answers())
    result = preflight(client, "smoke-2r")
    assert result["ready"] and result["account"] == "********9012"  # the account id is masked
    mumbai = result["sites"]["a"]
    assert mumbai["zone"] == {"status": "ok", "zone_id": "aps1-az2", "zone_name": "ap-south-1b", "offered_zone_ids": ["aps1-az2", "aps1-az3"]}
    assert mumbai["ami"]["ami_id"] == "ami-ap-south-1" and mumbai["ami"]["owner"] == "099720109477"
    assert mumbai["vcpu"] == {"status": "ok", "quota": 32.0, "used": 8, "headroom": 24.0, "needed": 4}  # spot and G excluded
    assert mumbai["network"]["vpc_headroom"] == 4.0 and mumbai["network"]["igw_headroom"] == 4.0
    assert result["pins"] == {"availability_zone_ids": {"a": "aps1-az2", "b": "apse1-az1"},
                              "ami_ids": {"a": "ami-ap-south-1", "b": "ami-ap-southeast-1"}}  # fmt: skip
    assert all(name.startswith(READ_ONLY) for _, _, name in calls)


def test_too_little_headroom_or_a_foreign_image_is_a_problem():
    answers = preflight_answers({
        ("service-quotas", "get_service_quota"): lambda region, kw: {"Quota": {"Value": {"L-1216C47A": 10.0, "L-F678F1CE": 1.0, "L-A4707A72": 5.0}[kw["QuotaCode"]]}},
        ("ec2", "describe_images"): lambda region, kw: {"Images": [{"ImageId": kw["ImageIds"][0], "OwnerId": "111111111111", "Architecture": "x86_64",
                                                                     "State": "available", "RootDeviceType": "ebs"}]},
    })  # fmt: skip
    result = preflight(factory(answers)[0], "smoke-2r")
    site = result["sites"]["a"]
    assert not result["ready"]
    assert site["vcpu"]["status"] == "problem" and site["vcpu"]["headroom"] == 2.0  # 10 - 8 < 4
    assert site["network"]["status"] == "problem" and site["network"]["vpc_headroom"] == 0.0
    assert site["ami"]["status"] == "problem" and "a" not in result["pins"]["ami_ids"]  # an unverified image is never pinned


def test_what_the_profile_cannot_read_is_unknown_not_passed():
    def denied(region, kw):
        raise PermissionError("AccessDenied: servicequotas:GetServiceQuota")

    result = preflight(factory(preflight_answers({("service-quotas", "get_service_quota"): denied}))[0], "smoke-2r")
    assert not result["ready"]
    assert result["sites"]["a"]["vcpu"] == {"status": "unknown", "reason": "PermissionError: AccessDenied: servicequotas:GetServiceQuota"}
    assert "a.vcpu: PermissionError: AccessDenied: servicequotas:GetServiceQuota" in result["unknown"]
    assert result["pins"]["availability_zone_ids"] == {"a": "aps1-az2", "b": "apse1-az1"}  # what could be checked still is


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
        ("iam", "list_instance_profiles"): {"InstanceProfiles": [], "IsTruncated": False},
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
    assert result["errors"] == []


def test_the_fake_refuses_a_write_so_the_read_only_tests_mean_something():
    client, _ = factory({})
    with pytest.raises(AssertionError, match="not a read-only call"):
        client("ec2", "ap-south-1").terminate_instances(InstanceIds=["i-1"])


def paged(pages: list[dict], token: str = "NextToken", request_token: str | None = None):
    """A fake call that serves `pages` in order, each but the last carrying a continuation token."""
    request_token = request_token or token

    def call(region, kwargs):
        index = int(kwargs.get(request_token, "0"))
        page = dict(pages[index])
        if index + 1 < len(pages):
            page[token] = str(index + 1)
        return page

    return call


def test_a_leftover_on_a_later_page_is_still_found():
    """Every list the inventory reads continues past its first page: a truncated page is not an empty run."""
    answers = inventory_answers({
        ("ec2", "describe_instances"): paged([{"Reservations": []}, {"Reservations": [{"Instances": [{"InstanceId": "i-9", "State": {"Name": "stopped"}}]}]}]),
        ("ec2", "describe_volumes"): paged([{"Volumes": []}, {"Volumes": [{"VolumeId": "vol-9"}]}]),
        ("ec2", "describe_vpcs"): paged([{"Vpcs": []}, {"Vpcs": [{"VpcId": "vpc-9"}]}]),
        ("ec2", "describe_vpc_peering_connections"): paged([{"VpcPeeringConnections": []},
                                                            {"VpcPeeringConnections": [{"VpcPeeringConnectionId": "pcx-9", "Status": {"Code": "active"}}]}]),
        ("resourcegroupstaggingapi", "get_resources"): paged([{"ResourceTagMappingList": []},
                                                              {"ResourceTagMappingList": [{"ResourceARN": "arn:aws:ec2:ap-south-1:1:subnet/subnet-9"}]}], "PaginationToken"),
        ("s3", "list_buckets"): paged([{"Buckets": []}, {"Buckets": [{"Name": "mw-smoke1-inst-1-sh-9"}]}], "ContinuationToken"),
        ("iam", "list_roles"): paged([{"Roles": []}, {"Roles": [{"RoleName": "mw-smoke1-inst-1-node"}]}], "Marker"),
        ("iam", "list_instance_profiles"): paged([{"InstanceProfiles": []}, {"InstanceProfiles": [{"InstanceProfileName": "mw-smoke1-inst-1-node"}]}], "Marker"),
        ("budgets", "describe_budgets"): paged([{"Budgets": []}, {"Budgets": [{"BudgetName": "medweave-smoke1"}]}]),
    })  # fmt: skip
    result = inventory(factory(answers)[0], "smoke1", ["ap-south-1"])
    assert sorted(result["remaining"]) == sorted([
        "ap-south-1 instance i-9 stopped", "ap-south-1 volume vol-9", "ap-south-1 vpc vpc-9", "ap-south-1 peering pcx-9 active",
        "ap-south-1 tagged arn:aws:ec2:ap-south-1:1:subnet/subnet-9", "s3 bucket mw-smoke1-inst-1-sh-9",
        "iam role mw-smoke1-inst-1-node", "iam instance profile mw-smoke1-inst-1-node", "budget medweave-smoke1",
    ]) and not result["clean"]  # fmt: skip


def test_a_check_that_cannot_answer_is_never_clean():
    def denied(region, kwargs):
        raise PermissionError("AccessDenied: ec2:DescribeVolumes")

    result = inventory(factory(inventory_answers({("ec2", "describe_volumes"): denied}))[0], "smoke1", ["ap-south-1"])
    assert result["remaining"] == [] and not result["clean"]
    assert result["errors"] == ["ap-south-1: PermissionError: AccessDenied: ec2:DescribeVolumes"]
