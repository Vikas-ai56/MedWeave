import json

from observatory.cloud import CloudView, parse_host, parse_record, scrub, sections

MEMBERS = {"members": [{"ID": "11", "name": "hospital-a"}, {"ID": "33", "name": "hospital-c"}, {"ID": "55", "name": "witness-w"}]}
GATEWAY_STATUS = {"header": {"member_id": "11", "raft_term": "8"}, "version": "3.6.17", "leader": "33", "raftIndex": "68", "raftTerm": "8"}


def host_output(status: object, members: object = MEMBERS) -> str:
    return "\n".join(
        [
            "---UNITS",
            "medweave-etcd=active",
            "medweave-site-agent=active",
            "medweave-control-plane=",
            "---STATUS",
            json.dumps(status),
            "---MEMBERS",
            json.dumps(members),
        ]
    )


def test_sections_split_on_markers_only():
    assert sections("noise\n---A\nx\n---B\ny\nz") == {"A": "x", "B": "y\nz"}


def test_gateway_status_names_member_and_leader():
    parsed = parse_host(host_output(GATEWAY_STATUS))
    assert parsed["units"] == {"etcd": "active", "site-agent": "active", "control-plane": "inactive"}
    assert parsed["etcd"] == {
        "answering": True,
        "member": "hospital-a",
        "leader": "hospital-c",
        "raft_term": 8,
        "raft_index": 68,
        "version": "3.6.17",
        "members": 3,
    }


def test_etcdctl_numeric_ids_match_the_same_members():
    status = [{"Status": {"header": {"member_id": 11}, "leader": 33, "raftTerm": 8, "raftIndex": 68, "version": "3.6.17"}}]
    members = {"members": [{"ID": 11, "name": "hospital-a"}, {"ID": 33, "name": "hospital-c"}]}
    etcd = parse_host(host_output(status, members))["etcd"]
    assert (etcd["member"], etcd["leader"]) == ("hospital-a", "hospital-c")


def test_silent_etcd_is_reported_as_not_answering():
    output = "---UNITS\nmedweave-etcd=failed\n---STATUS\n\n---MEMBERS\n"
    assert parse_host(output) == {"units": {"etcd": "failed"}, "etcd": {"answering": False}}


def test_record_reports_epoch_lease_and_newest_version_per_run():
    output = """---KEYS
/medweave/ns1/epoch
/medweave/ns1/leader
/medweave/ns1/runs/r-01/versions/000000000000
/medweave/ns1/runs/r-01/versions/000000000002
/medweave/ns1/runs/r-01/versions/000000000001
---EPOCH
/medweave/ns1/epoch 3
---LEADER
/medweave/ns1/leader {"holder_id": "inst-3", "epoch": 3}"""
    assert parse_record(output) == {
        "namespaces": [{"namespace": "ns1", "epoch": "3", "coordinator": "inst-3", "runs": [{"run": "r-01", "latest_version": 2}]}]
    }


def test_disabled_view_says_so_without_polling():
    assert CloudView().snapshot() == {"enabled": False}


def test_scrub_drops_account_instance_and_address():
    raw = "AccessDenied: arn:aws:iam::123456789012:user/x on i-0123456789abcdef0 at 10.20.3.4"
    assert scrub(raw) == "AccessDenied: arn:aws:iam::…:user/x on … at …"
