"""T5.5 readiness: the cross-host path on one machine, every host its own directory and loopback address.

Five TLS etcd voters (four hospitals and the witness), four site processes (`coordinator.agent.site_main`)
and the coordinator on the leader's host (`coordinator.agent.coordinator_main`). No T5.3 bridge, no
shared artifact directory, no plaintext etcd. Needs MEDWEAVE_ETCD_BIN.
"""

import json
import os
import uuid

import pytest

from experiments.distributed.cross_host.launcher import SITES, run

pytestmark = pytest.mark.skipif(not os.environ.get("MEDWEAVE_ETCD_BIN"), reason="needs MEDWEAVE_ETCD_BIN (an etcd 3.6 server binary)")
BUDGET = 2


@pytest.fixture(scope="module")
def certs(tmp_path_factory, make_certs):
    return make_certs(tmp_path_factory.mktemp("certs"), *(a for s in SITES for a in ("--site", s)))


def test_one_round_crosses_hosts_through_agents_and_tls_etcd_and_each_host_reads_only_its_own_files(tmp_path, provisioned_data_dir, certs):
    deployment = {"run_id": "cross-host-1", "namespace": f"t55-{uuid.uuid4().hex[:8]}", "budget": BUDGET}
    evidence = run(tmp_path, certs, provisioned_data_dir, os.environ["MEDWEAVE_ETCD_BIN"], deployment)
    print("T5.5 cross-host:", json.dumps({k: evidence[k] for k in ("outcome", "published", "matches", "refusals", "witness")}, default=str))

    assert evidence["outcome"]["state"] == "published" and evidence["outcome"]["excluded"] == []
    assert evidence["published"]["sha256_ok"] and len(evidence["published"]["verified_regions"]) >= 3
    assert evidence["matches"] == {"backbone": True, "private": True, "cursors": True, "layers": True}
    assert evidence["settled"] == {s: {f"cross-host-1/r1-{s}/1": "promoted"} for s in SITES}
    assert len(set(evidence["processes"].values())) == 5

    isolation = evidence["isolation"]
    for site, entry in isolation["sites"].items():
        assert entry["outside_own_host"] == [], site
        assert any(path.endswith(f"/{site}.npz") for path in entry["opened"])  # it trained on its own shard
        assert not [p for p in entry["opened"] if "/data/" in p and not p.endswith((f"/{site}.npz", "/manifest.json"))]
    assert isolation["coordinator"]["outside_own_host"] == []
    assert not [p for p in isolation["coordinator"]["opened"] if "/data/" in p or "/state/" in p]
    assert isolation["private_in_regions"] == []

    witness = evidence["witness"]
    assert {f.split("/")[0] for f in witness["files"]} == {"etcd", "etcd-data", "etcd.log"}  # no certs/, data/, state/, region/
    assert [f for f in witness["files"] if f.startswith("etcd/")] == ["etcd/ca.crt", "etcd/members/witness-w.crt", "etcd/members/witness-w.key"]
    assert witness["largest_value_bytes"] < 16_384  # control records only: no tensor payload in the keyspace
    assert all(verdict.startswith("refused") for verdict in evidence["refusals"].values()), evidence["refusals"]
