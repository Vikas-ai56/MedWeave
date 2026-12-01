"""T5.3/T5.4: four hospitals in four OS processes plus a coordinator process, against a live five-voter cluster.

The launcher (`experiments.distributed.four_process`) starts every process; these tests run its two
scenarios and check the evidence it collects. The overlap job runs once per model preset (T5.4), each its own
job: own processes, own etcd namespace, its preset pinned only in the coordinator's manifest. Reproduce
outside pytest with `python -m experiments.distributed.four_process --data-dir <d> --certs <c> --out <o>
[--adapter v1|v2]`. Needs MEDWEAVE_ETCD_BIN.
"""

import json
import os

import pytest

from experiments.distributed.four_process.common import HOSPITALS, PRESETS
from experiments.distributed.four_process.harness import Launch, kill_run, overlap_run

pytestmark = pytest.mark.skipif(not os.environ.get("MEDWEAVE_ETCD_BIN"), reason="needs MEDWEAVE_ETCD_BIN (an etcd 3.6 server binary)")

BUDGET = 4
RING = {"inst-1": "inst-2", "inst-2": "inst-3", "inst-3": "inst-4", "inst-4": "inst-1"}


@pytest.fixture(scope="module")
def certs(tmp_path_factory, make_certs):
    return make_certs(tmp_path_factory.mktemp("certs"), *(arg for site in HOSPITALS for arg in ("--site", site)))


@pytest.fixture
def launch(request, tmp_path, provisioned_data_dir, certs, etcd_cluster, etcd_namespace):
    adapter = PRESETS[getattr(request, "param", "v1")]
    assert len(etcd_cluster.running()) == 5
    endpoints = [voter.endpoint for voter in etcd_cluster.voters.values()]
    with Launch(tmp_path / "run", provisioned_data_dir, certs, endpoints, etcd_namespace(HOSPITALS).namespace, adapter=adapter) as running:
        yield running


@pytest.mark.parametrize("launch", ["v1", "v2"], indirect=True)
def test_four_hospital_processes_overlap_and_match_the_same_work_reference(launch, etcd_cluster):
    evidence = overlap_run(launch, BUDGET, {name: p.pid for name, p in etcd_cluster.processes.items()})
    (launch.root / "evidence.json").write_text(json.dumps(evidence, indent=2, default=str))
    layout, timeline = evidence["layout"], evidence["timeline"]

    pids = [layout["launcher_pid"], layout["coordinator_pid"], *layout["hospitals"].values(), *layout["etcd_voters"].values()]
    assert len(set(pids)) == len(pids) == 11  # launcher, coordinator, four hospitals, five voters: all distinct
    for phase in ("before", "after"):
        calibration = evidence["calibration"][phase]
        assert all(c["within_bound"] for c in calibration.values()), calibration  # one clock basis across the processes
    for site, entry in timeline["hospitals"].items():
        assert entry["pids"] == [layout["hospitals"][site]]  # its events came from its own process only
        assert entry["provider_contribution"] == [f"four-process-1/r1-{owner}/1" for owner, provider in RING.items() if provider == site]
        assert entry["provider_steps_ms"][2] == 2 * BUDGET
        assert entry["owner_lease"] != entry["provider_lease"][0]  # two roles, two leases
    assert timeline["latest_start_ms"] < timeline["earliest_finish_ms"] and timeline["all_four_overlap_ms"] > 0
    assert len({entry["owner_lease"] for entry in timeline["hospitals"].values()}) == 4

    outcome = evidence["outcome"]
    assert (outcome["state"], outcome["closure"], outcome["version"], outcome["excluded"]) == ("published", "complete", 1, [])
    assert evidence["committed"]["head"] == 1 and len(evidence["committed"]["consumed"]) == 4
    assert evidence["matches"] == {"backbone": True, "private": True, "cursors": True, "adapter": True, "layers": True}
    adapter, layers = evidence["committed"]["adapter"], evidence["committed"]["layers"]
    assert (adapter["id"], adapter["version"]) == launch.adapter.key
    expected_convs = {"path_cnn_v1-group": (2, 1), "path_cnn_v2-group": (4, 2)}[launch.adapter.adapter_id]  # Backbone, Head
    assert all((len(layers["backbone"]), len(private["head"])) == expected_convs for private in layers["private"].values())
    print("T5.4 preset:", json.dumps(adapter), "T5.3 overlap:", json.dumps({"layout": layout, "calibration": evidence["calibration"], "timeline": timeline}, default=str))


def test_a_successor_publishes_the_frozen_cohort_once_after_the_coordinator_dies_before_publication(launch):
    evidence = kill_run(launch, BUDGET)
    (launch.root / "evidence.json").write_text(json.dumps(evidence, indent=2, default=str))

    frozen = evidence["frozen_by_old_leader"]
    cohort = [f"four-process-1/r1-{owner}/1" for owner in ("inst-1", "inst-2", "inst-3")]
    assert (frozen["closure"], frozen["frozen"], frozen["parent_version"]) == ("deadline", cohort, 0)
    assert evidence["nothing_published_before_recovery"]
    assert evidence["successor_fence"]["holder_id"] == "inst-1" and evidence["successor_fence"]["epoch"] > evidence["old_fence_epoch"]
    assert evidence["recovered_window"] == frozen  # exactly what the dead leader froze, read back from etcd
    assert evidence["outcome"] == {"state": "published", "closure": "deadline", "version": 1, "included": cohort, "excluded": ["inst-4"]}

    assert evidence["late"]["verdict"] == "late" and evidence["late"]["store_unchanged"]
    assert evidence["replay"] == {"recovered_state": "published", "same_version": True, "republish": "already", "store_unchanged": True}
    assert evidence["versions"] == [0, 1]  # one version, once
    assert evidence["committed"]["consumed"] == cohort
    assert evidence["committed"]["cursors"] == {"inst-1": BUDGET, "inst-2": BUDGET, "inst-3": BUDGET, "inst-4": 0}  # one advance each
    assert evidence["settled"]["inst-4"] == {"four-process-1/r1-inst-4/1": "discarded"}
    assert evidence["matches"] == {
        "backbone": True, "private": {o: True for o in ("inst-1", "inst-2", "inst-3")}, "excluded_private_none": True, "cursors": True,
    }  # fmt: skip
    print("T5.3 recovery:", json.dumps({k: evidence[k] for k in ("killed_pid", "successor_fence", "leader_lapse_s", "outcome", "late", "replay", "versions")}, default=str))
