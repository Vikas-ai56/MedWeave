"""C2 five-voter harness: member layout, bounded startup with cleanup, and (opt-in) the live failover.

Offline tests replace etcd with a small script, so startup failure and timeout run without etcd. The live
test needs the C1 inputs:

    MEDWEAVE_ETCD_BIN=<etcd> MEDWEAVE_ETCD_STUBS=.medweave_local/c1/stubs/py pytest tests/unit/experiments/test_etcd_cluster.py
"""

import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from experiments.distributed.etcd_cluster.cluster import (
    VOTERS,
    Cluster,
    Tuning,
    five_voter_cluster,
)

# The real interpreter: a venv's python.exe on Windows is a launcher whose child would outlive a kill.
PYTHON = getattr(sys, "_base_executable", sys.executable)
FAKE_ETCD = """import sys, time
args = sys.argv[2:]
if args[args.index("--name") + 1] == sys.argv[1]:
    sys.exit(3)
time.sleep(120)  # never serves /health
"""


@pytest.fixture
def fake_etcd(tmp_path):
    script = tmp_path / "fake_etcd.py"
    script.write_text(FAKE_ETCD)
    return lambda fail="": [PYTHON, str(script), fail or "none"]


def test_five_voters_get_distinct_names_ports_and_data_dirs_with_one_tuning(tmp_path):
    cluster = Cluster(["etcd"], tmp_path / "root", tuning=Tuning(heartbeat_ms=100, election_ms=1000))
    voters = list(cluster.voters.values())
    assert [v.name for v in voters] == list(VOTERS)
    ports = [p for v in voters for p in (v.client_port, v.peer_port)]
    assert len(set(ports)) == 10 and len({v.data_dir for v in voters}) == 5

    args = {name: cluster.args(name) for name in VOTERS}
    tuning = {tuple(a[a.index("--heartbeat-interval") :][:4]) for a in args.values()}
    assert tuning == {("--heartbeat-interval", "100", "--election-timeout", "1000")}
    cluster_flags = {(a[a.index("--initial-cluster") + 1], a[a.index("--initial-cluster-token") + 1]) for a in args.values()}
    assert len(cluster_flags) == 1  # every member is told the same five peers and token
    assert all(f"{v.name}={v.peer_url}" in next(iter(cluster_flags))[0] for v in voters)
    assert cluster.args("hospital-c") == args["hospital-c"]  # a restart reuses the original data dir


@pytest.fixture
def clusters(monkeypatch) -> list[Cluster]:
    """Every Cluster built during the test, so cleanup can be checked after `five_voter_cluster` raised."""
    built: list[Cluster] = []
    original = Cluster.__init__

    def tracking(self, *args, **kwargs):
        original(self, *args, **kwargs)
        built.append(self)

    monkeypatch.setattr(Cluster, "__init__", tracking)
    return built


@pytest.fixture
def parent(tmp_path):
    (tmp_path / "parent" / "unrelated").mkdir(parents=True)
    return tmp_path / "parent"


@pytest.fixture
def bystander():
    process = subprocess.Popen([PYTHON, "-c", "import time; time.sleep(60)"])
    yield process
    process.kill()
    process.wait()


def assert_cleaned(clusters: list[Cluster], parent: Path, bystander: subprocess.Popen, spawned: int):
    (cluster,) = clusters
    assert len(cluster.spawned) == spawned and all(p.poll() is not None for p in cluster.spawned)
    assert cluster.cleanup == {"processes": spawned, "still_running": [], "root_removed": True}
    assert [p.name for p in parent.iterdir()] == ["unrelated"]  # only the harness root was removed
    assert bystander.poll() is None  # a process the harness did not start is left alone


def test_a_voter_failing_during_startup_stops_the_others_and_removes_only_the_harness_root(fake_etcd, clusters, parent, bystander):
    body_ran = False
    with (
        pytest.raises(RuntimeError, match="hospital-c exited with 3 during startup"),
        five_voter_cluster(fake_etcd("hospital-c"), parent, startup_timeout=10.0, stop_timeout=5.0),
    ):
        body_ran = True
    assert not body_ran
    assert_cleaned(clusters, parent, bystander, spawned=5)


def test_startup_is_bounded_and_cleans_up_on_timeout(fake_etcd, clusters, parent, bystander):
    started = time.monotonic()
    with (
        pytest.raises(TimeoutError, match="not healthy after 1.0 s"),
        five_voter_cluster(fake_etcd(), parent, startup_timeout=1.0, stop_timeout=5.0),
    ):
        pass
    assert time.monotonic() - started < 15
    assert_cleaned(clusters, parent, bystander, spawned=5)


@pytest.mark.skipif(
    not (os.environ.get("MEDWEAVE_ETCD_BIN") and os.environ.get("MEDWEAVE_ETCD_STUBS")),
    reason="needs MEDWEAVE_ETCD_BIN (etcd 3.6) and MEDWEAVE_ETCD_STUBS (protos.py output)",
)
def test_live_leader_change_with_two_voters_down_and_recovery(tmp_path):
    from experiments.distributed.etcd_cluster.__main__ import run

    result = run(Path(os.environ["MEDWEAVE_ETCD_BIN"]), Path(os.environ["MEDWEAVE_ETCD_STUBS"]), parent=tmp_path)
    scenario = result["scenario"]
    assert [name for name, ok in scenario["checks"].items() if not ok] == []
    assert scenario["during"]["leader"] not in scenario["stopped"]
    assert result["cleanup_complete"] and list(tmp_path.iterdir()) == []
