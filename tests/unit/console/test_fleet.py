"""The fleet view: probing hospitals, reading the control store, and the read-only guarantee."""

from types import SimpleNamespace

from console.fleet import ReadOnlySite, read_control, read_fleet
from coordinator.agent.client import RemoteSite
from coordinator.control.fence import Fence
from coordinator.session.hospital import SiteLost

LEADER = Fence("inst-1", "g1", 3, 40)


class Site:
    def __init__(self, region: str = "agent://inst-1", pid: int = 11, lost: bool = False) -> None:
        self._region, self._pid, self._lost = region, pid, lost

    def clock(self):
        if self._lost:
            raise SiteLost("x")
        return 1.0, self._pid, "perf"

    def describe(self):
        return {"site": "x", "split_step": "10.0.0.1:7443", "region": self._region, "pid": self._pid}


class Store:
    def __init__(self, leader=LEADER, version=2, fail: Exception | None = None) -> None:
        self._leader, self._version, self._fail = leader, version, fail

    def leader(self):
        if self._fail:
            raise self._fail
        return self._leader

    def head(self, run_id):
        return SimpleNamespace(version=self._version)


def test_fleet_reports_each_site_and_the_control_store():
    fleet = read_fleet({"inst-2": Site(pid=22), "inst-1": Site()}, Store(), "run-1")
    assert [s["site"] for s in fleet["sites"]] == ["inst-1", "inst-2"]
    assert all(s["up"] and s["rtt_ms"] >= 0 for s in fleet["sites"])
    assert fleet["sites"][1]["pid"] == 22
    assert fleet["control"] == {"reachable": True, "leader": {"holder": "inst-1", "epoch": 3, "generation": "g1"}, "version": 2}


def test_a_lost_site_is_down_and_does_not_hide_the_others():
    fleet = read_fleet({"inst-1": Site(), "inst-2": Site(lost=True)}, Store(), "run-1")
    by_site = {s["site"]: s for s in fleet["sites"]}
    assert by_site["inst-1"]["up"] is True
    assert by_site["inst-2"] == {"site": "inst-2", "up": False, "detail": "no answer from the agent"}


def test_control_store_failure_is_reported_not_raised():
    assert read_control(Store(fail=RuntimeError("no quorum")), "run-1") == {"reachable": False, "detail": "RuntimeError"}


def test_no_leader_and_no_version_are_none():
    assert read_control(Store(leader=None, version=None), "run-1") == {"reachable": True, "leader": None, "version": None}


def test_read_only_site_exposes_only_status_calls():
    exposed = {name for name in dir(ReadOnlySite) if not name.startswith("_")}
    assert exposed == {"describe", "clock"}
    leader_only = {"provide", "own", "deliver_update", "reconcile", "staged_digest"}
    assert leader_only <= {name for name in dir(RemoteSite) if not name.startswith("_")}
    assert not leader_only & exposed
