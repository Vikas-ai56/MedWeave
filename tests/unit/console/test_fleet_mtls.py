"""The fleet view against a real site agent over mutual TLS, from a hospital that is not the leader."""

import socket
from types import SimpleNamespace

import pytest

from console.fleet import ReadOnlySite, read_fleet
from coordinator.agent.client import RemoteSite
from coordinator.agent.service import SiteAgent, serve_agent
from coordinator.artifacts.regions import LocalRegionStore
from coordinator.control.fence import Fence
from coordinator.transport.tls import SiteTLS

HOSPITALS = frozenset({"inst-1", "inst-2", "inst-3", "inst-4"})
LEADER = Fence("inst-3", "g1", 2, 10)


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def test_live_agent_is_up_and_a_dead_one_is_down(tmp_path, make_certs):
    certs = make_certs(tmp_path / "certs", *(a for s in sorted(HOSPITALS) for a in ("--site", s)))
    hospital = SimpleNamespace(site_id="inst-2", address="10.0.2.10:7443")
    agent = SiteAgent(hospital, SimpleNamespace(leader=lambda: LEADER), LocalRegionStore(tmp_path / "region", "inst-2"), HOSPITALS)
    server, port = serve_agent(agent, SiteTLS.from_dir(certs, "inst-2"), "127.0.0.1:0")
    console = SiteTLS.from_dir(certs, "inst-1")
    sites = {
        "inst-2": ReadOnlySite(RemoteSite("inst-2", f"127.0.0.1:{port}", console, timeout=5.0)),
        "inst-3": ReadOnlySite(RemoteSite("inst-3", f"127.0.0.1:{free_port()}", console, timeout=5.0)),
    }
    store = SimpleNamespace(leader=lambda: LEADER, head=lambda run_id: SimpleNamespace(version=1))
    try:
        fleet = read_fleet(sites, store, "run-1")
    finally:
        server.stop(None)
    live, dead = fleet["sites"]
    assert live["site"] == "inst-2" and live["up"] is True and live["split_step"] == "10.0.2.10:7443"
    assert live["region"] == LocalRegionStore(tmp_path / "region", "inst-2").location()
    assert dead == {"site": "inst-3", "up": False, "detail": "no answer from the agent"}
    assert fleet["control"]["leader"]["holder"] == "inst-3"


def test_the_console_cannot_use_its_hospital_identity_to_train(tmp_path, make_certs):
    certs = make_certs(tmp_path / "certs", *(a for s in sorted(HOSPITALS) for a in ("--site", s)))
    wrapper = ReadOnlySite(RemoteSite("inst-2", "127.0.0.1:1", SiteTLS.from_dir(certs, "inst-1"), timeout=1.0))
    for method in ("provide", "own", "deliver_update", "reconcile"):
        with pytest.raises(AttributeError):
            getattr(wrapper, method)
