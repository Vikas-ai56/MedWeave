"""A read-only view of the deployment: each hospital's agent and the control store's leader.

The console runs on one hospital's host and so holds that hospital's certificate. `ReadOnlySite` is what
keeps it from using that identity for anything but looking: it exposes the agent's status calls and none
of the leader-only training or region-write calls.
"""

import time
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Protocol

from coordinator.agent.client import AgentRefused, RemoteSite
from coordinator.agent.deployment import Deployment, Host
from coordinator.control.etcd_store import EtcdControlStore
from coordinator.control.etcd_tls import EtcdTLS
from coordinator.session.hospital import SiteLost
from coordinator.transport.tls import SiteTLS

PROBE_TIMEOUT = 5.0


class StatusSite(Protocol):
    def describe(self) -> dict[str, Any]: ...
    def clock(self) -> tuple[float, int, str]: ...


class ReadOnlySite:
    def __init__(self, site: RemoteSite) -> None:
        self._site = site

    def describe(self) -> dict[str, Any]:
        return self._site.describe()

    def clock(self) -> tuple[float, int, str]:
        return self._site.clock()


def probe_site(site_id: str, site: StatusSite) -> dict[str, Any]:
    try:
        started = time.perf_counter()
        _, pid, _ = site.clock()
        rtt_ms = (time.perf_counter() - started) * 1000
        described = site.describe()
    except SiteLost:
        return {"site": site_id, "up": False, "detail": "no answer from the agent"}
    except AgentRefused as refused:
        return {"site": site_id, "up": False, "detail": str(refused)}
    return {"site": site_id, "up": True, "rtt_ms": round(rtt_ms, 1), "pid": pid,
            "region": described["region"], "split_step": described["split_step"]}  # fmt: skip


def read_control(store: Any, run_id: str) -> dict[str, Any]:
    try:
        leader = store.leader()
        head = store.head(run_id)
    except Exception as error:  # noqa: BLE001  grpc and control errors alike mean "the control plane did not answer"
        return {"reachable": False, "detail": type(error).__name__}
    return {
        "reachable": True,
        "leader": None if leader is None else {"holder": leader.holder_id, "epoch": leader.epoch, "generation": leader.generation},
        "version": None if head is None else head.version,
    }  # fmt: skip


def read_fleet(sites: Mapping[str, StatusSite], store: Any, run_id: str) -> dict[str, Any]:
    with ThreadPoolExecutor(max_workers=max(len(sites), 1)) as pool:
        probes = list(pool.map(lambda item: probe_site(*item), sorted(sites.items())))
    return {"run_id": run_id, "sites": probes, "control": read_control(store, run_id), "checked_at": time.time()}


class Connection:
    """The console's channels: one read-only agent channel per hospital and its own etcd client."""

    def __init__(self, deployment: Deployment, host: Host) -> None:
        tls = SiteTLS.from_dir(host.path("certs"), host.site)
        etcd_tls = EtcdTLS.from_dir(host.path("etcd"), host.site, host.etcd_server_name)
        self.run_id = deployment.run_id
        self.sites = {h: ReadOnlySite(RemoteSite(h, deployment.agents[h], tls, timeout=PROBE_TIMEOUT)) for h in deployment.hospitals}
        self.store = EtcdControlStore(host.etcd_endpoint, deployment.namespace, deployment.hospitals, tls=etcd_tls, timeout=PROBE_TIMEOUT)

    def read(self) -> dict[str, Any]:
        return read_fleet(self.sites, self.store, self.run_id)
