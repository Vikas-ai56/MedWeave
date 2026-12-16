"""A small cluster of real processes on this machine, with the faults a deployment would suffer.

Each region runs a Backbone worker and a regional node as separate OS processes, so a failure is a real
SIGKILL, not a flag. Every link goes through a `TcpProxy`: client to node, node to neighbour, node to its
worker. That is where distance (WAN latency), a hung link, a cut link and a slow worker are injected, with no
change to the code under test. `service_ms` is added on the node-to-worker link to stand in for a heavier model
than the 0.1 ms PathCNN, so that a node can actually be saturated on one laptop.

Faults: `kill_worker`/`start_worker`, `kill_node`/`start_node`, `freeze_worker`/`thaw_worker` (SIGSTOP: alive but
answering nothing), `slow_worker`, `hang_worker`, `slow_link`, `cut_link`.
"""

import os
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Self

import httpx

from serving.client import Credentials, InferenceClient
from serving.contract import (
    Criticality,
    RequestClass,
    ServedModel,
    ServedRelease,
    ServingManifest,
    SiteRule,
)
from serving.harness.proxy import Mode, TcpProxy
from serving.importers.sample_release import build_release
from serving.pki import create_authority, issue_device, issue_node, issue_peer

# Approximate one-way latency between the four AWS regions, milliseconds. They are rough, public-internet
# style figures used only to make the local run look like the deployment; real numbers come from EC2.
REGIONS = ("mumbai", "singapore", "tokyo", "sydney")
HOSPITAL_PC = "pc-1"
ONE_WAY_MS = {
    ("mumbai", "singapore"): 35,
    ("mumbai", "tokyo"): 65,
    ("mumbai", "sydney"): 75,
    ("singapore", "tokyo"): 35,
    ("singapore", "sydney"): 47,
    ("tokyo", "sydney"): 55,
}


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def one_way(a: str, b: str, table: dict[tuple[str, str], float]) -> float:
    if a == b:
        return 0.0
    return table.get((a, b), table.get((b, a), 0.0)) / 1000


@dataclass
class Region:
    name: str
    site: str
    worker_port: int
    node_port: int
    worker_proxy: TcpProxy
    worker: subprocess.Popen | None = None
    node: subprocess.Popen | None = None


@dataclass
class Cluster:
    folder: Path
    regions: Sequence[str] = REGIONS
    peering: bool = True
    capacity: int = 4
    max_queue: int = 32
    service_ms: float = 0.0
    wan_ms: dict[tuple[str, str], float] = field(default_factory=lambda: dict(ONE_WAY_MS))
    max_batch: int = 1
    report_interval: float = 0.25
    forward_margin: float = 0.02
    urgent_sites: Sequence[str] = ()
    members: dict[str, Region] = field(default_factory=dict, init=False)
    link_proxies: dict[tuple[str, str], TcpProxy] = field(default_factory=dict, init=False)
    client_proxies: dict[tuple[str, str], TcpProxy] = field(default_factory=dict, init=False)
    clients: list[InferenceClient] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        self.folder = Path(self.folder)
        self.sites = {name: f"inst-{index}" for index, name in enumerate(self.regions, start=1)}
        self.logs = self.folder / "logs"
        self.env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[2])}

    # ----- starting and stopping

    def start(self) -> "Cluster":
        self.logs.mkdir(parents=True, exist_ok=True)
        self.release, self.images = build_release(self.folder / "build", list(self.sites.values()), self.max_batch)
        self.authority = self.folder / "pki"
        create_authority(self.authority)
        for name in self.regions:
            issue_node(self.authority, f"node-{name}", ["127.0.0.1"])
            issue_peer(self.authority, f"node-{name}")
        for site in self.sites.values():
            issue_device(self.authority, site, HOSPITAL_PC)
        for name in self.regions:
            worker_port = free_port()
            proxy = TcpProxy(f"127.0.0.1:{worker_port}", delay=self.service_ms / 1000)
            self.members[name] = Region(name, self.sites[name], worker_port, free_port(), proxy)
        for a in self.regions:
            for b in self.regions:
                if a != b:
                    self.link_proxies[(a, b)] = TcpProxy(f"127.0.0.1:{self.members[b].node_port}", one_way(a, b, self.wan_ms))
                self.client_proxies[(a, b)] = TcpProxy(f"127.0.0.1:{self.members[b].node_port}", one_way(a, b, self.wan_ms))
        self.write_manifests()
        for name in self.regions:
            self.start_worker(name)
        for name in self.regions:
            self.start_node(name)
        time.sleep(max(1.0, 4 * self.report_interval))
        return self

    def stop(self) -> None:
        for client in self.clients:
            client.close()
        for member in self.members.values():
            for process in (member.node, member.worker):
                if process is not None and process.poll() is None:
                    process.send_signal(signal.SIGCONT)
                    process.terminate()
        for member in self.members.values():
            for process in (member.node, member.worker):
                if process is not None:
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
        for proxy in [*self.link_proxies.values(), *self.client_proxies.values(), *(m.worker_proxy for m in self.members.values())]:
            proxy.close()

    def __enter__(self) -> Self:
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()

    def write_manifests(self) -> None:
        from serving.artifacts import read_release

        manifest = read_release(self.release)
        sites = tuple(SiteRule(site_id=site, ceiling=RequestClass.URGENT) for site in self.sites.values())
        for name, member in self.members.items():
            served = ServedRelease(
                release_id=manifest.release_id,
                contract=manifest.contract,
                site_ids=tuple(self.sites.values()),
                worker_url=f"http://{member.worker_proxy.address}",
            )
            model = ServedModel(model_name="pathmnist", criticality=Criticality.CRITICAL, latest=served)
            (self.folder / f"serving-{name}.json").write_text(
                ServingManifest(version=1, models=(model,), sites=sites).model_dump_json()
            )

    # ----- processes

    def spawn(self, command: list[str], log: str) -> subprocess.Popen:
        stream = (self.logs / log).open("ab")
        return subprocess.Popen(command, env=self.env, stdout=stream, stderr=subprocess.STDOUT)

    def start_worker(self, name: str) -> None:
        member = self.members[name]
        member.worker = self.spawn(
            [sys.executable, "-m", "serving.worker", str(self.release), "--port", str(member.worker_port)], f"worker-{name}.log"
        )
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            try:
                if httpx.get(f"http://127.0.0.1:{member.worker_port}/v1/status", timeout=1).status_code == 200:
                    return
            except httpx.HTTPError:
                time.sleep(0.1)
        raise RuntimeError(f"worker {name} did not start; see {self.logs}")

    def start_node(self, name: str) -> None:
        member = self.members[name]
        node = f"node-{name}"
        command = [
            sys.executable, "-m", "serving.node", "--name", node, "--listen", f"127.0.0.1:{member.node_port}",
            "--serving-manifest", str(self.folder / f"serving-{name}.json"),
            "--authority", str(self.authority / "ca.crt"),
            "--cert", str(self.authority / "nodes" / f"{node}.crt"), "--key", str(self.authority / "nodes" / f"{node}.key"),
            "--capacity", str(self.capacity), "--max-queue", str(self.max_queue),
        ]  # fmt: skip
        if self.peering:
            for other in self.regions:
                if other != name:
                    command += ["--peer", f"node-{other}={self.link_proxies[(name, other)].address}"]
            command += [
                "--peer-cert", str(self.authority / "peers" / f"{node}.crt"), "--peer-key", str(self.authority / "peers" / f"{node}.key"),
                "--report-interval", str(self.report_interval), "--forward-margin", str(self.forward_margin),
            ]  # fmt: skip
        member.node = self.spawn(command, f"node-{name}.log")
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            if "listening" in (self.logs / f"node-{name}.log").read_text(errors="ignore").split(f"node {node}")[-1]:
                return
            time.sleep(0.05)
        raise RuntimeError(f"node {name} did not start; see {self.logs}")

    # ----- faults

    def kill_worker(self, name: str) -> None:
        self.stop_process(self.members[name].worker, signal.SIGKILL)

    def kill_node(self, name: str) -> None:
        self.stop_process(self.members[name].node, signal.SIGKILL)

    def freeze_worker(self, name: str) -> None:
        self.signal(self.members[name].worker, signal.SIGSTOP)

    def thaw_worker(self, name: str) -> None:
        self.signal(self.members[name].worker, signal.SIGCONT)

    def slow_worker(self, name: str, milliseconds: float) -> None:
        self.members[name].worker_proxy.set(delay=milliseconds / 1000, mode=Mode.PASS)

    def hang_worker(self, name: str) -> None:
        self.members[name].worker_proxy.set(mode=Mode.HANG)

    def heal_worker(self, name: str) -> None:
        self.members[name].worker_proxy.set(delay=self.service_ms / 1000, mode=Mode.PASS)

    def slow_link(self, a: str, b: str, milliseconds: float) -> None:
        for proxy in (self.link_proxies.get((a, b)), self.link_proxies.get((b, a))):
            if proxy is not None:
                proxy.set(delay=milliseconds / 1000)

    def cut_link(self, a: str, b: str, cut: bool = True) -> None:
        for proxy in (self.link_proxies.get((a, b)), self.link_proxies.get((b, a))):
            if proxy is not None:
                proxy.set(mode=Mode.DOWN if cut else Mode.PASS)

    @staticmethod
    def stop_process(process: subprocess.Popen | None, sig: int) -> None:
        if process is not None and process.poll() is None:
            process.send_signal(signal.SIGCONT)
            process.send_signal(sig)
            process.wait(timeout=10)

    @staticmethod
    def signal(process: subprocess.Popen | None, sig: int) -> None:
        if process is not None and process.poll() is None:
            process.send_signal(sig)

    # ----- clients

    def order_for(self, region: str) -> list[str]:
        """The hospital's own region first, then the others nearest first."""
        others = sorted((other for other in self.regions if other != region), key=lambda other: one_way(region, other, self.wan_ms))
        return [region, *others]

    def client(self, region: str, order: Sequence[str] | None = None) -> InferenceClient:
        site = self.sites[region]
        nodes = [self.client_proxies[(region, target)].address for target in (order or self.order_for(region))]
        certificate = self.authority / "devices" / site
        client = InferenceClient(
            release_folder=self.release,
            site_id=site,
            head="tile",
            tail="tissue-class",
            nodes=nodes,
            credentials=Credentials(self.authority / "ca.crt", certificate / f"{HOSPITAL_PC}.crt", certificate / f"{HOSPITAL_PC}.key"),
        )
        self.clients.append(client)
        return client
