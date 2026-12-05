"""Five etcd voters as native loopback processes: hospitals A–D and the witness W.

Every voter has its own member name, client and peer port, data directory and log, and the same
heartbeat and election settings. The harness owns one temporary root and the processes it started;
cleanup touches only those, through the process handles it holds (never by process name), including
after a partial startup failure. A stopped voter keeps its data directory and stays a member, so
`start` brings it back on its original data.
"""

import contextlib
import secrets
import shutil
import subprocess
import tempfile
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

from experiments.distributed.etcd_cluster import snapshot
from experiments.distributed.etcd_probe.server import free_port, get_json

VOTERS = ("hospital-a", "hospital-b", "hospital-c", "hospital-d", "witness-w")


@dataclass(frozen=True)
class Tuning:
    """Local test values (etcd's defaults). WAN values come from the regional measurements (P5)."""

    heartbeat_ms: int = 100
    election_ms: int = 1000

    def args(self) -> list[str]:
        return ["--heartbeat-interval", str(self.heartbeat_ms), "--election-timeout", str(self.election_ms)]


LOCAL_TEST_TUNING = Tuning()


@dataclass(frozen=True)
class Voter:
    name: str
    client_port: int
    peer_port: int
    data_dir: Path
    log: Path

    @property
    def endpoint(self) -> str:
        return f"127.0.0.1:{self.client_port}"

    @property
    def client_url(self) -> str:
        return f"http://127.0.0.1:{self.client_port}"

    @property
    def peer_url(self) -> str:
        return f"http://127.0.0.1:{self.peer_port}"


def distinct_ports(count: int) -> list[int]:
    ports: list[int] = []
    while len(ports) < count:
        if (port := free_port()) not in ports:
            ports.append(port)
    return ports


def plan_voters(root: Path, names: Sequence[str] = VOTERS) -> list[Voter]:
    ports = distinct_ports(2 * len(names))
    return [
        Voter(name, ports[2 * i], ports[2 * i + 1], root / name / "data", root / name / "etcd.log")
        for i, name in enumerate(names)
    ]


def voter_args(voter: Voter, voters: Sequence[Voter], token: str, tuning: Tuning) -> list[str]:
    """Flags for one member. On a restart etcd ignores the `--initial-*` flags and uses its data dir."""
    initial_cluster = ",".join(f"{v.name}={v.peer_url}" for v in voters)
    return [
        "--name", voter.name,
        "--data-dir", str(voter.data_dir),
        "--listen-client-urls", voter.client_url,
        "--advertise-client-urls", voter.client_url,
        "--listen-peer-urls", voter.peer_url,
        "--initial-advertise-peer-urls", voter.peer_url,
        "--initial-cluster", initial_cluster,
        "--initial-cluster-token", token,
        "--initial-cluster-state", "new",
        "--log-outputs", str(voter.log),
        *tuning.args(),
    ]  # fmt: skip


def _healthy(voter: Voter) -> bool:
    with contextlib.suppress(OSError, ValueError):
        return get_json(f"{voter.client_url}/health").get("health") == "true"
    return False


class Cluster:
    def __init__(
        self,
        command: Sequence[str],
        root: Path,
        tuning: Tuning = LOCAL_TEST_TUNING,
        startup_timeout: float = 30.0,
        stop_timeout: float = 10.0,
        restore_from: tuple[Path, Path] | None = None,
    ) -> None:
        self.command, self.root, self.tuning = list(command), root, tuning
        self.startup_timeout, self.stop_timeout = startup_timeout, stop_timeout
        self.restore_from = restore_from  # (etcdutl, snapshot): start from a restored snapshot (C6)
        self.token = f"medweave-{'c6-restored' if restore_from else 'c2'}-{secrets.token_hex(4)}"
        self.voters = {voter.name: voter for voter in plan_voters(root)}
        self.processes: dict[str, subprocess.Popen] = {}
        self.spawned: list[subprocess.Popen] = []  # every process this harness started, for cleanup
        self.cleanup: dict[str, object] | None = None  # set by `five_voter_cluster` on exit
        self.cluster_version: str | None = None
        self.cluster_version_seconds: float | None = None

    def args(self, name: str) -> list[str]:
        return [*self.command, *voter_args(self.voters[name], list(self.voters.values()), self.token, self.tuning)]

    def _spawn(self, name: str) -> None:
        self.voters[name].data_dir.parent.mkdir(parents=True, exist_ok=True)
        process = subprocess.Popen(self.args(name), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.processes[name] = process
        self.spawned.append(process)

    def _wait_healthy(self, names: Sequence[str]) -> None:
        deadline = time.monotonic() + self.startup_timeout
        pending = list(names)
        while pending:
            for name in names:
                if (code := self.processes[name].poll()) is not None:
                    raise RuntimeError(f"{name} exited with {code} during startup; log {self.voters[name].log}")
            pending = [name for name in pending if not _healthy(self.voters[name])]
            if pending and time.monotonic() > deadline:
                raise TimeoutError(f"not healthy after {self.startup_timeout} s: {', '.join(pending)}")
            if pending:
                time.sleep(0.1)

    def _wait_cluster_version(self) -> str:
        """Until every member reports the same cluster version as its server's major.minor."""
        deadline = time.monotonic() + self.startup_timeout
        while True:
            with contextlib.suppress(OSError, ValueError):
                seen = [get_json(f"{v.client_url}/version") for v in self.voters.values()]
                wanted = {".".join(r["etcdserver"].split(".")[:2]) + ".0" for r in seen}
                if len(wanted) == 1 and {r["etcdcluster"] for r in seen} == wanted:
                    return wanted.pop()
            if time.monotonic() > deadline:
                raise TimeoutError(f"cluster version not settled after {self.startup_timeout} s")
            time.sleep(0.2)

    def start_all(self) -> None:
        """All five healthy, then the cluster version negotiated (etcd starts at 3.0 and raises it)."""
        if self.restore_from is not None:
            etcdutl, snapshot_file = self.restore_from
            snapshot.restore(etcdutl, snapshot_file, list(self.voters.values()), self.token)
        for name in self.voters:
            self._spawn(name)
        self._wait_healthy(list(self.voters))
        started = time.monotonic()
        self.cluster_version = self._wait_cluster_version()
        self.cluster_version_seconds = round(time.monotonic() - started, 2)

    def start(self, *names: str) -> None:
        """Start stopped voters again on their original data directories."""
        for name in names:
            if self.is_running(name):
                raise RuntimeError(f"{name} is already running")
            self._spawn(name)
        self._wait_healthy(names)

    def stop(self, *names: str) -> None:
        """Kill voters without removing them from membership; their data directories stay."""
        for name in names:
            self.processes[name].kill()
        for name in names:
            self.processes[name].wait(timeout=self.stop_timeout)

    def is_running(self, name: str) -> bool:
        return name in self.processes and self.processes[name].poll() is None

    def running(self) -> list[str]:
        return [name for name in self.voters if self.is_running(name)]

    def close(self) -> dict[str, object]:
        """Kill every process this harness started, then remove its root. Reports what was left."""
        for process in self.spawned:
            if process.poll() is None:
                process.kill()
        stuck = []
        for process in self.spawned:
            try:
                process.wait(timeout=self.stop_timeout)
            except subprocess.TimeoutExpired:
                stuck.append(process.pid)
        for _ in range(20):  # Windows can hold a file briefly after its process exits
            shutil.rmtree(self.root, ignore_errors=True)
            if not self.root.exists():
                break
            time.sleep(0.1)
        return {"processes": len(self.spawned), "still_running": stuck, "root_removed": not self.root.exists()}


@contextlib.contextmanager
def five_voter_cluster(command: Sequence[str], parent: Path | None = None, **options) -> Iterator[Cluster]:
    """Start the five voters and always clean up, also when startup fails part-way."""
    root = Path(tempfile.mkdtemp(prefix="medweave-etcd5-", dir=parent))
    cluster = Cluster(command, root, **options)
    try:
        cluster.start_all()
        yield cluster
    finally:
        cluster.cleanup = cluster.close()
