"""Five etcd voters with mutual TLS on client and peer URLs, each on its own host address and data directory.

Members verify each other with `members/<name>` certificates from the etcd CA, and the client API requires
a client certificate from the same CA (`--client-cert-auth`). Health is read from a plain-HTTP metrics
listener on the member's own address (on AWS, bound to localhost only).
"""

import contextlib
import secrets
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Self

from experiments.distributed.etcd_probe.server import get_json


@dataclass(frozen=True)
class TLSVoter:
    name: str
    host_dir: Path  # the host's root: etcd/ca.crt, etcd/members/<name>.*, etcd-data/
    address: str
    client_port: int
    peer_port: int
    metrics_port: int

    @property
    def endpoint(self) -> str:
        return f"{self.address}:{self.client_port}"

    @property
    def peer_url(self) -> str:
        return f"https://{self.address}:{self.peer_port}"

    def args(self, voters: list["TLSVoter"], token: str) -> list[str]:
        etcd = self.host_dir / "etcd"
        member = etcd / "members" / self.name
        return [
            "--name", self.name, "--data-dir", str(self.host_dir / "etcd-data"),
            "--listen-client-urls", f"https://{self.endpoint}", "--advertise-client-urls", f"https://{self.endpoint}",
            "--listen-peer-urls", self.peer_url, "--initial-advertise-peer-urls", self.peer_url,
            "--initial-cluster", ",".join(f"{v.name}={v.peer_url}" for v in voters),
            "--initial-cluster-token", token, "--initial-cluster-state", "new",
            "--cert-file", f"{member}.crt", "--key-file", f"{member}.key", "--trusted-ca-file", str(etcd / "ca.crt"), "--client-cert-auth",
            "--peer-cert-file", f"{member}.crt", "--peer-key-file", f"{member}.key", "--peer-trusted-ca-file", str(etcd / "ca.crt"),
            "--peer-client-cert-auth",
            "--listen-metrics-urls", f"http://{self.address}:{self.metrics_port}",
            "--log-outputs", str(self.host_dir / "etcd.log"),
        ]  # fmt: skip


class TLSCluster:
    def __init__(self, etcd_bin: str, voters: list[TLSVoter], startup_timeout: float = 60.0) -> None:
        self.etcd_bin, self.voters, self.startup_timeout = etcd_bin, voters, startup_timeout
        self.token = f"medweave-t55-{secrets.token_hex(4)}"
        self.processes: dict[str, subprocess.Popen] = {}

    def __enter__(self) -> Self:
        try:
            for voter in self.voters:
                self.processes[voter.name] = subprocess.Popen([self.etcd_bin, *voter.args(self.voters, self.token)],
                                                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)  # fmt: skip
            deadline = time.monotonic() + self.startup_timeout
            pending = list(self.voters)
            while pending:
                for voter in pending:
                    if (code := self.processes[voter.name].poll()) is not None:
                        raise RuntimeError(f"{voter.name} exited {code}; log {voter.host_dir / 'etcd.log'}")
                pending = [v for v in pending if not self.healthy(v)]
                if pending and time.monotonic() > deadline:
                    raise TimeoutError(f"not healthy: {[v.name for v in pending]}")
                time.sleep(0.2)
        except BaseException:
            self.__exit__()
            raise
        return self

    @staticmethod
    def healthy(voter: TLSVoter) -> bool:
        with contextlib.suppress(OSError, ValueError):
            return get_json(f"http://{voter.address}:{voter.metrics_port}/health").get("health") == "true"
        return False

    def __exit__(self, *_) -> None:
        for process in self.processes.values():
            if process.poll() is None:
                process.kill()
            process.wait(timeout=30)
