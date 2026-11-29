"""A throwaway single-member etcd on loopback: temporary data dir, free ports, killed on exit."""

import contextlib
import json
import socket
import subprocess
import tempfile
import time
import urllib.request
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Etcd:
    endpoint: str  # host:port serving gRPC and the JSON gateway on one plaintext listener
    version: dict[str, str]
    log: Path

    @property
    def url(self) -> str:
        return f"http://{self.endpoint}"


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _get_json(url: str) -> dict[str, str]:
    with urllib.request.urlopen(url, timeout=1) as response:
        return json.loads(response.read())


def _wait_healthy(url: str, process: subprocess.Popen, timeout: float) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"etcd exited with {process.returncode} before becoming healthy")
        with contextlib.suppress(OSError, ValueError):
            if _get_json(f"{url}/health").get("health") == "true":
                return
        time.sleep(0.1)
    raise TimeoutError(f"etcd at {url} not healthy after {timeout} s")


@contextlib.contextmanager
def disposable_etcd(binary: Path, timeout: float = 20.0) -> Iterator[Etcd]:
    with tempfile.TemporaryDirectory(prefix="medweave-etcd-", ignore_cleanup_errors=True) as tmp:
        client, peer = free_port(), free_port()
        log = Path(tmp) / "etcd.log"
        args = [
            str(binary),
            "--name", "probe",
            "--data-dir", str(Path(tmp) / "data"),
            "--listen-client-urls", f"http://127.0.0.1:{client}",
            "--advertise-client-urls", f"http://127.0.0.1:{client}",
            "--listen-peer-urls", f"http://127.0.0.1:{peer}",
            "--initial-advertise-peer-urls", f"http://127.0.0.1:{peer}",
            "--initial-cluster", f"probe=http://127.0.0.1:{peer}",
            "--log-outputs", str(log),
        ]  # fmt: skip
        process = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            url = f"http://127.0.0.1:{client}"
            _wait_healthy(url, process, timeout)
            yield Etcd(f"127.0.0.1:{client}", _get_json(f"{url}/version"), log)
        finally:
            process.kill()
            process.wait()
