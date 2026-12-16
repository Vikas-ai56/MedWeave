"""One hospital as its own OS process.

    python -m experiments.distributed.four_process.hospital_main <config.json>

It owns its state directory (`<root>/sites/<site>`: committed and staged private checkpoints), its site
certificate and mutual-TLS split-step port, and a control-store connection used only to read outcomes.
Its private Head, Tail and optimizer state stay in this process and that directory. Every observer point
is appended to `<root>/trace/<site>.jsonl` with this process's id and `time.monotonic()`. When serving,
it writes `<root>/ready/<site>.json` (bridge address and key, split-step address, pid), then runs until
it is stopped.
"""

import json
import os
import sys
import threading
from pathlib import Path

import torch

from coordinator.control.etcd_store import EtcdControlStore
from coordinator.engine.handlers import Site
from coordinator.session.hospital import Hospital
from coordinator.transport.tls import SiteTLS
from experiments.distributed.four_process.bridge import HospitalHost
from experiments.distributed.four_process.common import (
    HOSPITALS,
    RETRY,
    SETTINGS,
    artifacts,
)


class Trace:
    """Appends each observer point as one JSON line; times are this process's `time.monotonic()`."""

    def __init__(self, path: Path, site_id: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._file, self._site, self._lock = path.open("a", encoding="utf-8"), site_id, threading.Lock()

    def __call__(self, point: str, assignment, value: object) -> None:
        record = {
            "pid": os.getpid(), "site": self._site, "point": point, "contribution": assignment.contribution_id,
            "owner": assignment.owner_id, "provider": assignment.provider_id,
            "value": value if isinstance(value, (int, float, str)) or value is None else repr(value),
        }  # fmt: skip
        with self._lock:
            self._file.write(json.dumps(record) + "\n")
            self._file.flush()


def main(config_path: str) -> None:
    config = json.loads(Path(config_path).read_text())
    torch.set_num_threads(config["threads"])  # fixed, so this process computes exactly as the reference
    site_id, root = config["site"], Path(config["root"])
    store = EtcdControlStore(config["endpoint"], config["namespace"], HOSPITALS)
    hospital = Hospital(
        Site(site_id, root / "sites" / site_id, Path(config["data_dir"])),
        SiteTLS.from_dir(Path(config["certs"]), site_id),
        SETTINGS,
        artifacts(root / "regions"),
        RETRY,
        Trace(root / "trace" / f"{site_id}.jsonl", site_id),
        manifests=store.run,  # the preset comes from the run's manifest in etcd, never from this config
    )
    host = HospitalHost(hospital, store)
    ready = {"site": site_id, "pid": os.getpid(), "bridge": list(host.address), "authkey": host.authkey.hex(), "split_step": hospital.address}
    (root / "ready").mkdir(parents=True, exist_ok=True)
    partial = root / "ready" / f"{site_id}.json.partial"
    partial.write_text(json.dumps(ready))
    partial.replace(root / "ready" / f"{site_id}.json")
    threading.Event().wait()  # serve until the launcher stops this process


if __name__ == "__main__":
    main(sys.argv[1])
