"""Real etcd snapshots for the C6 disaster-restore exercise: save, inspect, restore into new data dirs.

`save` streams a snapshot from one member with `etcdctl snapshot save` (which checks the snapshot's
SHA-256). `status` reads its revision, hash and key count with `etcdutl snapshot status`. `restore`
writes one fresh data directory per voter with `etcdutl snapshot restore` under a new cluster token:
the restored cluster gets new member and cluster IDs. `--bump-revision` with `--mark-compacted` moves
the restored revision far past anything the old cluster could have reached, so no old revision (and no
watch resumed from one) is valid there. `endpoint_status` reports cluster and member IDs.
"""

import json
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

BUMP_REVISION = 1_000_000


@dataclass(frozen=True)
class SnapshotStatus:
    revision: int
    hash: int
    total_keys: int
    total_size: int


def _run(command: Sequence[str]) -> str:
    result = subprocess.run([str(part) for part in command], check=False, capture_output=True, text=True, timeout=120)
    if result.returncode != 0:
        raise RuntimeError(f"{Path(command[0]).name} {' '.join(map(str, command[1:3]))} failed: {result.stderr.strip()}")
    return result.stdout


def tool(etcd_binary: str | Path, name: str) -> Path:
    """`etcdctl` or `etcdutl` from the same release directory as the etcd server binary."""
    binary = Path(etcd_binary)
    found = binary.with_name(name + binary.suffix)
    if not found.is_file():
        raise FileNotFoundError(f"{found} not found next to {binary}")
    return found


def save(etcdctl: Path, endpoint: str, path: Path) -> None:
    _run([etcdctl, "--endpoints", endpoint, "snapshot", "save", path])


def status(etcdutl: Path, path: Path) -> SnapshotStatus:
    data = json.loads(_run([etcdutl, "snapshot", "status", path, "-w", "json"]))
    return SnapshotStatus(int(data["revision"]), int(data["hash"]), int(data["totalKey"]), int(data["totalSize"]))


def restore(etcdutl: Path, snapshot: Path, voters, token: str, bump_revision: int = BUMP_REVISION) -> None:
    """One restored data directory per voter, all with the same new cluster token and membership."""
    initial_cluster = ",".join(f"{v.name}={v.peer_url}" for v in voters)
    for voter in voters:
        voter.data_dir.parent.mkdir(parents=True, exist_ok=True)
        _run([
            etcdutl, "snapshot", "restore", snapshot, "--name", voter.name, "--data-dir", voter.data_dir,
            "--initial-cluster", initial_cluster, "--initial-cluster-token", token,
            "--initial-advertise-peer-urls", voter.peer_url,
            "--bump-revision", str(bump_revision), "--mark-compacted",
        ])  # fmt: skip


def endpoint_status(etcdctl: Path, endpoints: Sequence[str]) -> list[dict]:
    """Per endpoint: cluster id, member id and revision, from `etcdctl endpoint status`."""
    data = json.loads(_run([etcdctl, "--endpoints", ",".join(endpoints), "endpoint", "status", "-w", "json"]))
    return [
        {"endpoint": e["Endpoint"], "cluster_id": e["Status"]["header"]["cluster_id"],
         "member_id": e["Status"]["header"]["member_id"], "revision": e["Status"]["header"]["revision"]}
        for e in data
    ]  # fmt: skip
