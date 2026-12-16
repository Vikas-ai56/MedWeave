"""Where the demo finds its etcd binary, training data and site certificates.

Everything it writes goes under `<repo>/.medweave_local/observatory/` (ignored by Git). The real PathMNIST
partitions from T2.1 are used when present; otherwise a small synthetic set is provisioned through the
production `provision_partitions`, and every screen says which one it ran on.
"""

import os
import shutil
import subprocess
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np

from institution_data.pathmnist import FILE_NAME, NUM_CLASSES, file_md5
from institution_data.provision import (
    DEFAULT_INSTITUTION_IDS,
    dataset_dir,
    provision_partitions,
)

REPO = Path(__file__).resolve().parents[1]
LOCAL = REPO / ".medweave_local"
STATE = LOCAL / "observatory"
MAKE_CERTS = REPO / "coordinator" / "flower_app" / "make_certs.sh"
BUNDLED_ETCD = LOCAL / "c1" / "etcd" / "etcd-v3.6.17-windows-amd64" / ("etcd.exe" if os.name == "nt" else "etcd")
REAL_DATA = LOCAL / "t21-data"
PARTITION = Path("pathmnist") / "partition-seed0" / "inst-1.npz"


@dataclass(frozen=True)
class Environment:
    etcd: str | None
    data_dir: Path
    real_data: bool
    certs: Path

    @property
    def budget(self) -> int:
        """Batches per owner in a live round: enough for a visible overlap on real data, and all the
        synthetic set holds otherwise (10 samples per owner, batches of 4)."""
        return 32 if self.real_data else 4

    def describe(self) -> dict:
        return {
            "etcd": self.etcd, "etcd_found": self.etcd is not None, "data_dir": str(self.data_dir),
            "data": "PathMNIST partitions (real images)" if self.real_data else "synthetic images in the PathMNIST format",
            "real_data": self.real_data, "budget": self.budget, "certs": str(self.certs),
        }  # fmt: skip


def find_etcd() -> str | None:
    for candidate in (os.environ.get("MEDWEAVE_ETCD_BIN"), str(BUNDLED_ETCD), shutil.which("etcd")):
        if candidate and Path(candidate).is_file():
            return candidate
    return None


def synthetic_data(root: Path) -> Path:
    if (root / PARTITION).exists():
        return root
    official = dataset_dir(root) / FILE_NAME
    official.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    arrays = {}
    for split, size in {"train": 40, "val": 12, "test": 8}.items():
        arrays[f"{split}_images"] = rng.integers(0, 256, (size, 28, 28, 3), dtype=np.uint8)
        arrays[f"{split}_labels"] = (np.arange(size) % NUM_CLASSES).reshape(-1, 1).astype(np.uint8)
    with open(official, "wb") as stream:
        np.savez(stream, **arrays)
    provision_partitions(official, root, DEFAULT_INSTITUTION_IDS, seed=0, source_md5=file_md5(official))
    return root


def bash() -> str:
    if os.name != "nt":
        return "bash"
    git = shutil.which("git")
    for candidate in ([Path(git).parents[1] / "bin" / "bash.exe"] if git else []) + [Path(r"C:\Program Files\Git\bin\bash.exe")]:
        if candidate.is_file():
            return str(candidate)
    return "bash"


def site_certs(root: Path) -> Path:
    if (root / "sites" / "inst-4").exists():
        return root
    root.mkdir(parents=True, exist_ok=True)
    sites = [arg for site in DEFAULT_INSTITUTION_IDS for arg in ("--site", site)]
    subprocess.run([bash(), str(MAKE_CERTS), str(root), *sites], check=True, capture_output=True)
    return root


@cache
def environment() -> Environment:
    real = (REAL_DATA / PARTITION).exists() and not os.environ.get("MEDWEAVE_DEMO_SYNTHETIC")
    data_dir = REAL_DATA if real else synthetic_data(STATE / "data")
    return Environment(find_etcd(), data_dir, real, site_certs(STATE / "certs"))
