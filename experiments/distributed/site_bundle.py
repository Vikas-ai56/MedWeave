"""Per-site bundles: what one host may hold, copied from the operator's certificate and data directories.

A hospital bundle holds:

- `certs/ca.crt` and `certs/sites/<site>.crt|key`: the deployment CA and the site's own pair, never
  `ca.key`, the coordinator's server pair or another site's key;
- `data/pathmnist/partition-seed<seed>/manifest.json` and `<site>.npz`: the partition manifest (sizes and
  index digests of every shard, no samples) and the site's own shard, never the official file or another
  site's shard.

`python -m experiments.distributed.site_bundle --certs <make_certs dir> --data-dir <provisioned> --out <dir>
--site inst-1 --site inst-2` writes `<out>/<site>/` per site and a `bundle.json` listing every file with its
SHA-256. A bundle directory is what the deployment copies to that site's host and nothing else.
"""

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

from institution_data.provision import MANIFEST_FILE, partition_dir


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def site_files(certs: Path, data_dir: Path, site: str, seed: int) -> dict[str, Path]:
    """Bundle-relative path -> source file, for one hospital."""
    shards = partition_dir(data_dir, seed)
    relative = shards.relative_to(data_dir).as_posix()
    return {
        "certs/ca.crt": certs / "ca.crt",
        f"certs/sites/{site}.crt": certs / "sites" / f"{site}.crt",
        f"certs/sites/{site}.key": certs / "sites" / f"{site}.key",
        f"data/{relative}/{MANIFEST_FILE}": shards / MANIFEST_FILE,
        f"data/{relative}/{site}.npz": shards / f"{site}.npz",
    }


def write_bundle(certs: Path, data_dir: Path, site: str, out: Path, seed: int = 0) -> dict[str, str]:
    """Copy one site's files under `out/<site>/`; return bundle-relative path -> SHA-256."""
    target = out / site
    listing = {}
    for name, source in site_files(certs, data_dir, site, seed).items():
        if not source.is_file():
            raise FileNotFoundError(f"{site}: {source} is missing")
        destination = target / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        listing[name] = sha256_file(destination)
    (target / "bundle.json").write_text(json.dumps({"site": site, "seed": seed, "files": listing}, indent=2, sort_keys=True))
    return listing


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write one bundle per hospital site: its own credentials and data only")
    parser.add_argument("--certs", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--site", action="append", required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    for site in args.site:
        listing = write_bundle(args.certs, args.data_dir, site, args.out, args.seed)
        print(json.dumps({"site": site, "files": sorted(listing)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
