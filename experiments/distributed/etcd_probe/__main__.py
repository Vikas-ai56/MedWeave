"""C1: which etcd client a replacement hospital coordinator can rely on.

    python -m experiments.distributed.etcd_probe.protos .medweave_local/c1
    python -m experiments.distributed.etcd_probe --etcd <etcd binary> --stubs .medweave_local/c1/stubs/py

Each route (generated gRPC stubs, grpc-gateway JSON) gets a fresh single-member etcd and runs the
stale-coordinator scenario in both election modes and the watch-resume scenario. Revisions, timings
and checks go to `--output` (default `experiments/results/etcd_probe/py<major.minor>.json`). Exit 1 if
any check fails.
"""

import argparse
import json
import platform
import sys
import time
from importlib import metadata
from pathlib import Path

from experiments.distributed.etcd_probe import protos, scenarios
from experiments.distributed.etcd_probe.gateway_route import (
    GatewayRoute,
    json_encoding_notes,
)
from experiments.distributed.etcd_probe.server import disposable_etcd

RESULTS = Path("experiments/results/etcd_probe")


def _version(package: str) -> str | None:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


def route_factory(name: str, endpoint: str, stubs_dir: Path):
    if name == "gateway":
        return lambda: GatewayRoute(endpoint)
    from experiments.distributed.etcd_probe.grpc_route import GrpcRoute, load_stubs

    stubs = load_stubs(stubs_dir)
    return lambda: GrpcRoute(endpoint, stubs)


def run_route(name: str, etcd_binary: Path, stubs_dir: Path) -> dict:
    with disposable_etcd(etcd_binary) as etcd:
        open_route = route_factory(name, etcd.endpoint, stubs_dir)
        started = time.monotonic()
        result = {"etcd": etcd.version, "scenarios": {}}
        for mode in ("record", "campaign"):
            prefix = f"/medweave-probe/{name}/{mode}/".encode()
            result["scenarios"][f"stale_coordinator_{mode}"] = scenarios.stale_coordinator(open_route, mode, prefix)
        route = open_route()
        try:
            result["scenarios"]["watch_resume"] = scenarios.watch_resume(route, f"/medweave-probe/{name}/".encode())
            if name == "gateway":
                result["json_encoding"] = json_encoding_notes(route, f"/medweave-probe/{name}/absent".encode())
        finally:
            route.close()
        result["seconds"] = round(time.monotonic() - started, 1)
    return result


def summary_lines(results: dict) -> list[str]:
    lines = []
    for route, result in results["routes"].items():
        for scenario, record in result["scenarios"].items():
            failed = [check for check, ok in record["checks"].items() if not ok]
            lines.append(f"{route:8} {scenario:28} {'ok' if not failed else 'FAILED ' + ', '.join(failed)}")
    return lines


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--etcd", type=Path, required=True, help="etcd server binary (3.6)")
    parser.add_argument("--stubs", type=Path, required=True, help="generated stubs from protos.py")
    parser.add_argument("--routes", nargs="+", default=["grpc", "gateway"], choices=["grpc", "gateway"])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    tag = f"py{sys.version_info.major}.{sys.version_info.minor}"
    results = {
        "environment": {
            "python": sys.version.split()[0],
            "implementation": platform.python_implementation(),
            "platform": platform.platform(),
            "grpcio": _version("grpcio"),
            "protobuf": _version("protobuf"),
            "stubs_generated_with": "grpcio-tools 1.81.2 (protos/requirements.txt)",
            "etcd_protos": {"tag": protos.ETCD_TAG, "sha256": {path: digest for path, (_, digest) in protos.PROTOS.items()}},
        },
        "routes": {name: run_route(name, args.etcd, args.stubs) for name in args.routes},
    }
    output = args.output or RESULTS / f"{tag}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    lines = summary_lines(results)
    print("\n".join(lines), f"\nwrote {output}", sep="")
    return 1 if any("FAILED" in line for line in lines) else 0


if __name__ == "__main__":
    sys.exit(main())
