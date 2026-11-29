"""C2: five native etcd voters on loopback survive a leader change with two voters down.

    python -m experiments.distributed.etcd_cluster --etcd <etcd 3.6 binary> --stubs .medweave_local/c1/stubs/py

Starts hospitals A–D and witness W, runs `quorum.quorum_failover`, cleans up, and writes the record to
`--output` (default `experiments/results/etcd_cluster/loopback.json`). Exit 1 if any check fails or
cleanup left a process or the temporary root behind.
"""

import argparse
import json
import platform
import sys
from dataclasses import asdict
from pathlib import Path

from experiments.distributed.etcd_cluster.cluster import (
    LOCAL_TEST_TUNING,
    five_voter_cluster,
)
from experiments.distributed.etcd_cluster.quorum import quorum_failover
from experiments.distributed.etcd_probe.grpc_route import load_stubs
from experiments.distributed.etcd_probe.server import get_json

RESULTS = Path("experiments/results/etcd_cluster/loopback.json")


def run(etcd: Path, stubs_dir: Path, parent: Path | None = None) -> dict:
    stubs = load_stubs(stubs_dir)
    with five_voter_cluster([str(etcd)], parent) as cluster:
        layout = {
            name: {"client_port": v.client_port, "peer_port": v.peer_port, "data_dir": v.data_dir.relative_to(cluster.root).as_posix()}
            for name, v in cluster.voters.items()
        }
        result = {"scenario": quorum_failover(cluster, stubs)}
        version = get_json(f"{next(iter(cluster.voters.values())).client_url}/version")  # after the cluster version settled
    result |= {
        "etcd": version,
        "tuning": {**asdict(LOCAL_TEST_TUNING), "note": "local test values; WAN values come from P5"},
        "voters": layout,
        "cluster_version_at_start": {"version": cluster.cluster_version, "settled_after_healthy_s": cluster.cluster_version_seconds},
        "cleanup": cluster.cleanup,
        "environment": {"python": sys.version.split()[0], "platform": platform.platform()},
    }
    result["cleanup_complete"] = not cluster.cleanup["still_running"] and cluster.cleanup["root_removed"]
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--etcd", type=Path, required=True)
    parser.add_argument("--stubs", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=RESULTS)
    args = parser.parse_args()

    result = run(args.etcd, args.stubs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    scenario = result["scenario"]
    failed = [name for name, ok in scenario["checks"].items() if not ok]
    print(
        f"leader {scenario['before']['leader']} -> {scenario['during']['leader']} "
        f"(observed {scenario['during']['leader_observed_after_s']} s, second marker {scenario['during']['second_marker_committed_after_s']} s, "
        f"converged {scenario['after_restart']['healthy_and_converged_after_s']} s); "
        f"checks {'ok' if not failed else 'FAILED: ' + ', '.join(failed)}; cleanup {'ok' if result['cleanup_complete'] else result['cleanup']}"
    )
    print(f"wrote {args.output}")
    return 1 if failed or not result["cleanup_complete"] else 0


if __name__ == "__main__":
    sys.exit(main())
