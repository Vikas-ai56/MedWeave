"""Reproduce the T5.3 / T5.4 runs: `python -m experiments.distributed.four_process --help`."""

import argparse
import json
import os
import shlex
import sys
import uuid
from pathlib import Path

from experiments.distributed.etcd_cluster.cluster import five_voter_cluster
from experiments.distributed.four_process.common import PRESETS
from experiments.distributed.four_process.harness import Launch, kill_run, overlap_run


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="T5.3/T5.4: four hospital processes and a coordinator on localhost")
    parser.add_argument("--data-dir", type=Path, required=True, help="provisioned partitions (python -m institution_data prepare)")
    parser.add_argument("--certs", type=Path, required=True, help="make_certs.sh output with --site inst-1 .. inst-4")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--etcd-bin", default=os.environ.get("MEDWEAVE_ETCD_BIN"))
    parser.add_argument("--budget", type=int, default=4, help="batches per owner")
    parser.add_argument("--threads", type=int, default=1, help="torch threads per hospital process")
    parser.add_argument("--adapter", choices=sorted(PRESETS), default="v1", help="model preset the coordinator pins in the manifest")
    parser.add_argument("--scenario", choices=["overlap", "kill", "both"], default="both")
    args = parser.parse_args(argv)
    if not args.etcd_bin:
        parser.error("--etcd-bin or MEDWEAVE_ETCD_BIN is required")
    args.data_dir, args.certs, args.out = args.data_dir.resolve(), args.certs.resolve(), args.out.resolve()  # children run from the repo root
    (args.out / "etcd").mkdir(parents=True, exist_ok=True)
    command = shlex.join([sys.executable, "-m", "experiments.distributed.four_process", *(argv if argv is not None else sys.argv[1:])])
    evidence = {"command": command}
    with five_voter_cluster([args.etcd_bin], args.out / "etcd") as cluster:
        endpoints = [voter.endpoint for voter in cluster.voters.values()]
        pids = {name: process.pid for name, process in cluster.processes.items()}
        scenarios = ["overlap", "kill"] if args.scenario == "both" else [args.scenario]
        for scenario in scenarios:
            with Launch(args.out / scenario, args.data_dir, args.certs, endpoints, f"t54-{args.adapter}-{scenario}-{uuid.uuid4().hex[:8]}", args.threads, PRESETS[args.adapter]) as launch:
                if scenario == "overlap":
                    evidence["overlap"] = overlap_run(launch, args.budget, pids)
                else:
                    evidence["kill"] = kill_run(launch, args.budget)
    (args.out / "evidence.json").write_text(json.dumps(evidence, indent=2, default=str))
    print(json.dumps(evidence, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
