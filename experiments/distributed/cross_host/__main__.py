"""Run the cross-host deployment locally: `python -m experiments.distributed.cross_host --help`."""

import argparse
import json
import os
import sys
import uuid
from pathlib import Path

from experiments.distributed.cross_host.launcher import run


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="T5.5 readiness: four hospital hosts and the witness on one machine, cross-host path")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--certs", type=Path, required=True, help="make_certs.sh output with --site inst-1 .. inst-4")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--etcd-bin", default=os.environ.get("MEDWEAVE_ETCD_BIN"))
    parser.add_argument("--adapter", choices=["v1", "v2"], default="v1")
    parser.add_argument("--budget", type=int, default=4)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args(argv)
    if not args.etcd_bin:
        parser.error("--etcd-bin or MEDWEAVE_ETCD_BIN is required")
    deployment = {"run_id": "cross-host-1", "namespace": f"t55-{uuid.uuid4().hex[:8]}", "adapter": args.adapter, "budget": args.budget}
    evidence = run(args.out.resolve(), args.certs.resolve(), args.data_dir.resolve(), args.etcd_bin, deployment, args.threads)
    print(json.dumps({k: v for k, v in evidence.items() if k not in ("isolation", "reference")}, indent=2, default=str))
    ok = all(evidence["matches"].values()) and all(v.startswith("refused") for v in evidence["refusals"].values())
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
