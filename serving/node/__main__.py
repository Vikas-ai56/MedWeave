"""`python -m serving.node --name node-a --listen 127.0.0.1:7001 --serving-manifest m.json --authority ca.crt
--cert node-a.crt --key node-a.key` runs one regional node until interrupted."""

import argparse
from collections.abc import Sequence
from pathlib import Path

from serving.contract import ServingManifest
from serving.node.backends import OwnWorkers
from serving.node.catalog import Catalog
from serving.node.scheduler import Policy, Scheduler
from serving.node.server import Tls, start


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m serving.node")
    parser.add_argument("--name", required=True)
    parser.add_argument("--listen", default="127.0.0.1:7001")
    parser.add_argument("--serving-manifest", type=Path, required=True)
    parser.add_argument("--authority", type=Path, required=True)
    parser.add_argument("--cert", type=Path, required=True)
    parser.add_argument("--key", type=Path, required=True)
    parser.add_argument("--capacity", type=int, default=4, help="requests run at once")
    parser.add_argument("--max-queue", type=int, default=32, help="requests allowed to wait")
    args = parser.parse_args(argv)
    catalog = Catalog(ServingManifest.model_validate_json(args.serving_manifest.read_text()))
    scheduler = Scheduler(Policy(capacity=args.capacity, max_queue=args.max_queue), weight=catalog.weight)
    tls = Tls(args.authority, args.cert, args.key)
    server, port = start(args.name, catalog, OwnWorkers(), args.listen, tls, scheduler)
    print(f"node {args.name} listening on port {port}", flush=True)
    try:
        server.wait_for_termination()
    except KeyboardInterrupt:
        server.stop(grace=2).wait()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
