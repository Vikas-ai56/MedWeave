"""`python -m serving.node --name node-a --listen 127.0.0.1:7001 --serving-manifest m.json --authority ca.crt
--cert node-a.crt --key node-a.key` runs one regional node until interrupted. The node follows the serving
manifest file (`registry.py`): a higher version written there is in use within `--manifest-interval` seconds."""

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

from serving.contract import ServingManifest
from serving.node.backends import OwnWorkers
from serving.node.catalog import Catalog
from serving.node.peering import Peers, parse_peer
from serving.node.registry import DEFAULT_INTERVAL, ManifestFollower
from serving.node.scheduler import Policy, Scheduler
from serving.node.server import start
from serving.node.tls import Tls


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
    parser.add_argument("--peer", action="append", default=[], metavar="NAME=HOST:PORT", help="a neighbouring node; repeatable")
    parser.add_argument("--peer-cert", type=Path, help="this node's peer certificate (python -m serving.pki issue-peer)")
    parser.add_argument("--peer-key", type=Path)
    parser.add_argument("--report-interval", type=float, default=1.0, help="seconds between reads of neighbours' load")
    parser.add_argument("--forward-margin", type=float, default=0.02, help="seconds a neighbour must beat this node by")
    parser.add_argument("--max-forwards", type=int, default=8, help="requests handed to neighbours at once")
    parser.add_argument("--manifest-interval", type=float, default=DEFAULT_INTERVAL, help="seconds between reads of the manifest")
    args = parser.parse_args(argv)
    if args.peer and not (args.peer_cert and args.peer_key):
        parser.error("--peer needs --peer-cert and --peer-key")
    catalog = Catalog(ServingManifest.model_validate_json(args.serving_manifest.read_text()))
    scheduler = Scheduler(Policy(capacity=args.capacity, max_queue=args.max_queue), weight=catalog.weight)
    tls = Tls(args.authority, args.cert, args.key)
    peers = None
    if args.peer:
        peers = Peers(
            [parse_peer(text) for text in args.peer],
            Tls(args.authority, args.peer_cert, args.peer_key),
            interval=args.report_interval,
            margin=args.forward_margin,
            max_in_flight=args.max_forwards,
        )
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    server, port = start(args.name, catalog, OwnWorkers(), args.listen, tls, scheduler, peers)
    follower = ManifestFollower(args.serving_manifest, catalog, args.manifest_interval)
    follower.start()
    print(f"node {args.name} listening on port {port}", flush=True)
    try:
        server.wait_for_termination()
    except KeyboardInterrupt:
        server.stop(grace=2).wait()
    finally:
        follower.close()
        if peers is not None:
            peers.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
