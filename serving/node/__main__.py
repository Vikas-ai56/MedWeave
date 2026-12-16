"""`python -m serving.node --name node-a --listen 127.0.0.1:7001 --serving-manifest m.json --authority ca.crt
--cert node-a.crt --key node-a.key` runs one regional node until interrupted."""

import argparse
from collections.abc import Sequence
from pathlib import Path

from serving.contract import RequestClass
from serving.gateway.deny import SsmTextSource
from serving.gateway.manifest import FileSource, SsmSource
from serving.node.backends import OwnWorkers
from serving.node.catalog import Catalog
from serving.node.deny import DenyList
from serving.node.peering import Peers, parse_peer
from serving.node.scheduler import Policy, Scheduler
from serving.node.server import start
from serving.node.tls import Tls


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m serving.node")
    parser.add_argument("--name", required=True)
    parser.add_argument("--listen", default="127.0.0.1:7001")
    manifest_group = parser.add_mutually_exclusive_group(required=True)
    manifest_group.add_argument("--serving-manifest", type=Path, help="local JSON manifest")
    manifest_group.add_argument("--ssm-manifest", action="store_true", help="read /medweave/serving/manifest from SSM")
    parser.add_argument("--aws-region", help="region for SSM when --ssm-manifest is used")
    parser.add_argument("--manifest-poll-seconds", type=float, default=30.0)
    parser.add_argument("--authority", type=Path, required=True)
    parser.add_argument("--cert", type=Path, required=True)
    parser.add_argument("--key", type=Path, required=True)
    parser.add_argument("--capacity", type=int, default=4, help="requests run at once")
    parser.add_argument("--max-queue", type=int, default=32, help="requests allowed to wait")
    parser.add_argument("--reserve-critical-slots", type=int, help="slots kept available for critical models")
    parser.add_argument(
        "--site-cap", action="append", default=[], metavar="CLASS=COUNT", help="per-hospital in-flight cap by effective request class; repeatable"
    )
    parser.add_argument(
        "--deadline-floor", action="append", default=[], metavar="RELEASE=SECONDS", help="measured warm p95 per release; repeatable"
    )
    parser.add_argument("--deadline-margin", type=float, default=0.2, help="safety margin added to each measured floor")
    parser.add_argument("--peer", action="append", default=[], metavar="NAME=HOST:PORT", help="a neighbouring node; repeatable")
    parser.add_argument("--peer-cert", type=Path, help="this node's peer certificate (python -m serving.pki issue-peer)")
    parser.add_argument("--peer-key", type=Path)
    parser.add_argument("--report-interval", type=float, default=1.0, help="seconds between reads of neighbours' load")
    parser.add_argument("--forward-margin", type=float, default=0.02, help="seconds a neighbour must beat this node by")
    parser.add_argument("--max-forwards", type=int, default=8, help="requests handed to neighbours at once")
    deny_group = parser.add_mutually_exclusive_group()
    deny_group.add_argument("--deny-list", type=Path, help="text file of denied device certificate SHA-256 fingerprints")
    deny_group.add_argument("--ssm-deny-list", action="store_true", help="read /medweave/serving/deny-list from SSM")
    args = parser.parse_args(argv)
    if args.peer and not (args.peer_cert and args.peer_key):
        parser.error("--peer needs --peer-cert and --peer-key")
    source = SsmSource(region=args.aws_region) if args.ssm_manifest else FileSource(args.serving_manifest)
    catalog = Catalog(source=source, poll_seconds=args.manifest_poll_seconds)
    try:
        site_caps = {RequestClass(name): int(value) for name, value in (pair.split("=", 1) for pair in args.site_cap)}
        deadline_floor = {release: float(value) for release, value in (pair.split("=", 1) for pair in args.deadline_floor)}
    except (ValueError, TypeError) as error:
        parser.error(f"invalid admission setting: {error}")
    try:
        reserve_critical = args.reserve_critical_slots
        if reserve_critical is None:
            reserve_critical = int(args.capacity > 1)
        policy = Policy(
            capacity=args.capacity,
            max_queue=args.max_queue,
            reserve_critical_slots=reserve_critical,
            site_caps=site_caps,
            deadline_floor=deadline_floor,
            deadline_margin=args.deadline_margin,
        )
    except ValueError as error:
        parser.error(f"invalid admission policy: {error}")
    scheduler = Scheduler(policy, weight=catalog.weight)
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
    deny_source = SsmTextSource(region=args.aws_region) if args.ssm_deny_list else None
    deny_list = DenyList(args.deny_list, source=deny_source)
    server, port = start(args.name, catalog, OwnWorkers(), args.listen, tls, scheduler, peers, deny_list=deny_list)
    print(f"node {args.name} listening on port {port}", flush=True)
    try:
        server.wait_for_termination()
    except KeyboardInterrupt:
        server.stop(grace=2).wait()
    finally:
        if peers is not None:
            peers.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
