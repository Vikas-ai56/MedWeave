"""`python -m serving.pki init|issue-node|issue-peer|issue-device <authority folder> ...` writes PEM files under the folder."""

import argparse
from collections.abc import Sequence
from pathlib import Path

from cryptography import x509
from cryptography.hazmat.primitives import hashes

from serving.pki.authority import create_authority, issue_device, issue_node, issue_peer


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m serving.pki")
    commands = parser.add_subparsers(dest="command", required=True)
    init = commands.add_parser("init", help="Create the authority (ca.crt, ca.key)")
    init.add_argument("authority", type=Path)
    node = commands.add_parser("issue-node", help="Issue a server certificate for a regional node")
    node.add_argument("authority", type=Path)
    node.add_argument("name")
    node.add_argument("--host", action="append", required=True, help="DNS name or IP address; repeatable")
    peer = commands.add_parser("issue-peer", help="Issue the client certificate a node shows to its neighbours")
    peer.add_argument("authority", type=Path)
    peer.add_argument("name")
    device = commands.add_parser("issue-device", help="Issue a client certificate naming one hospital")
    device.add_argument("authority", type=Path)
    device.add_argument("site_id")
    device.add_argument("device_id", nargs="?")
    args = parser.parse_args(argv)
    if args.command == "init":
        create_authority(args.authority)
        print(f"authority written to {args.authority}")
    elif args.command == "issue-node":
        certificate, key = issue_node(args.authority, args.name, args.host)
        print(f"node {args.name}: {certificate}, {key}")
    elif args.command == "issue-peer":
        certificate, key = issue_peer(args.authority, args.name)
        print(f"peer {args.name}: {certificate}, {key}")
    else:
        certificate, key = issue_device(args.authority, args.site_id, args.device_id)
        fingerprint = x509.load_pem_x509_certificate(certificate.read_bytes()).fingerprint(hashes.SHA256()).hex()
        print(f"device {args.site_id}/{args.device_id or args.site_id}: {certificate}, {key}, SHA-256 {fingerprint}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
