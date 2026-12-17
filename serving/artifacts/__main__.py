"""Publish or install generic model release artifacts in S3.

``python -m serving.artifacts publish <release-folder> --bucket <bucket>`` uploads the shared Backbone
and release cards, plus site-scoped plug files. ``install`` downloads only the shared files and one site's
plugs into a local content-addressed release directory.
"""

import argparse
from collections.abc import Sequence
from pathlib import Path

from serving.artifacts.regional import RegionalArtifactStore
from serving.artifacts.registry import S3ArtifactStore


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m serving.artifacts")
    commands = parser.add_subparsers(dest="command", required=True)
    publish = commands.add_parser("publish", help="upload a verified release to the S3 model store")
    publish.add_argument("release_folder", type=Path)
    publish.add_argument("--layout", type=Path, help="JSON map of existing regional shared/private buckets")
    install = commands.add_parser("install", help="install a release and one site's private plugs from S3")
    install.add_argument("model_name")
    install.add_argument("release_id")
    install.add_argument("--store-root", type=Path, required=True)
    install.add_argument("--layout", type=Path, help="use the existing regional shared/private bucket layout")
    install.add_argument("--region-id", help="AWS region code selecting the regional shared bucket")
    install.add_argument("--site-id", help="download this site's private Head/Tail files; omit on Backbone workers")
    for command in (publish, install):
        command.add_argument("--bucket", help="single-bucket compatibility mode")
        command.add_argument("--prefix", default="medweave/inference")
        command.add_argument("--region")
        command.add_argument("--kms-key-id")
    args = parser.parse_args(argv)
    if args.command == "publish":
        if args.layout is not None:
            store = RegionalArtifactStore.from_layout_file(args.layout)
            index = store.publish(args.release_folder)
            print(f"published {index['model_name']} release {index['release_id']} to existing regional buckets")
        else:
            if not args.bucket:
                parser.error("--bucket is required unless --layout is supplied")
            store = S3ArtifactStore(args.bucket, args.prefix, args.region, kms_key_id=args.kms_key_id)
            index = store.publish(args.release_folder)
            print(f"published {index['model_name']} release {index['release_id']} to s3://{args.bucket}/{args.prefix}")
    else:
        if args.layout is not None:
            if args.region_id is None:
                parser.error("--region-id is required with --layout")
            store = RegionalArtifactStore.from_layout_file(args.layout)
            folder = store.install(args.model_name, args.release_id, args.region_id, args.store_root, args.site_id)
            target = f"{args.site_id} plug files" if args.site_id else "shared Backbone files"
            print(f"installed {args.model_name} release {args.release_id} ({target}) at {folder}")
        else:
            if not args.bucket:
                parser.error("--bucket is required unless --layout is supplied")
            store = S3ArtifactStore(args.bucket, args.prefix, args.region, kms_key_id=args.kms_key_id)
            if args.site_id is None:
                parser.error("site id is required without --layout")
            folder = store.install(args.model_name, args.release_id, args.site_id, args.store_root)
            print(f"installed {args.model_name} release {args.release_id} for {args.site_id} at {folder}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
