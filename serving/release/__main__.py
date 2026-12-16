"""`python -m serving.release assemble <release> --criticality <class>` writes `<release>/release.json`."""

import argparse
import os
import tempfile
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path

from serving.contract import Criticality, ServedRelease, ServingManifest
from serving.release.assemble import assemble
from serving.release.ssm import SsmManifestStore
from serving.release.transitions import expire, publish, withdraw
from serving.release.verify import verify_worker


def write_manifest(path: Path, manifest: ServingManifest) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = manifest.model_dump_json(indent=2) + "\n"
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as output:
            output.write(payload)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def add_manifest_source(parser: argparse.ArgumentParser) -> None:
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--manifest", type=Path, help="local serving manifest JSON")
    source.add_argument("--ssm", action="store_true", help="read and write /medweave/serving/manifest in SSM")
    parser.add_argument("--region", help="AWS region for SSM")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m serving.release")
    commands = parser.add_subparsers(dest="command", required=True)
    assemble_command = commands.add_parser("assemble", help="Build release.json from the cards and parity reports")
    assemble_command.add_argument("release", type=Path)
    assemble_command.add_argument("--criticality", choices=[level.value for level in Criticality], required=True)
    publish_command = commands.add_parser("publish", help="Publish a release in a local serving manifest")
    publish_command.add_argument("model")
    publish_command.add_argument("release", type=Path, nargs="?", help="optional JSON object containing a ServedRelease")
    publish_command.add_argument("--release-folder", type=Path, required=True, help="release folder with smoke.npz")
    publish_command.add_argument("--worker-url", help="deployed worker URL; defaults to worker_url in the release JSON")
    publish_command.add_argument("--verify-url", help="temporary URL used only for smoke verification, e.g. an SSM port-forward tunnel")
    publish_command.add_argument("--handover-seconds", type=float, default=86400)
    add_manifest_source(publish_command)
    verify_command = commands.add_parser("verify-worker", help="Health-check and smoke-test a running worker")
    verify_command.add_argument("release_folder", type=Path)
    verify_command.add_argument("worker_url")
    withdraw_command = commands.add_parser("withdraw", help="Withdraw the latest release for a model")
    withdraw_command.add_argument("model")
    add_manifest_source(withdraw_command)
    expire_command = commands.add_parser("expire", help="Expire elapsed previous releases")
    add_manifest_source(expire_command)
    status_command = commands.add_parser("status", help="Print the current local serving manifest")
    add_manifest_source(status_command)
    args = parser.parse_args(argv)
    if args.command == "verify-worker":
        verify_worker(
            args.release_folder,
            args.worker_url,
            worker_key=os.environ.get("MEDWEAVE_WORKER_KEY"),
            proxy_token=os.environ.get("MEDWEAVE_MODAL_PROXY_TOKEN"),
        )
        print("worker health and 16 smoke cases passed")
        return 0
    if args.command == "assemble":
        manifest = assemble(args.release, Criticality(args.criticality), datetime.now(UTC))
        (args.release / "release.json").write_text(manifest.model_dump_json(indent=2) + "\n")
        sites = sorted({card.site_id for card in manifest.heads})
        print(f"release {manifest.release_id[:12]} of {manifest.model.model_name}: sites {', '.join(sites)}")
        return 0
    store = SsmManifestStore(region=args.region) if args.ssm else None
    manifest = (
        store.load(allow_missing=args.command == "publish")
        if store is not None
        else ServingManifest.model_validate_json(args.manifest.read_text())
    )
    if args.command == "publish":
        from serving.artifacts import read_release

        release_manifest = read_release(args.release_folder)
        if release_manifest.model.model_name != args.model:
            raise ValueError("served release belongs to another model")
        if args.release is not None:
            release = ServedRelease.model_validate_json(args.release.read_text())
            if release.release_id != release_manifest.release_id:
                raise ValueError("served release id does not match the release folder")
            if release.contract != release_manifest.contract:
                raise ValueError("served release contract does not match the release folder")
            worker_url = args.worker_url or str(release.worker_url)
        else:
            if args.worker_url is None:
                raise ValueError("--worker-url is required when no ServedRelease JSON is provided")
            release = ServedRelease(
                release_id=release_manifest.release_id,
                contract=release_manifest.contract,
                site_ids=tuple(sorted({card.site_id for card in release_manifest.heads})),
                worker_url=args.worker_url,
            )
            worker_url = args.worker_url
        verify_worker(
            args.release_folder,
            args.verify_url or worker_url,
            worker_key=os.environ.get("MEDWEAVE_WORKER_KEY"),
            proxy_token=os.environ.get("MEDWEAVE_MODAL_PROXY_TOKEN"),
        )
        updated = publish(
            manifest,
            args.model,
            release,
            timedelta(seconds=args.handover_seconds),
            criticality=release_manifest.model.criticality,
        )
    elif args.command == "withdraw":
        updated = withdraw(manifest, args.model)
    elif args.command == "expire":
        updated = expire(manifest)
    else:
        if store is None:
            print(manifest.model_dump_json(indent=2))
        else:
            import json

            print(json.dumps({"manifest": manifest.model_dump(mode="json"), "history": store.history()}, indent=2))
        return 0
    if store is not None:
        version = store.save(updated)
        print(f"serving manifest SSM version {version}")
        return 0
    write_manifest(args.manifest, updated)
    print(f"serving manifest version {updated.version}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
