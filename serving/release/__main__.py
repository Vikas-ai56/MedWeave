"""`python -m serving.release assemble <release> --criticality <class>` writes `<release>/release.json`."""

import argparse
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from serving.contract import Criticality
from serving.release.assemble import assemble


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m serving.release")
    commands = parser.add_subparsers(dest="command", required=True)
    assemble_command = commands.add_parser("assemble", help="Build release.json from the cards and parity reports")
    assemble_command.add_argument("release", type=Path)
    assemble_command.add_argument("--criticality", choices=[level.value for level in Criticality], required=True)
    args = parser.parse_args(argv)
    manifest = assemble(args.release, Criticality(args.criticality), datetime.now(UTC))
    (args.release / "release.json").write_text(manifest.model_dump_json(indent=2) + "\n")
    sites = sorted({card.site_id for card in manifest.heads})
    print(f"release {manifest.release_id[:12]} of {manifest.model.model_name}: sites {', '.join(sites)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
