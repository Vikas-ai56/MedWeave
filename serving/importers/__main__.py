"""`python -m serving.importers import-backbone …` and `import-plugs …`; exits 1 when parity fails."""

import argparse
from collections.abc import Sequence
from pathlib import Path

from serving.importers.adapters import find_adapter
from serving.importers.pipeline import import_backbone, import_plugs


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m serving.importers")
    commands = parser.add_subparsers(dest="command", required=True)
    backbone = commands.add_parser("import-backbone", help="MedWeave: export the Backbone into a release folder")
    backbone.add_argument("--adapter", required=True)
    backbone.add_argument("--model", required=True)
    backbone.add_argument("--checkpoint", type=Path, required=True)
    backbone.add_argument("--release", type=Path, required=True)
    plugs = commands.add_parser("import-plugs", help="A hospital: export its Heads and Tails and check parity")
    plugs.add_argument("--adapter", required=True)
    plugs.add_argument("--site", required=True)
    plugs.add_argument("--checkpoint", type=Path, required=True)
    plugs.add_argument("--backbone-checkpoint", type=Path, required=True)
    plugs.add_argument("--data", type=Path, required=True)
    plugs.add_argument("--release", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    adapter = find_adapter(args.adapter)
    if args.command == "import-backbone":
        card = import_backbone(adapter, args.model, args.checkpoint, args.release)
        print(f"Backbone {card.onnx_sha256[:12]} written to {args.release}")
        return 0
    report = import_plugs(adapter, args.site, args.checkpoint, args.backbone_checkpoint, args.data, args.release)
    for check in report.checks:
        print(
            f"{args.site} {check.head_name} → {check.tail_name}: {check.samples} samples, "
            f"max difference {max(check.max_abs_diff.values()):.2e}, label agreement {check.label_agreement}"
        )
    print("parity passed" if report.passed else "parity FAILED")
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
