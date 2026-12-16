"""`python -m serving.importers import-backbone …` and `import-plugs …`; `--format` picks the file format
(default onnx). `import-plugs` needs `--training-accuracy`, the test accuracy the training run recorded for the
site. Exits 1 when parity or the accuracy check fails."""

import argparse
from collections.abc import Sequence
from pathlib import Path

from serving.contract import FileFormat, ParityCheck
from serving.importers.adapters import find_adapter
from serving.importers.pipeline import import_backbone, import_plugs


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m serving.importers")
    commands = parser.add_subparsers(dest="command", required=True)
    backbone = commands.add_parser("import-backbone", help="MedWeave: export the Backbone and check it")
    plugs = commands.add_parser("import-plugs", help="A hospital: export its Heads and Tails and check them")
    for command in (backbone, plugs):
        command.add_argument("--adapter", required=True)
        command.add_argument("--format", choices=[item.value for item in FileFormat], default=FileFormat.ONNX.value)
        command.add_argument("--checkpoint", type=Path, required=True)
        command.add_argument("--release", type=Path, required=True)
    backbone.add_argument("--model", required=True)
    backbone.add_argument("--max-batch", type=int, default=1, help="most requests the Backbone file runs at once (ONNX only)")
    plugs.add_argument("--site", required=True)
    plugs.add_argument("--backbone-checkpoint", type=Path, required=True)
    plugs.add_argument("--data", type=Path, required=True)
    plugs.add_argument("--training-accuracy", type=float, required=True, help="the site's test accuracy as training recorded it")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    adapter = find_adapter(args.adapter)
    file_format = FileFormat(args.format)
    if args.command == "import-backbone":
        report = import_backbone(
            adapter,
            file_format=file_format,
            model_name=args.model,
            checkpoint=args.checkpoint,
            release=args.release,
            max_batch=args.max_batch,
        )
        print(f"Backbone {report.backbone_sha256[:12]} ({file_format}): {summary(report.check)}")
    else:
        report = import_plugs(
            adapter,
            file_format=file_format,
            site_id=args.site,
            checkpoint=args.checkpoint,
            backbone_checkpoint=args.backbone_checkpoint,
            data=args.data,
            release=args.release,
            training_accuracy=args.training_accuracy,
        )
        for pair in report.pairs:
            print(f"{args.site} {pair.head_name} → {pair.tail_name} ({file_format}): {summary(pair.check)}")
            print(f"  served accuracy {pair.check.accuracy}, training recorded {pair.training_accuracy:.4f}")
    print("checks passed" if report.passed else "checks FAILED")
    return 0 if report.passed else 1


def summary(check: ParityCheck) -> str:
    return (
        f"{check.samples} samples, max difference {max(check.max_abs_diff.values()):.2e}, "
        f"label agreement {check.label_agreement}"
    )


if __name__ == "__main__":
    raise SystemExit(main())
