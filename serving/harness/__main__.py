"""`python -m serving.harness <scenario> [--out FOLDER] [--option key=value ...]` runs one experiment against a
cluster of real processes on this machine and prints a table; `list` shows the scenarios."""

import argparse
import shutil
import tempfile
from collections.abc import Sequence
from pathlib import Path

from serving.harness.report import render, write
from serving.harness.scenarios import SCENARIOS


def parse_option(text: str) -> tuple[str, float | bool]:
    key, _, value = text.partition("=")
    if value in ("true", "false"):
        return key, value == "true"
    return key, float(value)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m serving.harness")
    parser.add_argument("scenario", choices=[*SCENARIOS, "list"])
    parser.add_argument("--out", type=Path, help="where to write the report (default: a temporary folder)")
    parser.add_argument("--option", action="append", default=[], metavar="KEY=VALUE", help="e.g. rate=50, duration=30")
    args = parser.parse_args(argv)
    if args.scenario == "list":
        for name, run in SCENARIOS.items():
            print(f"{name}: {(run.__doc__ or '').strip().splitlines()[0]}")
        return 0
    folder = args.out or Path(tempfile.mkdtemp(prefix="medweave-harness-"))
    work = folder / "work" / args.scenario
    shutil.rmtree(work, ignore_errors=True)  # a run starts from nothing: new certificates, new release
    report = SCENARIOS[args.scenario](work, dict(parse_option(text) for text in args.option))
    print(render(report))
    print(f"report: {write(report, folder)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
