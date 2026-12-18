"""Serve the Observatory: `python -m observatory [--port 8090] [--build] [--cloud]`, then open http://127.0.0.1:8090."""

import argparse
import os
import subprocess
from pathlib import Path

import uvicorn

WEB = Path(__file__).resolve().parent / "web"


def build() -> None:
    npm = "npm.cmd" if os.name == "nt" else "npm"
    subprocess.run([npm, "install", "--no-audit", "--no-fund"], cwd=WEB, check=True)
    subprocess.run([npm, "run", "build"], cwd=WEB, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="MedWeave Observatory")
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--build", action="store_true", help="rebuild the web page first")
    parser.add_argument("--cloud", action="store_true", help="also read the AWS deployment over SSM (AWS_PROFILE, else medweave)")
    args = parser.parse_args()
    if args.cloud:
        os.environ["MEDWEAVE_CLOUD"] = "1"
    if args.build or not (WEB / "dist" / "index.html").exists():
        print("Building the web page…")
        build()
    print(f"MedWeave Observatory: http://127.0.0.1:{args.port}")
    uvicorn.run("observatory.app:app", host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
