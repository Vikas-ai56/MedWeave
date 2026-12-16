"""`python -m serving.worker <release folder>` or `--release-store <folder>` serves Backbone releases over HTTP."""

import argparse
import os
from collections.abc import Sequence
from pathlib import Path

import uvicorn

from serving.worker.app import create_app, create_multi_app


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m serving.worker")
    parser.add_argument("release", type=Path, nargs="?")
    parser.add_argument("--release-store", type=Path, help="directory of installed <release-id>/ folders; serves them all")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8100)
    parser.add_argument("--worker-key", help="shared secret used by the regional node")
    args = parser.parse_args(argv)
    if (args.release is None) == (args.release_store is None):
        parser.error("provide exactly one release folder or --release-store")
    worker_key = args.worker_key if args.worker_key is not None else os.environ.get("MEDWEAVE_WORKER_KEY")
    app = create_multi_app(args.release_store, worker_key) if args.release_store else create_app(args.release, worker_key)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning", access_log=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
