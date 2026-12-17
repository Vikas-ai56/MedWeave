"""Deploy one release as a persistent Modal Server.

The Modal SDK is intentionally imported only here. This module creates a Server (not a Function),
packages only the release manifest and Backbone, and starts the existing worker HTTP app on 0.0.0.0.
It performs no deployment unless invoked with ``python -m serving.providers.modal_server``.
"""

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from serving.artifacts import read_release
from serving.contract import Criticality, FileFormat, part_file_name

REMOTE_ROOT = Path("/opt/medweave")
REMOTE_RELEASE = REMOTE_ROOT / "release"
PORT = 8000


@dataclass(frozen=True)
class ModalConfig:
    release_folder: Path
    region: str
    secret_name: str
    cpu: float
    memory: int
    max_concurrency: int
    target_concurrency: float
    min_containers: int
    max_containers: int
    gpu: str | None = None


def app_name(model_name: str, release_id: str) -> str:
    safe_model = re.sub(r"[^a-z0-9-]+", "-", model_name.lower()).strip("-") or "model"
    return f"medweave-{safe_model}-{release_id[:10]}"


def validate_release(folder: Path) -> tuple[Any, Path]:
    manifest = read_release(folder)
    if manifest.backbone.file_format is not FileFormat.ONNX:
        raise ValueError("the Modal worker image currently supports ONNX releases only")
    backbone = folder / part_file_name("backbone", manifest.backbone.file_format)
    if not backbone.is_file():
        raise FileNotFoundError(f"release Backbone is missing: {backbone}")
    return manifest, backbone


def build_app(config: ModalConfig):
    """Build the Modal App objects; kept separate so configuration can be checked without deployment."""
    import modal

    manifest, backbone = validate_release(config.release_folder)
    if config.max_concurrency < 1 or config.target_concurrency <= 0:
        raise ValueError("target and maximum concurrency must be positive")
    if config.max_concurrency < config.target_concurrency:
        raise ValueError("max concurrency must be greater than or equal to target concurrency")
    if config.min_containers < 0 or config.max_containers < max(1, config.min_containers):
        raise ValueError("container bounds are invalid")

    serving_dir = Path(__file__).resolve().parents[1]
    requirements_name = "worker-gpu.txt" if config.gpu else "worker.txt"
    requirements = serving_dir / "requirements" / requirements_name
    image = (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install_from_requirements(str(requirements))
        .add_local_dir(str(serving_dir), remote_path=str(REMOTE_ROOT / "serving"))
        .add_local_file(str(config.release_folder / "release.json"), remote_path=str(REMOTE_RELEASE / "release.json"))
        .add_local_file(str(backbone), remote_path=str(REMOTE_RELEASE / backbone.name))
        .env(
            {
                "PYTHONPATH": str(REMOTE_ROOT),
                "MEDWEAVE_RELEASE_DIR": str(REMOTE_RELEASE),
                "MEDWEAVE_ONNX_PROVIDER": "CUDAExecutionProvider" if config.gpu else "CPUExecutionProvider",
            }
        )
    )
    secret = modal.Secret.from_name(config.secret_name)
    app = modal.App(app_name(manifest.model.model_name, manifest.release_id))

    @app.server(
        image=image,
        secrets=[secret],
        gpu=config.gpu,
        cpu=config.cpu,
        memory=config.memory,
        target_concurrency=config.target_concurrency,
        max_concurrency=config.max_concurrency,
        min_containers=config.min_containers,
        max_containers=config.max_containers,
        startup_timeout=300,
        port=PORT,
        unauthenticated=False,
        routing_region=config.region,
        enable_memory_snapshot=False,
        exit_grace_period=30,
        name="backbone",
    )
    class BackboneServer:
        @modal.enter()
        def start(self) -> None:
            import os
            import subprocess

            if not os.environ.get("MEDWEAVE_WORKER_KEY"):
                raise RuntimeError("Modal secret is missing MEDWEAVE_WORKER_KEY")
            self.process = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "serving.worker",
                    str(REMOTE_RELEASE),
                    "--host",
                    "0.0.0.0",
                    "--port",
                    str(PORT),
                ],
                cwd=str(REMOTE_ROOT),
            )

        @modal.exit()
        def stop(self) -> None:
            import subprocess

            if self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait(timeout=5)

    return app, manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Deploy a MedWeave Backbone as a Modal Server")
    parser.add_argument("release", type=Path)
    parser.add_argument("--region", default="us-east")
    parser.add_argument("--secret", default="medweave-serving-worker")
    parser.add_argument("--cpu", type=float, default=2)
    parser.add_argument("--memory", type=int, default=4096)
    parser.add_argument("--target-concurrency", type=float, default=8)
    parser.add_argument("--max-concurrency", type=int, default=16)
    parser.add_argument("--min-containers", type=int)
    parser.add_argument("--max-containers", type=int, default=10)
    parser.add_argument("--gpu", help="Modal GPU type, such as L4; leave unset for CPU")
    args = parser.parse_args(argv)
    manifest, _ = validate_release(args.release)
    minimum = args.min_containers
    if minimum is None:
        minimum = 2 if manifest.model.criticality is Criticality.CRITICAL else 0
    config = ModalConfig(
        release_folder=args.release,
        region=args.region,
        secret_name=args.secret,
        cpu=args.cpu,
        memory=args.memory,
        max_concurrency=args.max_concurrency,
        target_concurrency=args.target_concurrency,
        min_containers=minimum,
        max_containers=args.max_containers,
        gpu=args.gpu,
    )
    app, manifest = build_app(config)
    app.deploy()
    import modal

    deployed_name = app_name(manifest.model.model_name, manifest.release_id)
    worker_url = modal.Server.from_name(deployed_name, "backbone").get_url()
    print(f"deployed {manifest.model.model_name} release {manifest.release_id[:12]} at {worker_url}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
