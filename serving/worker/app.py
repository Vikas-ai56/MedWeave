"""The Backbone worker: one HTTP app that runs the shared middle layers of exactly one release.

Starting refuses a Backbone file that does not match its card, then runs one fixed input to prove the file
computes finite numbers of the contract's size (and, for a file made to run several requests at once, that
a full group gives the same numbers as the same requests one by one); only then is the worker ready. A request names its release
and must match the one served (409), carry exactly the contract's tensors (400), and arrive while the worker
is ready (503). Requests that arrive together are run together, up to the card's `max_batch` (see
batching.py). The worker keeps no tensor, logs none and holds no state between requests, so any worker of
a release can serve any request and a retry is safe. Parity with training was proved when the release was
made; the file's SHA-256 ties this file to that proof. Design: docs/inference/03-deployed-path.md.
"""

import hmac
import json
import logging
import threading
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse
from google.protobuf.message import DecodeError
from starlette.concurrency import run_in_threadpool

from serving.artifacts import Runner, read_backbone, read_release
from serving.wire import inference_pb2 as pb
from serving.wire.messages import make_reply
from serving.wire.tensor_bytes import TensorSizeError, from_bytes, to_bytes
from serving.worker.batching import Batcher

PROTOBUF = "application/x-protobuf"
GROUPING_TOLERANCE = 1e-4
logger = logging.getLogger("medweave.worker")
logger.setLevel(logging.INFO)


class WorkerStartError(RuntimeError):
    pass


class Counter:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.active = 0
        self.served = 0

    def enter(self) -> None:
        with self.lock:
            self.active += 1

    def leave(self, ok: bool) -> None:
        with self.lock:
            self.active -= 1
            self.served += int(ok)

    def snapshot(self) -> tuple[int, int]:
        with self.lock:
            return self.active, self.served


def create_app(release_folder: Path, worker_key: str | None = None) -> FastAPI:
    manifest = read_release(release_folder)
    backbone = read_backbone(release_folder, manifest)
    max_batch = manifest.backbone.max_batch
    self_test(backbone, max_batch)
    counter = Counter()
    batcher = Batcher(backbone, max_batch)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield
        batcher.close()

    app = FastAPI(
        title="MedWeave Backbone worker", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan
    )

    def refuse(status: int, reason: str) -> Response:
        return JSONResponse({"error": reason}, status_code=status)

    @app.get("/v1/status")
    def status() -> dict[str, object]:
        active, served = counter.snapshot()
        groups = batcher.stats()
        return {
            "ready": True,
            "model_name": manifest.model.model_name,
            "release_id": manifest.release_id,
            "active": active,
            "served": served,
            "max_batch": max_batch,
            "runs": groups.runs,
            "largest_batch": groups.largest,
        }

    @app.get("/healthz")
    def healthz() -> dict[str, object]:
        # create_app only returns after the release is verified and the warm-up passes.
        return {"ready": True, "release_id": manifest.release_id}

    @app.post("/v1/forward")
    async def forward(http_request: Request) -> Response:
        request_id = ""
        body_size = 0
        if worker_key is not None and not hmac.compare_digest(
            http_request.headers.get("x-medweave-worker-key", ""), worker_key
        ):
            response = refuse(401, "worker authentication failed")
            log_request(request_id, response.status_code, body_size)
            return response
        max_request_bytes = sum(spec.nbytes for spec in manifest.contract.inputs) + 1024
        body = bytearray()
        async for chunk in http_request.stream():
            if len(body) + len(chunk) > max_request_bytes:
                response = refuse(400, "request exceeds the release size limit")
                log_request(request_id, response.status_code, len(body) + len(chunk))
                return response
            body.extend(chunk)
        body_size = len(body)
        request = pb.ForwardRequest()
        try:
            request.ParseFromString(body)
        except DecodeError:
            response = refuse(400, "not a ForwardRequest")
            log_request(request_id, response.status_code, body_size)
            return response
        request_id = request.request_id
        response, compute_ms = await run_in_threadpool(run, request)
        log_request(request_id, response.status_code, body_size, compute_ms)
        return response

    def log_request(request_id: str, status: int, body_size: int, compute_ms: float = 0.0) -> None:
        logger.info(
            json.dumps(
                {
                    "request_id": request_id,
                    "status": status,
                    "bytes": body_size,
                    "compute_ms": round(compute_ms, 3),
                },
                separators=(",", ":"),
            )
        )

    def run(request: pb.ForwardRequest) -> tuple[Response, float]:
        if request.release_id != manifest.release_id:
            return refuse(409, "this worker serves another release"), 0.0
        try:
            arrays = from_bytes(request.tensors, manifest.contract.inputs)
        except TensorSizeError as error:
            return refuse(400, str(error)), 0.0
        counter.enter()
        ok = False
        try:
            compute_started = time.perf_counter()
            outputs = batcher.run(arrays)
            compute_ms = (time.perf_counter() - compute_started) * 1000
            reply = make_reply(request, to_bytes(outputs, manifest.contract.outputs))
            ok = True
        finally:
            counter.leave(ok)
        return Response(reply.SerializeToString(), media_type=PROTOBUF), compute_ms

    return app


def create_multi_app(release_store: Path, worker_key: str | None = None) -> FastAPI:
    """Serve every verified release installed under a store root at one stable local worker URL.

    A release folder can also be passed directly. This lets an EC2 node keep the current and outgoing
    releases loaded during a handover without assigning a different port to each model version.
    """
    folders = [release_store] if (release_store / "release.json").is_file() else sorted(
        path for path in release_store.iterdir() if path.is_dir() and (path / "release.json").is_file()
    ) if release_store.is_dir() else []
    if not folders:
        raise WorkerStartError(f"no installed releases found in {release_store}")
    releases = {}
    batchers = {}
    for folder in folders:
        manifest = read_release(folder)
        if manifest.release_id in releases:
            raise WorkerStartError(f"release {manifest.release_id} is installed more than once")
        backbone = read_backbone(folder, manifest)
        self_test(backbone, manifest.backbone.max_batch)
        releases[manifest.release_id] = (manifest, backbone)
        batchers[manifest.release_id] = Batcher(backbone, manifest.backbone.max_batch)
    max_request_bytes = max(sum(spec.nbytes for spec in manifest.contract.inputs) + 1024 for manifest, _ in releases.values())
    counter = Counter()

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield
        for batcher in batchers.values():
            batcher.close()

    app = FastAPI(title="MedWeave Backbone workers", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)

    def refuse(status: int, reason: str) -> Response:
        return JSONResponse({"error": reason}, status_code=status)

    @app.get("/healthz")
    def healthz() -> dict[str, object]:
        return {"ready": True, "release_ids": sorted(releases)}

    @app.get("/v1/status")
    def status() -> dict[str, object]:
        active, served = counter.snapshot()
        return {
            "ready": True,
            "release_ids": sorted(releases),
            "active": active,
            "served": served,
            "max_batch": {release_id: manifest.backbone.max_batch for release_id, (manifest, _) in releases.items()},
        }

    @app.post("/v1/forward")
    async def forward(http_request: Request) -> Response:
        request_id = ""
        if worker_key is not None and not hmac.compare_digest(
            http_request.headers.get("x-medweave-worker-key", ""), worker_key
        ):
            response = refuse(401, "worker authentication failed")
            log_multi_request(request_id, response.status_code, 0)
            return response
        body = bytearray()
        async for chunk in http_request.stream():
            if len(body) + len(chunk) > max_request_bytes:
                response = refuse(400, "request exceeds the installed release size limit")
                log_multi_request(request_id, response.status_code, len(body) + len(chunk))
                return response
            body.extend(chunk)
        request = pb.ForwardRequest()
        try:
            request.ParseFromString(body)
        except DecodeError:
            response = refuse(400, "not a ForwardRequest")
            log_multi_request(request_id, response.status_code, len(body))
            return response
        request_id = request.request_id
        loaded = releases.get(request.release_id)
        if loaded is None:
            response = refuse(409, "this worker does not have the requested release installed")
            log_multi_request(request_id, response.status_code, len(body))
            return response
        manifest, _ = loaded
        if len(body) > sum(spec.nbytes for spec in manifest.contract.inputs) + 1024:
            response = refuse(400, "request exceeds the release size limit")
            log_multi_request(request_id, response.status_code, len(body))
            return response
        response, compute_ms = await run_in_threadpool(run_multi, request, manifest)
        log_multi_request(request_id, response.status_code, len(body), compute_ms)
        return response

    def run_multi(request: pb.ForwardRequest, manifest) -> tuple[Response, float]:
        try:
            arrays = from_bytes(request.tensors, manifest.contract.inputs)
        except TensorSizeError as error:
            return refuse(400, str(error)), 0.0
        counter.enter()
        ok = False
        try:
            compute_started = time.perf_counter()
            outputs = batchers[manifest.release_id].run(arrays)
            compute_ms = (time.perf_counter() - compute_started) * 1000
            reply = make_reply(request, to_bytes(outputs, manifest.contract.outputs))
            ok = True
        finally:
            counter.leave(ok)
        return Response(reply.SerializeToString(), media_type=PROTOBUF), compute_ms

    return app


def log_multi_request(request_id: str, status: int, body_size: int, compute_ms: float = 0.0) -> None:
    logger.info(
        json.dumps(
            {"request_id": request_id, "status": status, "bytes": body_size, "compute_ms": round(compute_ms, 3)},
            separators=(",", ":"),
        )
    )


def self_test(backbone: Runner, max_batch: int = 1) -> None:
    generator = np.random.default_rng(0)
    arrays = {
        spec.name: generator.standard_normal(spec.shape).astype(np.float32) for spec in backbone.inputs
    }
    outputs = backbone.run(arrays)
    for spec in backbone.outputs:
        result = outputs[spec.name]
        if result.shape != spec.shape or not np.isfinite(result).all():
            raise WorkerStartError(f"the Backbone's output {spec.name} is not finite numbers of shape {spec.shape}")
    if max_batch > 1:
        check_grouping(backbone, max_batch, generator)


def check_grouping(backbone: Runner, size: int, generator: np.random.Generator) -> None:
    singles = [
        {spec.name: generator.standard_normal(spec.shape).astype(np.float32) for spec in backbone.inputs}
        for _ in range(size)
    ]
    together = backbone.run({spec.name: np.concatenate([single[spec.name] for single in singles]) for spec in backbone.inputs})
    for row, single in enumerate(singles):
        alone = backbone.run(single)
        for spec in backbone.outputs:
            difference = float(np.max(np.abs(together[spec.name][row : row + 1] - alone[spec.name])))
            if together[spec.name].shape[0] != size or difference > GROUPING_TOLERANCE:
                raise WorkerStartError(
                    f"{size} requests run together give different numbers from the same requests one by one "
                    f"(output {spec.name}, difference {difference:.2g})"
                )
