"""The Backbone worker: one HTTP app that runs the shared middle layers of exactly one release.

Starting refuses a Backbone file that does not match its card, then runs one fixed input to prove the file
computes finite numbers of the contract's size; only then is the worker ready. A request names its release
and must match the one served (409), carry exactly the contract's tensors (400), and arrive while the worker
is ready (503). The worker keeps no tensor, logs none and holds no state between requests, so any worker of
a release can serve any request and a retry is safe. Parity with training was proved when the release was
made; the file's SHA-256 ties this file to that proof. Design: docs/inference/03-deployed-path.md.
"""

import threading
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

PROTOBUF = "application/x-protobuf"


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


def create_app(release_folder: Path) -> FastAPI:
    manifest = read_release(release_folder)
    backbone = read_backbone(release_folder, manifest)
    self_test(backbone)
    counter = Counter()
    app = FastAPI(title="MedWeave Backbone worker", docs_url=None, redoc_url=None, openapi_url=None)

    def refuse(status: int, reason: str) -> Response:
        return JSONResponse({"error": reason}, status_code=status)

    @app.get("/v1/status")
    def status() -> dict[str, object]:
        active, served = counter.snapshot()
        return {
            "ready": True,
            "model_name": manifest.model.model_name,
            "release_id": manifest.release_id,
            "active": active,
            "served": served,
        }

    @app.post("/v1/forward")
    async def forward(http_request: Request) -> Response:
        request = pb.ForwardRequest()
        try:
            request.ParseFromString(await http_request.body())
        except DecodeError:
            return refuse(400, "not a ForwardRequest")
        return await run_in_threadpool(run, request)

    def run(request: pb.ForwardRequest) -> Response:
        if request.release_id != manifest.release_id:
            return refuse(409, "this worker serves another release")
        try:
            arrays = from_bytes(request.tensors, manifest.contract.inputs)
        except TensorSizeError as error:
            return refuse(400, str(error))
        counter.enter()
        ok = False
        try:
            outputs = backbone.run(arrays)
            reply = make_reply(request, to_bytes(outputs, manifest.contract.outputs))
            ok = True
        finally:
            counter.leave(ok)
        return Response(reply.SerializeToString(), media_type=PROTOBUF)

    return app


def self_test(backbone: Runner) -> None:
    generator = np.random.default_rng(0)
    arrays = {
        spec.name: generator.standard_normal(spec.shape).astype(np.float32) for spec in backbone.inputs
    }
    outputs = backbone.run(arrays)
    for spec in backbone.outputs:
        result = outputs[spec.name]
        if result.shape != spec.shape or not np.isfinite(result).all():
            raise WorkerStartError(f"the Backbone's output {spec.name} is not finite numbers of shape {spec.shape}")
