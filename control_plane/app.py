"""FastAPI + WebSocket server for the real-time 4-country MedWeave Control Plane."""

from __future__ import annotations

import asyncio
import base64
import csv
import io
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal

from botocore.exceptions import BotoCoreError, ClientError
from fastapi import (
    FastAPI,
    HTTPException,
    Query,
    Request,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from control_plane import aws_ops, inference_ops, registry_ops, training_ops
from control_plane.config import IN_VPC, NODES
from control_plane.events import BUS
from serving.pki.authority import PkiError

WEB_DIST = Path(__file__).resolve().parent / "web" / "dist"

app = FastAPI(title="MedWeave Control Plane", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(ValueError)
async def _value_err_handler(_req: Request, exc: ValueError) -> JSONResponse:
    return JSONResponse(status_code=400, content={"detail": str(exc)})


@app.exception_handler(KeyError)
async def _key_err_handler(_req: Request, exc: KeyError) -> JSONResponse:
    return JSONResponse(status_code=400, content={"detail": f"Missing key: {exc}"})


@app.exception_handler(FileNotFoundError)
async def _not_found_handler(_req: Request, exc: FileNotFoundError) -> JSONResponse:
    return JSONResponse(status_code=404, content={"detail": str(exc)})


@app.exception_handler(RuntimeError)
async def _runtime_err_handler(_req: Request, exc: RuntimeError) -> JSONResponse:
    return JSONResponse(status_code=409, content={"detail": str(exc)})


@app.exception_handler(PkiError)
async def _pki_err_handler(_req: Request, exc: PkiError) -> JSONResponse:
    return JSONResponse(status_code=400, content={"detail": str(exc)})


@app.exception_handler(ClientError)
@app.exception_handler(BotoCoreError)
async def _aws_err_handler(_req: Request, exc: Exception) -> JSONResponse:
    return JSONResponse(status_code=502, content={"detail": str(exc)})


class PowerRequest(BaseModel):
    node: str
    action: str  # start | stop | reboot


class ClusterModeRequest(BaseModel):
    mode: str  # inference | training | stop_all


class TrainingStartRequest(BaseModel):
    run_id: str | None = None
    adapter: str = "v1"
    rounds: int = Field(default=3, ge=1, le=20)
    floor: int = Field(default=3, ge=2, le=4)
    budget: float = Field(default=1.0, ge=0.1)
    noise_std: float = Field(default=0.0, ge=0.0)
    deadline: float = Field(default=60.0, ge=5.0)
    batch_size: int = Field(default=64, ge=8, le=512)
    base_rate: float = Field(default=0.01, gt=0.0)


class PromoteRequest(BaseModel):
    model_name: str
    backbone_checkpoint: str
    plug_checkpoints: dict[str, str] | None = None
    adapter_name: str = "path_cnn_v1-group"
    criticality: str = "high"
    handover_seconds: int = Field(default=300, ge=10, le=86400)


class TransitionRequest(BaseModel):
    action: str  # withdraw | expire | activate
    model_name: str
    release_id: str | None = None
    handover_seconds: int = 300


class IssueCertRequest(BaseModel):
    site_id: str
    device_id: str


class DenyListRequest(BaseModel):
    action: str  # revoke | unblock
    fingerprint: str


class InferRequest(BaseModel):
    site_id: str = "inst-1"
    model_name: str = "pathcnn"
    request_class: str = "urgent"
    sample_index: int = 0
    image_b64: str | None = None


class BatchImage(BaseModel):
    name: str
    data: str


class BatchInferRequest(BaseModel):
    site_id: str = "inst-1"
    model_name: str = "pathcnn"
    request_class: Literal["urgent", "routine", "batch", "mixed"] = "batch"
    concurrency: int = Field(8, ge=1, le=16)
    source: Literal["pathmnist", "upload", "npz"] = "pathmnist"
    start: int = Field(0, ge=0)
    count: int = Field(100, ge=1, le=1000)
    images: list[BatchImage] = Field(default_factory=list, max_length=1000)
    labels_csv: str | None = None
    npz_b64: str | None = None


class BurstRequest(BaseModel):
    site_id: str = "inst-1"
    model_name: str = "pathcnn"
    target_node: str = "mumbai"
    threads: int = Field(default=8, ge=1, le=24)
    duration_s: float = Field(default=4.0, ge=1.0, le=15.0)
    urgent_pct: int = Field(default=20, ge=0, le=100)
    routine_pct: int = Field(default=30, ge=0, le=100)


class DurableSubmitRequest(BaseModel):
    count: int = Field(default=4, ge=1, le=20)
    request_class: str = "routine"
    node_only: str = "mumbai"


class ChaosRequest(BaseModel):
    node: str
    target: str  # worker | gateway | site-agent
    action: str  # stop | start | restart | sigkill | sigstop | sigcont


@app.get("/api/healthz")
def healthz() -> dict[str, Any]:
    return {"ok": True, "in_vpc": IN_VPC, "ts": time.time()}


@app.get("/api/overview")
async def get_overview() -> dict[str, Any]:
    ec2 = await asyncio.to_thread(aws_ops.describe_ec2_states)
    return {
        "in_vpc": IN_VPC,
        "nodes_meta": [asdict(n) for n in NODES],
        "ec2": ec2,
        "recent_events": BUS.recent(limit=60),
    }


@app.get("/api/ec2/states")
async def get_ec2_states() -> dict[str, Any]:
    return await asyncio.to_thread(aws_ops.describe_ec2_states)


@app.post("/api/ec2/power")
async def post_ec2_power(req: PowerRequest) -> dict[str, Any]:
    return await asyncio.to_thread(aws_ops.set_ec2_power, req.node, req.action)


@app.post("/api/cluster/mode")
async def post_cluster_mode(req: ClusterModeRequest) -> dict[str, Any]:
    return await asyncio.to_thread(aws_ops.set_cluster_mode, req.mode)


@app.get("/api/sync")
async def get_sync_audit() -> dict[str, Any]:
    return await asyncio.to_thread(aws_ops.sync_audit)


@app.get("/api/gateways")
async def get_gateways() -> dict[str, Any]:
    return await asyncio.to_thread(inference_ops.probe_gateways_status)


@app.get("/api/training/status")
async def get_training_status() -> dict[str, Any]:
    return await asyncio.to_thread(training_ops.TRAINING.status)


@app.post("/api/training/start")
async def post_training_start(req: TrainingStartRequest) -> dict[str, Any]:
    return await asyncio.to_thread(training_ops.TRAINING.start, req.model_dump())


@app.post("/api/training/stop")
async def post_training_stop() -> dict[str, Any]:
    return await asyncio.to_thread(training_ops.TRAINING.stop)


@app.get("/api/models")
async def get_models() -> dict[str, Any]:
    return await asyncio.to_thread(registry_ops.list_models_and_releases)


@app.post("/api/models/promote")
async def post_models_promote(req: PromoteRequest) -> dict[str, Any]:
    return await asyncio.to_thread(
        registry_ops.promote_checkpoint,
        model_name=req.model_name,
        backbone_checkpoint=req.backbone_checkpoint,
        plug_checkpoints=req.plug_checkpoints,
        adapter_name=req.adapter_name,
        criticality=req.criticality,
        handover_seconds=req.handover_seconds,
    )


@app.post("/api/models/transition")
async def post_models_transition(req: TransitionRequest) -> dict[str, Any]:
    return await asyncio.to_thread(
        registry_ops.transition_model,
        req.action,
        req.model_name,
        req.release_id,
        req.handover_seconds,
    )


@app.get("/api/security/pki")
async def get_security_pki() -> dict[str, Any]:
    return await asyncio.to_thread(registry_ops.list_pki_and_denylist)


@app.post("/api/security/issue")
async def post_security_issue(req: IssueCertRequest) -> dict[str, Any]:
    return await asyncio.to_thread(registry_ops.issue_device_cert, req.site_id, req.device_id)


@app.post("/api/security/denylist")
async def post_security_denylist(req: DenyListRequest) -> dict[str, Any]:
    return await asyncio.to_thread(registry_ops.update_denylist, req.action, req.fingerprint)


@app.get("/api/infer/sample")
async def get_infer_sample(index: int = Query(default=0, ge=0, le=999)) -> dict[str, Any]:
    return await asyncio.to_thread(inference_ops.get_sample_preview, index)


@app.post("/api/infer")
async def post_infer(req: InferRequest) -> dict[str, Any]:
    raw_bytes: bytes | None = None
    if req.image_b64:
        raw = req.image_b64.split(",", 1)[-1].strip()
        raw_bytes = base64.b64decode(raw, validate=True)
    return await asyncio.to_thread(
        inference_ops.run_single_inference,
        site_id=req.site_id,
        model_name=req.model_name,
        request_class=req.request_class,
        sample_index=req.sample_index,
        image_bytes=raw_bytes,
    )


@app.post("/api/infer/burst")
async def post_infer_burst(req: BurstRequest) -> dict[str, Any]:
    return await asyncio.to_thread(
        inference_ops.run_burst,
        site_id=req.site_id,
        model_name=req.model_name,
        target_node=req.target_node,
        threads=req.threads,
        duration_s=req.duration_s,
        urgent_pct=req.urgent_pct,
        routine_pct=req.routine_pct,
    )


@app.post("/api/infer/batch")
async def post_infer_batch(req: BatchInferRequest) -> dict[str, Any]:
    return await asyncio.to_thread(
        inference_ops.start_batch_inference,
        site_id=req.site_id,
        model_name=req.model_name,
        request_class=req.request_class,
        concurrency=req.concurrency,
        source=req.source,
        start=req.start,
        count=req.count,
        uploads=[(image.name, image.data) for image in req.images],
        labels_csv=req.labels_csv,
        npz_base64=req.npz_b64,
    )


@app.get("/api/infer/batch/latest")
def get_infer_batch_latest() -> dict[str, Any]:
    return {"job": inference_ops.BATCH_JOBS.latest()}


@app.get("/api/infer/batch/{job_id}")
def get_infer_batch(job_id: str, rows: bool = False) -> dict[str, Any]:
    try:
        return inference_ops.BATCH_JOBS.snapshot(job_id, with_rows=rows)
    except KeyError as error:
        raise HTTPException(status_code=404, detail=f"no batch job {job_id}") from error


@app.post("/api/infer/batch/{job_id}/cancel")
def post_infer_batch_cancel(job_id: str) -> dict[str, Any]:
    try:
        return inference_ops.BATCH_JOBS.cancel(job_id)
    except KeyError as error:
        raise HTTPException(status_code=404, detail=f"no batch job {job_id}") from error


@app.get("/api/durable/status")
async def get_durable_status() -> dict[str, Any]:
    return await asyncio.to_thread(inference_ops.durable_queue_status)


@app.post("/api/durable/submit")
async def post_durable_submit(req: DurableSubmitRequest) -> dict[str, Any]:
    return await asyncio.to_thread(
        inference_ops.submit_durable_batch,
        count=req.count,
        request_class=req.request_class,
        node_only=req.node_only,
    )


@app.post("/api/chaos/inject")
async def post_chaos_inject(req: ChaosRequest) -> dict[str, Any]:
    return await asyncio.to_thread(aws_ops.inject_fault, req.node, req.target, req.action)


@app.get("/api/privacy/scan")
async def get_privacy_scan(node: str = Query(default="mumbai")) -> dict[str, Any]:
    return await asyncio.to_thread(inference_ops.privacy_log_scan, node)


@app.get("/api/events")
def get_events(since: int = 0, limit: int = 120) -> dict[str, Any]:
    return {"events": BUS.recent(since=since, limit=limit)}


@app.get("/api/export")
async def export_snapshot(format: str = Query(default="json")) -> Any:
    ec2, gateways, sync = await asyncio.gather(
        asyncio.to_thread(aws_ops.describe_ec2_states),
        asyncio.to_thread(inference_ops.probe_gateways_status),
        asyncio.to_thread(aws_ops.sync_audit),
    )
    events = BUS.recent(limit=250)
    if format.lower() == "csv":
        out = io.StringIO()
        writer = csv.writer(out)
        writer.writerow(["seq", "timestamp", "kind", "site_id", "model", "status", "latency_ms", "details"])
        for ev in events:
            writer.writerow(
                [
                    ev.get("seq"),
                    ev.get("ts"),
                    ev.get("kind"),
                    ev.get("site_id") or ev.get("site") or ev.get("from_site") or ev.get("node") or "",
                    ev.get("model_name") or ev.get("model") or "",
                    ev.get("status_code") or ev.get("state") or ev.get("ok") or "",
                    ev.get("total_ms") or ev.get("latency_ms") or "",
                    json.dumps({k: v for k, v in ev.items() if k not in ("seq", "ts", "kind")}),
                ]
            )
        return PlainTextResponse(
            out.getvalue(),
            media_type="text/csv",
            headers={"Content-Disposition": 'attachment; filename="medweave-telemetry.csv"'},
        )
    return JSONResponse(
        {"generated_at": time.time(), "ec2": ec2, "gateways": gateways, "sync": sync, "events": events},
        headers={"Content-Disposition": 'attachment; filename="medweave-snapshot.json"'},
    )


@app.websocket("/ws")
async def websocket_stream(ws: WebSocket) -> None:
    await ws.accept()
    loop = asyncio.get_running_loop()
    queue = BUS.subscribe(loop)
    try:
        await ws.send_json({"type": "init", "events": BUS.recent(limit=80)})
        while True:
            try:
                event = await asyncio.wait_for(queue.get(), timeout=20.0)
                await ws.send_json({"type": "event", "event": event})
            except TimeoutError:
                await ws.send_json({"type": "ping", "ts": time.time()})
    except WebSocketDisconnect:
        pass
    finally:
        BUS.unsubscribe(loop, queue)


if WEB_DIST.is_dir():
    assets_dir = WEB_DIST / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str) -> Any:
        if full_path.startswith("api/") or full_path == "ws":
            raise HTTPException(status_code=404, detail="Not found")
        candidate = WEB_DIST / full_path
        if full_path and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(WEB_DIST / "index.html")
