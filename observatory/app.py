"""HTTP surface of the Observatory: lab control, live state, the transport and serving scenarios, the record.

Everything is served on 127.0.0.1. With --cloud the backend also reads the AWS deployment over SSM,
read-only, with this machine's AWS credentials; the browser never receives them. Long scenarios run in FastAPI's thread pool; the lab runs its own
operations in the background and is read through `/api/state`.
"""

import json
import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from dashboard.backend.app import create_app as create_session_app
from observatory import cloud as cloud_ops
from observatory import recorded, serving, transport
from observatory.cloud import CloudView
from observatory.environment import environment
from observatory.lab import Busy, Lab

WEB = Path(__file__).resolve().parent / "web" / "dist"
lab = Lab()
cloud = CloudView()
_scenario_lock = threading.Lock()
_cache: dict[str, dict] = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    if os.environ.get("MEDWEAVE_CLOUD") == "1":
        cloud.start()
    yield
    cloud.shutdown()
    lab.shutdown()


app = FastAPI(title="MedWeave Observatory", lifespan=lifespan)


def _guard(action) -> dict:
    try:
        action()
    except Busy as busy:
        raise HTTPException(409, str(busy)) from busy
    except RuntimeError as failure:
        raise HTTPException(400, str(failure)) from failure
    return {"ok": True}


def _scenario(key: str, work) -> dict:
    if not _scenario_lock.acquire(blocking=False):
        raise HTTPException(409, "another scenario is running; try again in a few seconds")
    try:
        _cache[key] = work()
        return _cache[key]
    finally:
        _scenario_lock.release()


@app.get("/api/state")
def state(since: int = 0) -> dict:
    return lab.state(since)


@app.post("/api/lab/start")
def start() -> dict:
    return _guard(lab.start)


@app.post("/api/lab/stop")
def stop() -> dict:
    return _guard(lab.stop)


@app.post("/api/voters/{voter}/toggle")
def toggle(voter: str) -> dict:
    return _guard(lambda: lab.toggle_voter(voter))


@app.post("/api/publish")
def publish() -> dict:
    return _guard(lab.run_publish)


@app.post("/api/recover/arm")
def arm() -> dict:
    return _guard(lab.arm_recover)


@app.post("/api/recover/kill")
def kill() -> dict:
    return _guard(lab.kill_coordinator)


@app.get("/api/cloud")
def cloud_state() -> dict:
    """The AWS deployment as the backend last read it over SSM; `enabled: false` unless started with --cloud."""
    return cloud.snapshot()


@app.post("/api/cloud/infer")
def cloud_infer(body: dict) -> dict:
    """One real prediction on the AWS deployment for one of the bundled test tiles; needs --cloud."""
    if not cloud.enabled:
        raise HTTPException(409, "the backend was started without --cloud")
    try:
        return cloud_ops.infer(int(body.get("test_index", -1)), str(body.get("request_class", "urgent")))
    except cloud_ops.InferFailed as failure:
        raise HTTPException(502, str(failure)) from failure


@app.get("/api/replay")
def replay(source: str = "recorded") -> dict:
    run = lab.publish
    if source == "live" and run and run.get("stage") == "done":
        root = Path(run["root"])
        evidence = json.loads((root / "evidence.json").read_text(encoding="utf-8"))
        return recorded.replay(root, evidence) | {"source": "live", "run": root.name, "data": run["data"], "revision": None}
    return recorded.bundled() | {"source": "recorded"}


@app.get("/api/batch")
def batch(fresh: bool = False) -> dict:
    if not fresh and "batch" in _cache:
        return _cache["batch"]
    return _scenario("batch", transport.one_batch)


@app.post("/api/faults/{name}")
def fault(name: str) -> dict:
    if name not in transport.SCENARIOS:
        raise HTTPException(404, f"unknown fault {name!r}")
    return _scenario(f"fault:{name}", lambda: transport.run_fault(name))


@app.get("/api/serve")
def serve_info() -> dict:
    return serving.available() | {"last": _cache.get("serve")}


@app.post("/api/serve")
def serve() -> dict:
    if not serving.available()["available"]:
        raise HTTPException(400, f"the serving branch is not fetched: {serving.available()['hint']}")
    return _scenario("serve", serving.run)


@app.get("/api/evidence")
def evidence() -> dict:
    session = {}
    if lab.publish and lab.publish.get("result"):
        session["overlap_ms"] = lab.publish["result"]["timeline"]["all_four_overlap_ms"]
        session["publish_matches"] = all(lab.publish["result"]["matches"].values())
    if lab.recover and lab.recover.get("checks"):
        session["recover_checks"] = [sum(c["ok"] for c in lab.recover["checks"]), len(lab.recover["checks"])]
        session["lease_lapse_s"] = lab.recover.get("lapse_s")
    faults = {k.split(":", 1)[1]: v["equal"] for k, v in _cache.items() if k.startswith("fault:")}
    if faults:
        session["faults"] = faults
    if "serve" in _cache:
        session["urgent_p95_ms"] = _cache["serve"]["classes"]["urgent"]["p95_ms"]
    return recorded.evidence() | {"session": session, "env": environment().describe()}


def session_app() -> FastAPI:
    """The dashboard's read-only view of the coordinator database, without its own frontend."""
    return create_session_app(frontend_dist=None)


app.mount("/session", session_app(), name="session")

if WEB.exists():
    app.mount("/assets", StaticFiles(directory=WEB / "assets"), name="assets")

    @app.get("/{path:path}")
    def page(path: str) -> FileResponse:
        target = WEB / path
        if path and target.is_file():
            return FileResponse(target)
        return FileResponse(WEB / "index.html", headers={"Cache-Control": "no-cache"})
