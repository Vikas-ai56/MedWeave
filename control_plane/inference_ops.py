"""Real-time mTLS gRPC probing, live inference execution, bursts, durable queue, and log privacy checks."""

from __future__ import annotations

import concurrent.futures
import hashlib
import io
import json
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import grpc
import numpy as np

from control_plane.aws_ops import boto_session, run_ssm_shell
from control_plane.batch_inference import BatchJobs, ClassChoice, load_batch
from control_plane.config import (
    CLIENT_PKI_DIR,
    DURABLE_QUEUE_DIR,
    HOSPITALS,
    IN_VPC,
    NODES_BY_NAME,
    NODES_BY_SITE,
    OPT_ROOT,
    RELEASE_CACHE_DIR,
    NodeSpec,
)
from control_plane.events import BUS
from serving.artifacts import read_release
from serving.artifacts.regional import RegionalArtifactStore
from serving.client import (
    Credentials,
    DurableClient,
    InferenceClient,
    NotAnswered,
    Rejected,
)
from serving.contract import RequestClass
from serving.wire import inference_pb2 as pb
from serving.wire import inference_pb2_grpc as rpc
from serving.wire.messages import make_request
from serving.wire.tensor_bytes import from_bytes, to_bytes

DEFAULT_LAYOUT = (OPT_ROOT / "regional-artifacts.json") if IN_VPC else (
    Path(__file__).resolve().parents[1] / "serving" / "deploy" / "aws" / "regional-artifacts.json"
)


def _client_credentials(site_id: str) -> Credentials:
    return Credentials(
        authority=CLIENT_PKI_DIR / "ca.crt",
        certificate=CLIENT_PKI_DIR / "devices" / f"{site_id}.crt",
        key=CLIENT_PKI_DIR / "devices" / f"{site_id}.key",
    )


def _load_sample_image(index: int = 0) -> np.ndarray:
    candidates = [
        Path("/opt/medweave/site/data/pathmnist/pathmnist.npz"),
        Path("/opt/medweave/control-plane/sample_test.npz"),
        Path(__file__).resolve().parents[2] / "MedWeave" / ".medweave_local" / "aws-data" / "pathmnist" / "pathmnist.npz",
    ]
    for path in candidates:
        if path.is_file():
            with np.load(path, allow_pickle=False) as archive:
                for key in ("test_images", "images", "image"):
                    if key in archive.files:
                        arr = archive[key]
                        return np.asarray(arr[index % len(arr) : (index % len(arr)) + 1], dtype=np.uint8)
    # Fallback to release smoke.npz if full PathMNIST archive is absent
    rng = np.random.default_rng(index)
    return rng.integers(0, 255, size=(1, 28, 28, 3), dtype=np.uint8)


def get_sample_preview(index: int = 0) -> dict[str, Any]:
    import base64

    from PIL import Image

    arr = _load_sample_image(index)
    buf = io.BytesIO()
    Image.fromarray(arr[0]).resize((112, 112), Image.Resampling.NEAREST).save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return {
        "index": index,
        "shape": list(arr.shape),
        "raw_bytes": int(arr.nbytes),
        "png_base64": b64,
        "image_data_url": f"data:image/png;base64,{b64}",
    }


def _ensure_site_release(model_name: str, site_id: str, release_id: str | None = None) -> Path:
    RELEASE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if release_id:
        candidate = RELEASE_CACHE_DIR / release_id
        if (candidate / "release.json").is_file():
            manifest = read_release(candidate)
            if manifest.model.model_name == model_name and any(c.site_id == site_id for c in manifest.heads):
                return candidate

    # Read latest release_id from regional SSM manifest
    node = NODES_BY_SITE[site_id]
    ssm = boto_session().client("ssm", region_name=node.region)
    raw = ssm.get_parameter(Name="/medweave/serving/manifest")["Parameter"]["Value"]
    manifest_json = json.loads(raw)
    model_entry = next((m for m in manifest_json.get("models", []) if m["model_name"] == model_name), None)
    if model_entry is None:
        raise ValueError(f"model {model_name!r} is not in the active SSM serving manifest")
    target_release = release_id or model_entry["latest"]["release_id"]
    local_dir = RELEASE_CACHE_DIR / target_release
    if (local_dir / "release.json").is_file():
        m = read_release(local_dir)
        if any(c.site_id == site_id for c in m.heads):
            return local_dir
    store = RegionalArtifactStore.from_layout_file(DEFAULT_LAYOUT)
    return store.install(model_name, target_release, node.region, RELEASE_CACHE_DIR, site_id=site_id)


def probe_gateways_status() -> dict[str, Any]:
    """Probe real gRPC Status across all 4 regional gateways (direct inside VPC, or via Mumbai SSM fallback)."""
    if IN_VPC:
        creds = _client_credentials("inst-1")
        if not creds.authority.is_file() or not creds.certificate.is_file():
            return {"nodes": [], "error": f"client PKI missing at {CLIENT_PKI_DIR}"}
        ch_creds = grpc.ssl_channel_credentials(
            root_certificates=creds.authority.read_bytes(),
            private_key=creds.key.read_bytes(),
            certificate_chain=creds.certificate.read_bytes(),
        )

        def probe_one(node: NodeSpec) -> dict[str, Any]:
            addr = f"{node.private_ip}:443"
            t0 = time.perf_counter()
            ch = grpc.secure_channel(addr, ch_creds)
            try:
                rep = rpc.InferenceStub(ch).Status(pb.StatusRequest(), timeout=2.0)
                rtt_ms = round((time.perf_counter() - t0) * 1000, 2)
                return {
                    "node": node.name,
                    "region": node.region,
                    "address": addr,
                    "reachable": True,
                    "rtt_ms": rtt_ms,
                    "load": {
                        "running": rep.load.running,
                        "capacity": rep.load.capacity,
                        "queued": rep.load.queued_urgent + rep.load.queued_routine + rep.load.queued_batch,
                        "queued_urgent": rep.load.queued_urgent,
                        "queued_routine": rep.load.queued_routine,
                        "queued_batch": rep.load.queued_batch,
                        "service_ms": round(rep.load.service_seconds * 1000, 2),
                    },
                    "releases": [
                        {
                            "model": r.model_name,
                            "release_id": r.release_id,
                            "latest": r.latest,
                            "criticality": pb.Criticality.Name(r.criticality).lower(),
                        }
                        for r in rep.releases
                    ],
                }
            except grpc.RpcError as err:
                return {
                    "node": node.name,
                    "region": node.region,
                    "address": addr,
                    "reachable": False,
                    "error": f"{err.code().name}: {err.details()}",
                }
            finally:
                ch.close()

        with concurrent.futures.ThreadPoolExecutor(max_workers=len(HOSPITALS)) as pool:
            return {"nodes": list(pool.map(probe_one, HOSPITALS))}

    return {"nodes": [], "in_vpc": False}


def run_single_inference(
    *,
    site_id: str = "inst-1",
    model_name: str = "pathcnn",
    request_class: str = "urgent",
    target_nodes: list[str] | None = None,
    sample_index: int = 0,
    image_bytes: bytes | None = None,
) -> dict[str, Any]:
    if not IN_VPC:
        raise RuntimeError("Live direct gRPC inference requires running inside the VPC (Mumbai EC2)")
    if image_bytes is not None:
        from PIL import Image

        pil = Image.open(io.BytesIO(image_bytes)).convert("RGB").resize((28, 28), Image.Resampling.BILINEAR)
        arr = np.asarray(pil, dtype=np.uint8)[None, ...]
    else:
        arr = _load_sample_image(sample_index)

    rel_dir = _ensure_site_release(model_name, site_id)
    creds = _client_credentials(site_id)
    order = target_nodes or [NODES_BY_SITE[site_id].name] + [n.name for n in HOSPITALS if n.site_id != site_id]
    addrs = [f"{NODES_BY_NAME[name].private_ip}:443" for name in order if name in NODES_BY_NAME]
    cls = RequestClass(request_class)

    client = InferenceClient(rel_dir, site_id, "tile", "tissue-class", addrs, creds)
    try:
        t0 = time.perf_counter()
        cut = client.plugs.head.run({"image": arr})
        t1 = time.perf_counter()
        tensor_bytes = to_bytes(cut, client.manifest.contract.inputs)
        req = make_request(client.release_id, tensor_bytes, cls)
        t2 = time.perf_counter()

        tried: list[str] = []
        busy: list[float] = []
        answered = None
        for addr in addrs:
            tried.append(addr)
            answered = client.ask(addr, req, 5.0, busy)
            if answered is not None:
                break
        if answered is None:
            raise NotAnswered(tried, min(busy) if busy else None)
        reply, node_name, trailing = answered
        t3 = time.perf_counter()
        features = from_bytes(reply.tensors, client.manifest.contract.outputs)
        t4 = time.perf_counter()
        outputs = client.plugs.tail.run(features)
        t5 = time.perf_counter()

        probs = next(iter(outputs.values()))[0]
        labels = client.plugs.tail_card.labels.get("probabilities", tuple(str(i) for i in range(len(probs))))
        ranked = sorted(
            [{"label": labels[i], "prob": round(float(probs[i]), 4)} for i in range(len(probs))],
            key=lambda item: item["prob"],
            reverse=True,
        )
        served_by = trailing.get("x-medweave-served-by", node_name)
        forward_ms = int(trailing["x-medweave-forward-ms"]) if "x-medweave-forward-ms" in trailing else None
        cut_sha = hashlib.sha256(b"".join(tensor_bytes)).hexdigest()[:16]
        req_bytes = len(req.SerializeToString())
        rep_bytes = len(reply.SerializeToString())

        event_payload = {
            "source": NODES_BY_SITE[site_id].name,
            "site": site_id,
            "entry_node": node_name,
            "served_by": served_by,
            "forwarded": served_by != node_name,
            "forward_ms": forward_ms,
            "model": model_name,
            "release_id": reply.release_id[:12],
            "request_class": trailing.get("x-medweave-class", request_class),
            "prediction": ranked[0]["label"],
            "confidence": ranked[0]["prob"],
            "total_ms": round((t5 - t0) * 1000, 2),
            "head_ms": round((t1 - t0) * 1000, 3),
            "rpc_ms": round((t3 - t2) * 1000, 2),
            "tail_ms": round((t5 - t4) * 1000, 3),
            "wire_bytes_in": req_bytes,
            "wire_bytes_out": rep_bytes,
            "raw_image_bytes": int(arr.nbytes),
            "cut_sha256": cut_sha,
            "request_id": req.request_id,
        }
        BUS.emit("inference_packet", event_payload)
        return event_payload | {"probabilities": ranked}
    finally:
        client.close()


def run_burst(
    *,
    site_id: str = "inst-1",
    model_name: str = "pathcnn",
    target_node: str = "mumbai",
    threads: int = 12,
    duration_s: float = 4.0,
    urgent_pct: int = 20,
    routine_pct: int = 30,
) -> dict[str, Any]:
    if not IN_VPC:
        raise RuntimeError("Live gRPC burst requires running inside the VPC (Mumbai EC2)")
    rel_dir = _ensure_site_release(model_name, site_id)
    creds = _client_credentials(site_id)
    addr = f"{NODES_BY_NAME[target_node].private_ip}:443"
    imgs = np.stack([_load_sample_image(i)[0] for i in range(32)], axis=0)

    clients = [InferenceClient(rel_dir, site_id, "tile", "tissue-class", [addr], creds) for _ in range(threads)]
    for c in clients:
        c.predict({"image": imgs[0:1]}, request_class=RequestClass.ROUTINE, deadline=5.0)

    stop_at = time.monotonic() + min(duration_s, 15.0)
    rows: list[dict[str, Any]] = []
    lock = threading.Lock()

    def worker(tid: int) -> None:
        c = clients[tid]
        i = tid
        while time.monotonic() < stop_at:
            roll = (i * 37) % 100
            if roll < urgent_pct:
                cls = RequestClass.URGENT
            elif roll < urgent_pct + routine_pct:
                cls = RequestClass.ROUTINE
            else:
                cls = RequestClass.BATCH
            t0 = time.perf_counter()
            try:
                p = c.predict({"image": imgs[i % 32 : (i % 32) + 1]}, request_class=cls, deadline=3.0)
                rec = {
                    "ok": True,
                    "asked": cls.value,
                    "served": p.served_class or cls.value,
                    "served_by": p.served_by or p.node,
                    "ms": (time.perf_counter() - t0) * 1000,
                }
            except NotAnswered as e:
                rec = {"ok": False, "asked": cls.value, "error": "busy" if e.retry_after else "unanswered", "ms": (time.perf_counter() - t0) * 1000}
            except Rejected as e:
                rec = {"ok": False, "asked": cls.value, "error": e.code.name, "ms": (time.perf_counter() - t0) * 1000}
            with lock:
                rows.append(rec)
            i += threads

    t_start = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=threads) as pool:
        list(pool.map(worker, range(threads)))
    elapsed = time.monotonic() - t_start
    for c in clients:
        c.close()

    ok_rows = [r for r in rows if r["ok"]]
    lats = np.array([r["ms"] for r in ok_rows], dtype=float) if ok_rows else np.array([0.0])
    served_by_counts: dict[str, int] = {}
    for r in ok_rows:
        served_by_counts[r["served_by"]] = served_by_counts.get(r["served_by"], 0) + 1

    by_class: dict[str, Any] = {}
    for cls_name in ("urgent", "routine", "batch"):
        sub = [r for r in rows if r["asked"] == cls_name]
        sub_ok = [r for r in sub if r["ok"]]
        sub_lats = np.array([r["ms"] for r in sub_ok], dtype=float) if sub_ok else np.array([0.0])
        by_class[cls_name] = {
            "total": len(sub),
            "ok": len(sub_ok),
            "p50_ms": round(float(np.percentile(sub_lats, 50)), 2) if sub_ok else None,
            "p95_ms": round(float(np.percentile(sub_lats, 95)), 2) if sub_ok else None,
        }

    summary = {
        "target_node": target_node,
        "threads": threads,
        "elapsed_s": round(elapsed, 2),
        "total": len(rows),
        "ok": len(ok_rows),
        "errors": len(rows) - len(ok_rows),
        "throughput_rps": round(len(ok_rows) / max(elapsed, 0.001), 2),
        "p50_ms": round(float(np.percentile(lats, 50)), 2) if ok_rows else None,
        "p95_ms": round(float(np.percentile(lats, 95)), 2) if ok_rows else None,
        "p99_ms": round(float(np.percentile(lats, 99)), 2) if ok_rows else None,
        "served_by_counts": served_by_counts,
        "by_class": by_class,
    }
    BUS.emit("burst_complete", summary)
    return summary


BATCH_JOBS = BatchJobs(BUS.emit)


def start_batch_inference(
    *,
    site_id: str,
    model_name: str,
    request_class: ClassChoice,
    concurrency: int,
    source: str,
    start: int,
    count: int,
    uploads: list[tuple[str, str]],
    labels_csv: str | None,
    npz_base64: str | None,
) -> dict[str, Any]:
    if not IN_VPC:
        raise RuntimeError("Live batch inference requires running inside the VPC (Mumbai EC2)")
    rel_dir = _ensure_site_release(model_name, site_id)
    order = [NODES_BY_SITE[site_id].name] + [n.name for n in HOSPITALS if n.site_id != site_id]
    addrs = [f"{NODES_BY_NAME[name].private_ip}:443" for name in order]
    client = InferenceClient(rel_dir, site_id, "tile", "tissue-class", addrs, _client_credentials(site_id))
    try:
        batch = load_batch(
            client,
            source=source,
            start=start,
            count=count,
            uploads=uploads,
            labels_csv=labels_csv,
            npz_base64=npz_base64,
        )
    except Exception:
        client.close()
        raise
    return BATCH_JOBS.start(
        client, batch, site_id=site_id, model_name=model_name, request_class=request_class, concurrency=concurrency
    )


# ---- Durable Queue Manager ----

_dq_lock = threading.Lock()
_dq_instance: DurableClient | None = None
_dq_client: InferenceClient | None = None


def _get_durable() -> DurableClient:
    global _dq_instance, _dq_client
    with _dq_lock:
        if _dq_instance is None:
            DURABLE_QUEUE_DIR.mkdir(parents=True, exist_ok=True)
            rel_dir = _ensure_site_release("pathcnn", "inst-1")
            creds = _client_credentials("inst-1")
            addrs = [f"{n.private_ip}:443" for n in HOSPITALS]
            _dq_client = InferenceClient(rel_dir, "inst-1", "tile", "tissue-class", addrs, creds)
            _dq_instance = DurableClient(_dq_client, DURABLE_QUEUE_DIR / "queue.sqlite3")
        return _dq_instance


def durable_queue_status() -> dict[str, Any]:
    if not IN_VPC:
        return {"rows": [], "counts": {}}
    dq = _get_durable()
    cur = dq.store.connection().execute(
        "SELECT ticket, state, request_class, attempts, reason, created_at, valid_until "
        "FROM requests ORDER BY created_at DESC LIMIT 40"
    )
    rows = [
        {
            "ticket": r[0][:12],
            "state": r[1],
            "request_class": r[2],
            "attempts": r[3],
            "reason": r[4],
            "created_at": r[5],
            "valid_until": r[6],
        }
        for r in cur.fetchall()
    ]
    counts: dict[str, int] = {}
    for row in rows:
        counts[row["state"]] = counts.get(row["state"], 0) + 1
    return {"counts": counts, "rows": rows}


def submit_durable_batch(count: int = 4, request_class: str = "routine", node_only: str = "mumbai") -> dict[str, Any]:
    if not IN_VPC:
        raise RuntimeError("Durable queue live submission requires VPC access")
    dq = _get_durable()
    inp_dir = DURABLE_QUEUE_DIR / "inputs"
    inp_dir.mkdir(parents=True, exist_ok=True)
    tickets = []
    cls = RequestClass(request_class)
    for i in range(min(count, 20)):
        fpath = inp_dir / f"sample_{int(time.time() * 1000)}_{i}.npy"
        np.save(fpath, _load_sample_image(i))
        tickets.append(dq.submit({"image": fpath}, request_class=cls))
    BUS.emit("durable_submit", {"count": len(tickets), "request_class": request_class})
    return {"submitted": len(tickets), "tickets": [t[:12] for t in tickets]}


def privacy_log_scan(node_name: str = "mumbai") -> dict[str, Any]:
    node = NODES_BY_NAME[node_name]
    cmd = "journalctl -u medweave-inference.service -u medweave-inference-worker.service -n 40 --no-pager"
    if IN_VPC and node_name == "mumbai":
        out = subprocess.check_output(cmd.split(), text=True, errors="ignore")
    else:
        res = run_ssm_shell(node, [cmd], timeout_s=15)
        out = res["stdout"]
    lines = out.splitlines()[-30:]
    leak_terms = ("test_images", "normal colon", "lymphocytes", "mucus", "ndarray", "BEGIN PRIVATE KEY")
    leaks = [term for term in leak_terms if term in out]
    return {"node": node_name, "lines": lines, "leak_hits": len(leaks), "leaks": leaks}
