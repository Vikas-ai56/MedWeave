"""Real federated training orchestration, report/trace streaming, and etcd cluster status."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

from control_plane.config import (
    IN_VPC,
    NODES,
    NODES_BY_NAME,
    OPT_ROOT,
    TRAINING_RUNS_DIR,
)
from control_plane.events import BUS


def _find_opt_file(*candidates: Path) -> Path | None:
    for path in candidates:
        if path.is_file():
            return path
    return None


def _host_and_deployment_paths() -> tuple[Path | None, Path | None]:
    host_path = _find_opt_file(OPT_ROOT / "host.json", OPT_ROOT / "site" / "host.json")
    dep_path = _find_opt_file(OPT_ROOT / "deployment.json", OPT_ROOT / "site" / "deployment.json")
    return host_path, dep_path


def _etcd_tls_dir() -> Path | None:
    for cand in (OPT_ROOT / "site" / "etcd", OPT_ROOT / "etcd"):
        if cand.is_dir() and (cand / "ca.crt").is_file():
            return cand
    return None


class TrainingManager:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._active: dict[str, Any] | None = None
        self._logs: deque[str] = deque(maxlen=250)
        self._last_completed: dict[str, Any] | None = None

    def _running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def start(self, params: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            if self._running():
                raise RuntimeError(f"Training run {self._active['run_id']} is already active")
            if not IN_VPC:
                raise RuntimeError(
                    "Distributed FL coordinator must run inside the AWS VPC (deploy Control Plane on Mumbai EC2)."
                )
            host_path, dep_path = _host_and_deployment_paths()
            if host_path is None or dep_path is None:
                raise FileNotFoundError("Missing /opt/medweave/host.json or /opt/medweave/deployment.json")
            app_dir = OPT_ROOT / "app"
            if not app_dir.is_dir():
                raise FileNotFoundError("Missing /opt/medweave/app coordinator codebase")

            base_dep = json.loads(dep_path.read_text(encoding="utf-8"))
            run_id = str(params.get("run_id") or f"fl-{time.strftime('%Y%m%d-%H%M%S')}")
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{1,63}", run_id):
                raise ValueError("run_id must contain only letters, numbers, '.', '_' or '-'")

            adapter = str(params.get("adapter") or base_dep.get("adapter", "v1"))
            if adapter not in ("v1", "v2"):
                raise ValueError("adapter must be 'v1' or 'v2'")

            rounds = max(1, min(20, int(params.get("rounds", base_dep.get("rounds", 3)))))
            floor = max(2, min(4, int(params.get("floor", base_dep.get("floor", 3)))))
            budget = max(0.5, float(params.get("budget", base_dep.get("budget", 1.0))))
            noise_std = max(0.0, float(params.get("noise_std", base_dep.get("noise_std", 0.0))))
            deadline = max(5.0, float(params.get("deadline", base_dep.get("deadline", 60.0))))
            batch_size = max(8, min(512, int(params.get("batch_size", base_dep.get("batch_size", 64)))))
            base_rate = max(1e-5, float(params.get("base_rate", base_dep.get("base_rate", 0.01))))

            run_dep = {
                **base_dep,
                "run_id": run_id,
                "adapter": adapter,
                "rounds": rounds,
                "floor": floor,
                "budget": budget,
                "noise_std": noise_std,
                "deadline": deadline,
                "batch_size": batch_size,
                "base_rate": base_rate,
            }

            run_dir = TRAINING_RUNS_DIR / run_id
            run_dir.mkdir(parents=True, exist_ok=True)
            run_dep_path = run_dir / "deployment.json"
            report_path = run_dir / "report.jsonl"
            stdout_path = run_dir / "coordinator.log"
            meta_path = run_dir / "meta.json"
            run_dep_path.write_text(json.dumps(run_dep, indent=2), encoding="utf-8")
            report_path.write_text("", encoding="utf-8")

            hospitals = list(run_dep.get("agents", {}).keys()) or ["inst-1", "inst-2", "inst-3", "inst-4"]
            meta = {
                "run_id": run_id,
                "status": "starting",
                "started_at": time.time(),
                "finished_at": None,
                "exit_code": None,
                "config": {
                    "adapter": adapter,
                    "rounds": rounds,
                    "floor": floor,
                    "budget": budget,
                    "noise_std": noise_std,
                    "deadline": deadline,
                    "batch_size": batch_size,
                    "base_rate": base_rate,
                    "leader": run_dep.get("leader", "inst-1"),
                    "hospitals": hospitals,
                },
                "current_round": 0,
                "leader_fence": None,
                "head_version": None,
                "sites": {
                    h: {"status": "idle", "round": 0, "loss": None, "accuracy": None, "samples": 0, "verdict": None}
                    for h in hospitals
                },
                "rounds_history": [],
                "run_dir": str(run_dir),
            }
            meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

            env = {
                **os.environ,
                "PYTHONPATH": str(app_dir),
                "PYTHONUNBUFFERED": "1",
            }
            log_file = stdout_path.open("a", encoding="utf-8")
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "coordinator.agent.coordinator_main",
                    "--deployment",
                    str(run_dep_path),
                    "--host",
                    str(host_path),
                    "--report",
                    str(report_path),
                ],
                cwd=str(app_dir),
                env=env,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                text=True,
            )
            self._proc = proc
            self._active = meta
            self._logs.clear()
            self._logs.append(f"[{time.strftime('%H:%M:%S')}] Started FL run {run_id} (PID {proc.pid}, adapter={adapter}, rounds={rounds})")

        BUS.emit("training_started", {"run": meta})
        threading.Thread(
            target=self._monitor,
            args=(proc, run_dir, report_path, stdout_path, meta_path, log_file),
            daemon=True,
        ).start()
        return meta

    def stop(self) -> dict[str, Any]:
        with self._lock:
            if not self._running():
                return {"stopped": False, "reason": "No training run is currently running"}
            assert self._proc is not None
            run_id = self._active["run_id"] if self._active else "unknown"
            self._proc.terminate()
            self._logs.append(f"[{time.strftime('%H:%M:%S')}] Sent SIGTERM to training run {run_id}")
        BUS.emit("training_stopped", {"run_id": run_id})
        return {"stopped": True, "run_id": run_id}

    def _monitor(
        self,
        proc: subprocess.Popen[str],
        run_dir: Path,
        report_path: Path,
        stdout_path: Path,
        meta_path: Path,
        log_file: Any,
    ) -> None:
        report_offset = 0
        stdout_offset = 0
        round_num = 0
        try:
            while True:
                if report_path.is_file():
                    with report_path.open("r", encoding="utf-8") as fh:
                        fh.seek(report_offset)
                        new_lines = fh.readlines()
                        report_offset = fh.tell()
                    for raw in new_lines:
                        raw = raw.strip()
                        if not raw:
                            continue
                        try:
                            entry = json.loads(raw)
                        except json.JSONDecodeError:
                            continue
                        round_num = self._apply_report_event(entry, round_num)

                if stdout_path.is_file():
                    with stdout_path.open("r", encoding="utf-8", errors="replace") as fh:
                        fh.seek(stdout_offset)
                        out_lines = fh.readlines()
                        stdout_offset = fh.tell()
                    with self._lock:
                        for line in out_lines:
                            clean = line.rstrip()
                            if clean:
                                self._logs.append(clean)

                code = proc.poll()
                if code is not None:
                    # Final drain after process exits
                    if report_path.is_file():
                        with report_path.open("r", encoding="utf-8") as fh:
                            fh.seek(report_offset)
                            for raw in fh:
                                raw = raw.strip()
                                if raw:
                                    try:
                                        round_num = self._apply_report_event(json.loads(raw), round_num)
                                    except json.JSONDecodeError:
                                        pass
                    with self._lock:
                        if self._active is not None:
                            self._active["exit_code"] = code
                            self._active["finished_at"] = time.time()
                            if code == 0 and self._active["status"] != "paused":
                                self._active["status"] = "completed"
                            elif code != 0 and self._active["status"] not in ("paused", "completed"):
                                self._active["status"] = "failed"
                            meta_path.write_text(json.dumps(self._active, indent=2), encoding="utf-8")
                            self._last_completed = json.loads(json.dumps(self._active))
                            finished = self._last_completed
                        else:
                            finished = None
                        self._proc = None
                    if finished is not None:
                        BUS.emit("training_finished", {"run": finished})
                    break
                with self._lock:
                    if self._active is not None:
                        meta_path.write_text(json.dumps(self._active, indent=2), encoding="utf-8")
                time.sleep(0.35)
        finally:
            if hasattr(log_file, "close"):
                log_file.close()

    def _apply_report_event(self, entry: dict[str, Any], round_num: int) -> int:
        kind = entry.get("kind", "")
        with self._lock:
            state = self._active
            if state is None:
                return round_num
            if kind == "leader":
                state["status"] = "running"
                state["leader_fence"] = entry.get("fence")
            elif kind == "window-opened":
                win = entry.get("window", {})
                round_num = int(win.get("round_number", round_num + 1))
                state["current_round"] = round_num
                for site_info in state["sites"].values():
                    site_info["status"] = "training"
                    site_info["round"] = round_num
            elif kind == "trained":
                attempts = entry.get("attempts", [])
                losses: list[float] = []
                accs: list[float] = []
                for att in attempts:
                    owner = att.get("owner")
                    summary = att.get("summary") or {}
                    verdict = att.get("completion") or ("failed" if att.get("error") else "done")
                    metrics = summary.get("metrics") or summary
                    loss = metrics.get("loss") or metrics.get("train_loss")
                    acc = metrics.get("accuracy") or metrics.get("acc")
                    samples = metrics.get("samples") or metrics.get("num_samples") or summary.get("samples", 0)
                    if owner in state["sites"]:
                        state["sites"][owner] = {
                            "status": "completed" if att.get("error") is None else "error",
                            "round": round_num,
                            "loss": round(float(loss), 4) if isinstance(loss, (int, float)) else None,
                            "accuracy": round(float(acc), 4) if isinstance(acc, (int, float)) else None,
                            "samples": int(samples) if isinstance(samples, (int, float)) else 0,
                            "verdict": verdict,
                            "error": att.get("error"),
                        }
                    if isinstance(loss, (int, float)):
                        losses.append(float(loss))
                    if isinstance(acc, (int, float)):
                        accs.append(float(acc))
                if losses or accs:
                    avg_loss = round(sum(losses) / len(losses), 4) if losses else None
                    avg_acc = round(sum(accs) / len(accs), 4) if accs else None
                    state["rounds_history"].append(
                        {"round": round_num, "avg_loss": avg_loss, "avg_accuracy": avg_acc, "included": 0}
                    )
            elif kind == "outcome":
                state["head_version"] = entry.get("version") or state["head_version"]
                included = entry.get("included") or []
                if state["rounds_history"] and state["rounds_history"][-1]["round"] == round_num:
                    state["rounds_history"][-1]["included"] = len(included)
                    state["rounds_history"][-1]["version"] = entry.get("version")
                    state["rounds_history"][-1]["closure"] = entry.get("closure")
            elif kind == "head":
                state["head_version"] = entry.get("version")
            elif kind == "paused":
                state["status"] = "paused"
                state["pause_reason"] = entry.get("reason")
            elif kind == "done":
                state["status"] = "completed"
            self._logs.append(f"[{time.strftime('%H:%M:%S')}] report: {kind} (round={round_num})")
            snapshot = json.loads(json.dumps(state))

        # Emit animation-ready events for the topology map
        leader_site = snapshot["config"].get("leader", "inst-1")
        if kind == "window-opened":
            for h in snapshot["config"].get("hospitals", []):
                if h != leader_site:
                    BUS.emit(
                        "packet_flow",
                        {"flow_type": "training_dispatch", "from_site": leader_site, "to_site": h, "round": round_num},
                    )
        elif kind == "trained":
            for att in entry.get("attempts", []):
                owner = att.get("owner")
                if owner and owner != leader_site and not att.get("error"):
                    BUS.emit(
                        "packet_flow",
                        {"flow_type": "training_gradient", "from_site": owner, "to_site": leader_site, "round": round_num},
                    )
        elif kind == "settled":
            for h in snapshot["config"].get("hospitals", []):
                if h != leader_site:
                    BUS.emit(
                        "packet_flow",
                        {"flow_type": "s3_replicate", "from_site": leader_site, "to_site": h, "round": round_num},
                    )

        BUS.emit("training_progress", {"kind": kind, "run": snapshot})
        return round_num

    def status(self) -> dict[str, Any]:
        with self._lock:
            active = json.loads(json.dumps(self._active)) if self._active else None
            last_completed = json.loads(json.dumps(self._last_completed)) if self._last_completed else None
            logs = list(self._logs)

        history: list[dict[str, Any]] = []
        if TRAINING_RUNS_DIR.is_dir():
            for child in sorted(TRAINING_RUNS_DIR.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)[:12]:
                meta_file = child / "meta.json"
                if meta_file.is_file():
                    try:
                        history.append(json.loads(meta_file.read_text(encoding="utf-8")))
                    except (OSError, json.JSONDecodeError):
                        continue

        # Also inspect historical trace.jsonl on Mumbai EC2 if no active run
        site_trace = _read_recent_site_trace() if IN_VPC else []
        return {
            "in_vpc": IN_VPC,
            "running": self._running(),
            "active": active or last_completed,
            "logs": logs,
            "history": history,
            "site_trace": site_trace,
            "etcd": get_etcd_status(),
        }


TRAINING = TrainingManager()


def _read_recent_site_trace(limit: int = 12) -> list[dict[str, Any]]:
    trace_path = OPT_ROOT / "site" / "trace.jsonl"
    if not trace_path.is_file():
        return []
    lines: deque[str] = deque(maxlen=limit)
    try:
        with trace_path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if line.strip():
                    lines.append(line.strip())
    except OSError:
        return []
    out: list[dict[str, Any]] = []
    for raw in lines:
        try:
            out.append(json.loads(raw))
        except json.JSONDecodeError:
            pass
    return out


def get_etcd_status() -> dict[str, Any]:
    """Query live etcd Raft cluster status when inside the VPC."""
    if not IN_VPC:
        return {
            "reachable": False,
            "reason": "Out of VPC (local Mac mode); deploy on Mumbai EC2 for direct etcd telemetry",
            "members": [],
        }

    tls_dir = _etcd_tls_dir()
    if tls_dir is None:
        return {"reachable": False, "reason": "No etcd TLS certificates found under /opt/medweave", "members": []}

    endpoints = ",".join(f"https://{n.private_ip}:2379" for n in NODES)
    cmd = [
        "etcdctl",
        f"--endpoints={endpoints}",
        f"--cacert={tls_dir / 'ca.crt'}",
        f"--cert={tls_dir / 'client.crt'}",
        f"--key={tls_dir / 'client.key'}",
        "endpoint",
        "status",
        "--write-out=json",
    ]
    try:
        proc = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=4.0)
    except (OSError, subprocess.SubprocessError) as exc:
        return {"reachable": False, "reason": str(exc), "members": []}

    if proc.returncode != 0 and not proc.stdout.strip():
        return {
            "reachable": False,
            "reason": (proc.stderr or "etcdctl failed").strip()[:220],
            "members": [],
        }

    try:
        entries = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return {"reachable": False, "reason": "Invalid etcdctl JSON", "members": []}

    ip_to_node = {n.private_ip: n for n in NODES}
    members: list[dict[str, Any]] = []
    leader_id: int | None = None
    raft_term: int | None = None
    for item in entries:
        ep = item.get("Endpoint", "")
        ip = ep.replace("https://", "").split(":")[0]
        node = ip_to_node.get(ip) or NODES_BY_NAME.get("mumbai")
        st = item.get("Status") or {}
        hdr = st.get("header") or {}
        member_id = hdr.get("member_id")
        is_leader = st.get("leader") == member_id and member_id is not None
        if is_leader:
            leader_id = member_id
            raft_term = hdr.get("raft_term")
        members.append(
            {
                "node": node.name if node else ip,
                "site_id": node.site_id if node else None,
                "endpoint": ep,
                "member_id": member_id,
                "is_leader": is_leader,
                "raft_term": hdr.get("raft_term"),
                "revision": hdr.get("revision"),
                "db_size": st.get("dbSize"),
                "db_size_in_use": st.get("dbSizeInUse"),
                "version": st.get("version"),
                "error": item.get("Error"),
            }
        )
    return {
        "reachable": any(not m.get("error") for m in members),
        "leader_id": leader_id,
        "raft_term": raft_term,
        "quorum": sum(1 for m in members if not m.get("error")),
        "total_members": len(NODES),
        "members": members,
    }
