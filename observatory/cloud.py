"""Read-only view of the AWS deployment, for the page's cloud mode.

The backend polls each host through SSM with the machine's own AWS credentials (`AWS_PROFILE`, else the
`medweave` profile, as `control_plane.aws_ops` resolves it); the browser only ever sees the result. One
shell script per host reports its systemd units and its local etcd member; the record host also lists the
coordinator's keys. Nothing here writes to AWS or to etcd.
"""

from __future__ import annotations

import base64
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

UNITS = (
    "medweave-etcd",
    "medweave-site-agent",
    "medweave-inference-worker",
    "medweave-inference",
    "medweave-control-plane",
)
POLL_SECONDS = 15.0
RECORD_HOST = "inst-1"

_ETCD = (
    "set -a; . /etc/medweave-etcd.env 2>/dev/null; set +a; "
    'E="etcdctl --endpoints=https://${MW_IP}:2379 --cacert=$MW_CA --cert=$MW_CERT --key=$MW_KEY --command-timeout=3s"; '
    # Only some hosts have etcdctl; every host has curl, so status and members go through etcd's JSON gateway.
    'C="curl -s --max-time 3 --cacert $MW_CA --cert $MW_CERT --key $MW_KEY -X POST https://${MW_IP}:2379"'
)
HOST_SCRIPT = [
    _ETCD,
    "echo '---UNITS'",
    "for u in "
    + " ".join(UNITS)
    + '; do printf "%s=%s\\n" "$u" "$(systemctl is-active "$u.service" 2>/dev/null)"; done',
    "echo '---STATUS'",
    "$C/v3/maintenance/status -d '{}' 2>/dev/null; echo",
    "echo '---MEMBERS'",
    "$C/v3/cluster/member/list -d '{}' 2>/dev/null; echo",
    "true",
]
RECORD_SCRIPT = [
    "echo '---KEYS'",
    "$E get /medweave/ --prefix --keys-only 2>/dev/null | grep -E '/(leader|epoch)$|/versions/' ",
    "echo '---EPOCH'",
    "for k in $($E get /medweave/ --prefix --keys-only 2>/dev/null | grep -E '/epoch$'); do echo \"$k $($E get $k --print-value-only)\"; done",
    "echo '---LEADER'",
    "for k in $($E get /medweave/ --prefix --keys-only 2>/dev/null | grep -E '/leader$'); do echo \"$k $($E get $k --print-value-only | head -c 300)\"; done",
    "true",
]


def sections(stdout: str) -> dict[str, str]:
    """Split the script's output on its `---NAME` markers."""
    out: dict[str, list[str]] = {}
    current = None
    for line in stdout.splitlines():
        if line.startswith("---") and line[3:].isupper():
            current = line[3:]
            out[current] = []
        elif current is not None:
            out[current].append(line)
    return {k: "\n".join(v).strip() for k, v in out.items()}


def _json(text: str) -> Any:
    try:
        return json.loads(text) if text else None
    except json.JSONDecodeError:
        return None


def _int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def parse_host(stdout: str) -> dict[str, Any]:
    """Units, and what the host's own etcd member says about the cluster."""
    parts = sections(stdout)
    units = {}
    for line in parts.get("UNITS", "").splitlines():
        name, _, state = line.partition("=")
        if name:
            units[name.removeprefix("medweave-")] = state.strip() or "inactive"
    status = _json(parts.get("STATUS", ""))
    members = _json(parts.get("MEMBERS", ""))
    # The gateway writes 64-bit ids as strings and etcdctl as numbers; compare them as strings.
    names = {
        str(m.get("ID")): m.get("name") for m in (members or {}).get("members", [])
    }
    if isinstance(status, list):
        status = status[0].get("Status") if status else None
    etcd: dict[str, Any] = {"answering": False}
    if isinstance(status, dict) and "header" in status:
        s = status
        header = s.get("header", {})
        etcd = {
            "answering": True,
            "member": names.get(str(header.get("member_id"))),
            "leader": names.get(str(s.get("leader"))),
            "raft_term": _int(s.get("raftTerm")),
            "raft_index": _int(s.get("raftIndex")),
            "version": s.get("version"),
            "members": len(names),
        }
    return {"units": units, "etcd": etcd}


def parse_record(stdout: str) -> dict[str, Any]:
    """Namespaces, their epoch, whether a coordinator holds the lease, and the newest version per run."""
    parts = sections(stdout)
    spaces: dict[str, dict[str, Any]] = {}

    def space(key: str) -> dict[str, Any]:
        name = key.split("/")[2]
        return spaces.setdefault(
            name, {"namespace": name, "epoch": None, "coordinator": None, "runs": {}}
        )

    for line in parts.get("KEYS", "").splitlines():
        segments = line.strip().split("/")
        if len(segments) >= 7 and segments[3] == "runs" and segments[5] == "versions":
            runs = space(line)["runs"]
            runs[segments[4]] = max(runs.get(segments[4], -1), int(segments[6]))
    for line in parts.get("EPOCH", "").splitlines():
        key, _, value = line.partition(" ")
        if key.count("/") >= 3:
            space(key)["epoch"] = value.strip().strip('"') or None
    for line in parts.get("LEADER", "").splitlines():
        key, _, value = line.partition(" ")
        if key.count("/") >= 3:
            holder = _json(value)
            space(key)["coordinator"] = (
                holder.get("holder_id")
                if isinstance(holder, dict)
                else (value.strip() or None)
            )
    return {
        "namespaces": [
            {
                **s,
                "runs": [
                    {"run": r, "latest_version": v}
                    for r, v in sorted(s["runs"].items())
                ],
            }
            for s in spaces.values()
        ]
    }


@dataclass
class CloudView:
    """Polls the deployment in the background; `snapshot()` is what `/api/cloud` returns."""

    enabled: bool = False
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _snapshot: dict[str, Any] = field(default_factory=dict)
    _thread: threading.Thread | None = None
    _stop: threading.Event = field(default_factory=threading.Event)

    def start(self) -> None:
        self.enabled = True
        if self._thread is None:
            self._thread = threading.Thread(
                target=self._loop, name="cloud-poll", daemon=True
            )
            self._thread.start()

    def shutdown(self) -> None:
        self._stop.set()

    def snapshot(self) -> dict[str, Any]:
        if not self.enabled:
            return {"enabled": False}
        with self._lock:
            snap = dict(self._snapshot)
        if snap.get("at"):
            snap["age_s"] = round(time.time() - snap["at"], 1)
        return {"enabled": True, **snap}

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                result = poll()
            except Exception as exc:  # noqa: BLE001 - the page shows the error; the next poll retries
                result = {
                    "error": scrub(f"{type(exc).__name__}: {exc}"),
                    "at": time.time(),
                }
            with self._lock:
                self._snapshot = result
            self._stop.wait(POLL_SECONDS)


_SECRETS = re.compile(r"\b\d{12}\b|\bi-[0-9a-f]{8,17}\b|\b(?:\d{1,3}\.){3}\d{1,3}\b")


def scrub(text: str) -> str:
    """Errors from boto carry ARNs and addresses; the page gets the message without account ids, instance ids or IPs."""
    return _SECRETS.sub("…", text)[:300]


def poll() -> dict[str, Any]:
    from control_plane.aws_ops import describe_ec2_states, run_ssm_shell
    from control_plane.config import NODES

    ec2 = describe_ec2_states()
    by_name = (
        {n["name"]: n for n in ec2.get("nodes", [])} if isinstance(ec2, dict) else {}
    )

    def host(node) -> dict[str, Any]:
        state = by_name.get(node.name, {}).get("state")
        base = {
            "site": node.site_id,
            "name": node.name,
            "region": node.region,
            "role": node.role,
            "ec2": state,
        }
        if state != "running":
            return {
                **base,
                "reachable": False,
                "units": {},
                "etcd": {"answering": False},
            }
        script = HOST_SCRIPT + (RECORD_SCRIPT if node.site_id == RECORD_HOST else [])
        result = run_ssm_shell(node, script, timeout_s=25)
        if not result.get("ok"):
            return {
                **base,
                "reachable": False,
                "units": {},
                "etcd": {"answering": False},
                "error": result.get("status"),
            }
        parsed = {**base, "reachable": True, **parse_host(result["stdout"])}
        if node.site_id == RECORD_HOST:
            parsed["record"] = parse_record(result["stdout"])
        return parsed

    with ThreadPoolExecutor(max_workers=len(NODES)) as pool:
        hosts = list(pool.map(host, NODES))
    record = next((h.pop("record") for h in hosts if "record" in h), {"namespaces": []})
    leaders = {h["etcd"].get("leader") for h in hosts if h["etcd"].get("answering")}
    return {
        "at": time.time(),
        "hourly_usd": ec2.get("hourly_usd") if isinstance(ec2, dict) else None,
        "hosts": hosts,
        "leader": next(iter(leaders)) if len(leaders) == 1 else None,
        "leaders_seen": sorted(x for x in leaders if x),
        "record": record,
    }


SAMPLES = Path(__file__).resolve().parent / "web" / "public" / "samples"
REQUEST_CLASSES = ("urgent", "routine", "batch")
INFER_URL = "http://127.0.0.1:8095/api/infer"
INFER_KEYS = (
    "prediction",
    "confidence",
    "probabilities",
    "entry_node",
    "served_by",
    "forwarded",
    "forward_ms",
    "request_class",
    "release_id",
    "total_ms",
    "head_ms",
    "rpc_ms",
    "tail_ms",
    "wire_bytes_in",
    "wire_bytes_out",
    "raw_image_bytes",
    "cut_sha256",
)


class InferFailed(RuntimeError):
    pass


def sample_png(test_index: int) -> bytes:
    """Only the nine bundled PathMNIST test tiles can be sent; the page never uploads its own bytes."""
    index = json.loads((SAMPLES / "index.json").read_text(encoding="utf-8"))
    files = {img["index"]: img["file"] for img in index["images"]}
    if test_index not in files:
        raise InferFailed(f"test image {test_index} is not one of the bundled samples")
    return (SAMPLES.parent / files[test_index]).read_bytes()


def infer_script(png: bytes, request_class: str) -> list[str]:
    body = json.dumps(
        {
            "site_id": "inst-1",
            "request_class": request_class,
            "image_b64": base64.b64encode(png).decode("ascii"),
        }
    )
    packed = base64.b64encode(body.encode()).decode("ascii")
    return [
        f"echo {packed} | base64 -d | curl -s -m 60 -X POST -H 'Content-Type: application/json' --data-binary @- {INFER_URL}; echo"
    ]


def parse_infer(stdout: str) -> dict[str, Any]:
    reply = _json(stdout)
    if not isinstance(reply, dict):
        raise InferFailed(
            "the control plane did not answer"
            + (f": {scrub(stdout.strip())}" if stdout.strip() else "")
        )
    if "prediction" not in reply:
        raise InferFailed(scrub(str(reply.get("detail") or reply)))
    return {k: reply[k] for k in INFER_KEYS if k in reply}


def infer(test_index: int, request_class: str) -> dict[str, Any]:
    """One real prediction: Mumbai's control plane runs Head and Tail and calls a Backbone gateway over mTLS gRPC."""
    from control_plane.aws_ops import run_ssm_shell
    from control_plane.config import NODES

    if request_class not in REQUEST_CLASSES:
        raise InferFailed(f"request class must be one of {', '.join(REQUEST_CLASSES)}")
    node = next(n for n in NODES if n.site_id == RECORD_HOST)
    started = time.perf_counter()
    result = run_ssm_shell(
        node, infer_script(sample_png(test_index), request_class), timeout_s=90
    )
    if not result.get("ok"):
        raise InferFailed(
            f"SSM command {result.get('status')}: {scrub(str(result.get('stderr', '')))}"
        )
    return {
        **parse_infer(result["stdout"]),
        "test_index": test_index,
        "roundtrip_ms": round((time.perf_counter() - started) * 1000),
    }
