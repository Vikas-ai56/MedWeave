"""Real AWS EC2 power control, SSM service/sync audit, and live chaos fault injection."""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import time
from typing import Any

import boto3
from botocore.exceptions import BotoCoreError, ClientError

from control_plane.config import HOSPITALS, NODES, NODES_BY_NAME, NodeSpec
from control_plane.events import BUS


def boto_session() -> boto3.Session:
    profile = os.environ.get("AWS_PROFILE")
    if profile:
        return boto3.Session(profile_name=profile)
    # On local Mac, default to the medweave profile if present; on EC2 use the instance role.
    if not os.path.exists("/opt/medweave/site/host.json") and "medweave" in boto3.Session().available_profiles:
        return boto3.Session(profile_name="medweave")
    return boto3.Session()


def run_ssm_shell(node: NodeSpec, commands: list[str], timeout_s: int = 30) -> dict[str, Any]:
    session = boto_session()
    ssm = session.client("ssm", region_name=node.region)
    resp = ssm.send_command(
        InstanceIds=[node.instance_id],
        DocumentName="AWS-RunShellScript",
        Parameters={"commands": commands},
        TimeoutSeconds=max(30, timeout_s),
    )
    cmd_id = resp["Command"]["CommandId"]
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        time.sleep(1.0)
        try:
            inv = ssm.get_command_invocation(CommandId=cmd_id, InstanceId=node.instance_id)
        except ClientError:
            continue
        if inv["Status"] in ("Success", "Failed", "Cancelled", "TimedOut"):
            return {
                "ok": inv["Status"] == "Success",
                "status": inv["Status"],
                "exit_code": inv["ResponseCode"],
                "stdout": inv["StandardOutputContent"],
                "stderr": inv["StandardErrorContent"],
            }
    return {"ok": False, "status": "TimedOut", "exit_code": -1, "stdout": "", "stderr": "SSM command timed out"}


def describe_ec2_states() -> dict[str, Any]:
    session = boto_session()

    def query(node: NodeSpec) -> dict[str, Any]:
        ec2 = session.client("ec2", region_name=node.region)
        try:
            res = ec2.describe_instances(InstanceIds=[node.instance_id])["Reservations"][0]["Instances"][0]
            state = res["State"]["Name"]
            launch = res.get("LaunchTime")
            return {
                "name": node.name,
                "country": node.country,
                "region": node.region,
                "instance_id": node.instance_id,
                "private_ip": node.private_ip,
                "site_id": node.site_id,
                "role": node.role,
                "instance_type": res.get("InstanceType", node.instance_type),
                "state": state,
                "launch_time": launch.isoformat() if launch else None,
                "hourly_usd": node.hourly_usd if state == "running" else 0.0,
                "x": node.x,
                "y": node.y,
            }
        except (ClientError, BotoCoreError, KeyError, IndexError) as err:
            return {
                "name": node.name,
                "country": node.country,
                "region": node.region,
                "instance_id": node.instance_id,
                "private_ip": node.private_ip,
                "site_id": node.site_id,
                "role": node.role,
                "instance_type": node.instance_type,
                "state": "error",
                "error": str(err),
                "hourly_usd": 0.0,
                "x": node.x,
                "y": node.y,
            }

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(NODES)) as pool:
        items = list(pool.map(query, NODES))
    total_usd_hr = round(sum(item["hourly_usd"] for item in items), 4)
    return {"nodes": items, "hourly_usd": total_usd_hr}


def set_ec2_power(node_name: str, action: str) -> dict[str, Any]:
    if node_name not in NODES_BY_NAME:
        raise KeyError(f"unknown node {node_name}")
    node = NODES_BY_NAME[node_name]
    ec2 = boto_session().client("ec2", region_name=node.region)
    if action == "start":
        ec2.start_instances(InstanceIds=[node.instance_id])
    elif action == "stop":
        ec2.stop_instances(InstanceIds=[node.instance_id])
    elif action == "reboot":
        ec2.reboot_instances(InstanceIds=[node.instance_id])
    else:
        raise ValueError(f"unsupported power action {action}")
    BUS.emit("ec2_power", {"node": node_name, "action": action, "region": node.region})
    return {"ok": True, "node": node_name, "action": action}


def set_cluster_mode(mode: str) -> dict[str, Any]:
    session = boto_session()
    actions: list[tuple[NodeSpec, str]] = []
    if mode == "inference":
        actions = [(n, "start" if n.role == "hospital" else "stop") for n in NODES]
    elif mode == "training":
        actions = [(n, "start") for n in NODES]
    elif mode == "stop_all":
        actions = [(n, "stop") for n in NODES]
    else:
        raise ValueError(f"unknown mode {mode}")

    def apply(item: tuple[NodeSpec, str]) -> dict[str, Any]:
        node, act = item
        ec2 = session.client("ec2", region_name=node.region)
        if act == "start":
            ec2.start_instances(InstanceIds=[node.instance_id])
        else:
            ec2.stop_instances(InstanceIds=[node.instance_id])
        return {"node": node.name, "action": act}

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(actions)) as pool:
        results = list(pool.map(apply, actions))
    BUS.emit("cluster_mode", {"mode": mode, "results": results})
    return {"ok": True, "mode": mode, "results": results}


def sync_audit() -> dict[str, Any]:
    """Compare systemd units, installed releases, and regional SSM manifest/deny-list across all 4 hospitals."""
    session = boto_session()

    def inspect_region(node: NodeSpec) -> dict[str, Any]:
        ssm = session.client("ssm", region_name=node.region)
        manifest_ver = None
        manifest_models: list[str] = []
        deny_sha = None
        deny_count = 0
        try:
            m = ssm.get_parameter(Name="/medweave/serving/manifest")
            manifest_ver = m["Parameter"]["Version"]
            payload = json.loads(m["Parameter"]["Value"])
            manifest_models = [f"{item['model_name']}:{item['latest']['release_id'][:12]}" for item in payload.get("models", [])]
        except (ClientError, BotoCoreError, json.JSONDecodeError, KeyError, TypeError):
            manifest_models = []
        try:
            d = ssm.get_parameter(Name="/medweave/serving/deny-list")
            raw = d["Parameter"]["Value"]
            deny_sha = hashlib.sha256(raw.encode()).hexdigest()[:12]
            deny_count = len([ln for ln in raw.splitlines() if ln.strip() and not ln.lstrip().startswith("#")])
        except (ClientError, BotoCoreError, KeyError):
            deny_sha = None

        services = {}
        installed_releases: list[str] = []
        ready_json = None
        ssm_res = run_ssm_shell(
            node,
            [
                (
                    "for u in medweave-etcd medweave-site-agent medweave-inference-worker medweave-inference "
                    "medweave-control-plane; do "
                    "printf '%s=%s\\n' \"$u\" \"$(systemctl is-active \"$u.service\" 2>/dev/null || echo inactive)\"; done"
                ),
                "echo '---RELEASES---'",
                "ls -1 /opt/medweave/releases 2>/dev/null || true",
                "echo '---READY---'",
                "cat /opt/medweave/site/ready.json 2>/dev/null || true",
            ],
            timeout_s=20,
        )
        if ssm_res["ok"]:
            section = "services"
            for line in ssm_res["stdout"].splitlines():
                if line == "---RELEASES---":
                    section = "releases"
                elif line == "---READY---":
                    section = "ready"
                elif section == "services" and "=" in line:
                    k, v = line.split("=", 1)
                    services[k] = v.strip()
                elif section == "releases" and line.strip():
                    installed_releases.append(line.strip())
                elif section == "ready" and line.strip():
                    try:
                        ready_json = json.loads(line.strip())
                    except ValueError:
                        pass

        return {
            "node": node.name,
            "region": node.region,
            "site_id": node.site_id,
            "ssm_manifest_version": manifest_ver,
            "ssm_models": manifest_models,
            "ssm_deny_sha256": deny_sha,
            "ssm_deny_count": deny_count,
            "services": services,
            "installed_releases": [r[:12] for r in installed_releases],
            "ready": ready_json,
            "ssm_ok": ssm_res["ok"],
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(HOSPITALS)) as pool:
        rows = list(pool.map(inspect_region, HOSPITALS))
    return {"regions": rows}


def inject_fault(node_name: str, target: str, action: str) -> dict[str, Any]:
    """Execute real service fault/recovery via SSM on any hospital EC2 node."""
    if node_name not in NODES_BY_NAME or NODES_BY_NAME[node_name].role != "hospital":
        raise KeyError(f"unknown hospital node {node_name}")
    node = NODES_BY_NAME[node_name]
    service_map = {
        "worker": "medweave-inference-worker.service",
        "gateway": "medweave-inference.service",
        "agent": "medweave-site-agent.service",
    }
    if target not in service_map:
        raise ValueError(f"unknown target {target}")
    unit = service_map[target]
    if action == "stop":
        cmd = f"sudo systemctl stop {unit}"
    elif action == "kill":
        cmd = f"sudo systemctl kill -s SIGKILL {unit}"
    elif action == "freeze":
        cmd = f"pid=$(systemctl show -p MainPID --value {unit}); [ -n \"$pid\" ] && [ \"$pid\" != \"0\" ] && sudo kill -SIGSTOP \"$pid\""
    elif action == "thaw":
        cmd = f"pid=$(systemctl show -p MainPID --value {unit}); [ -n \"$pid\" ] && [ \"$pid\" != \"0\" ] && sudo kill -SIGCONT \"$pid\""
    elif action == "start":
        cmd = f"sudo systemctl start {unit}"
    elif action == "restart":
        cmd = f"sudo systemctl restart {unit}"
    else:
        raise ValueError(f"unsupported fault action {action}")

    res = run_ssm_shell(node, [cmd, f"systemctl is-active {unit} || true"], timeout_s=20)
    BUS.emit("chaos_fault", {"node": node_name, "target": target, "action": action, "result": res["stdout"].strip()})
    return {"ok": res["ok"], "node": node_name, "target": target, "action": action, "state": res["stdout"].strip(), "stderr": res["stderr"]}
