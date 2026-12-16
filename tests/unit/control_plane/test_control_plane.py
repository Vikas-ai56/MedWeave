"""Unit tests for the MedWeave Control Plane backend."""

from __future__ import annotations

import asyncio

from fastapi.testclient import TestClient

from control_plane import aws_ops, registry_ops, training_ops
from control_plane.app import app
from control_plane.events import EventBus


def test_event_bus_recent_and_subscriber() -> None:
    bus = EventBus(maxlen=5)
    for i in range(7):
        bus.emit("ping", {"idx": i})
    recent = bus.recent(since=0, limit=10)
    assert len(recent) == 5
    assert [e["idx"] for e in recent] == [2, 3, 4, 5, 6]
    assert [e["idx"] for e in bus.recent(since=5, limit=10)] == [5, 6]

    async def check_sub() -> dict:
        loop = asyncio.get_running_loop()
        q = bus.subscribe(loop)
        bus.emit("live", {"ok": True})
        item = await q.get()
        bus.unsubscribe(loop, q)
        return item

    received = asyncio.run(check_sub())
    assert received["kind"] == "live"
    assert received["ok"] is True


def test_api_healthz_and_overview_with_mocked_ec2(monkeypatch) -> None:
    monkeypatch.setattr(
        aws_ops,
        "describe_ec2_states",
        lambda: {
            "nodes": [
                {
                    "name": "mumbai",
                    "country": "India",
                    "region": "ap-south-1",
                    "instance_id": "i-0f85b145c681df193",
                    "private_ip": "10.10.2.5",
                    "site_id": "inst-1",
                    "role": "hospital",
                    "instance_type": "c7i.xlarge",
                    "hourly_usd": 0.1785,
                    "state": "running",
                    "launch_time": None,
                }
            ],
            "hourly_usd": 0.1785,
        },
    )
    client = TestClient(app)
    res = client.get("/api/healthz")
    assert res.status_code == 200
    assert res.json()["ok"] is True

    ov = client.get("/api/overview")
    assert ov.status_code == 200
    body = ov.json()
    assert body["ec2"]["hourly_usd"] == 0.1785
    assert len(body["nodes_meta"]) == 5


def test_api_validation_and_csv_export(monkeypatch) -> None:
    monkeypatch.setattr(
        aws_ops,
        "describe_ec2_states",
        lambda: {"instances": [], "running_count": 0, "running_hourly_usd": 0.0, "ts": 1.0},
    )
    monkeypatch.setattr(
        aws_ops,
        "sync_audit",
        lambda: {"nodes": [], "parity": {"all_in_sync": True}},
    )
    from control_plane import inference_ops

    monkeypatch.setattr(
        inference_ops,
        "probe_gateways_status",
        lambda: {"gateways": [], "ts": 1.0},
    )
    client = TestClient(app)
    bad_power = client.post("/api/ec2/power", json={"node": "unknown", "action": "start"})
    assert bad_power.status_code == 400

    bad_deny = client.post("/api/security/denylist", json={"action": "revoke", "fingerprint": "not-sha256"})
    assert bad_deny.status_code == 400

    csv_resp = client.get("/api/export?format=csv")
    assert csv_resp.status_code == 200
    assert "text/csv" in csv_resp.headers["content-type"]
    assert "seq,timestamp,kind,site_id" in csv_resp.text


def test_training_report_state_machine() -> None:
    mgr = training_ops.TrainingManager()
    mgr._active = {
        "run_id": "r1",
        "status": "starting",
        "config": {"leader": "inst-1", "hospitals": ["inst-1", "inst-2"], "rounds": 2},
        "current_round": 0,
        "leader_fence": None,
        "head_version": None,
        "sites": {
            "inst-1": {"status": "idle", "round": 0, "loss": None, "accuracy": None, "samples": 0, "verdict": None},
            "inst-2": {"status": "idle", "round": 0, "loss": None, "accuracy": None, "samples": 0, "verdict": None},
        },
        "rounds_history": [],
    }
    r = mgr._apply_report_event({"kind": "leader", "fence": {"term": 2}}, 0)
    assert mgr._active["status"] == "running"
    r = mgr._apply_report_event({"kind": "window-opened", "window": {"round_number": 1}}, r)
    assert r == 1
    assert mgr._active["current_round"] == 1
    r = mgr._apply_report_event(
        {
            "kind": "trained",
            "attempts": [
                {"owner": "inst-1", "completion": "committed", "summary": {"loss": 0.42, "accuracy": 0.85, "samples": 100}},
                {"owner": "inst-2", "completion": "committed", "summary": {"loss": 0.50, "accuracy": 0.81, "samples": 100}},
            ],
        },
        r,
    )
    assert len(mgr._active["rounds_history"]) == 1
    assert mgr._active["rounds_history"][0]["avg_loss"] == 0.46
    r = mgr._apply_report_event({"kind": "outcome", "included": ["c1", "c2"], "version": 3, "closure": "complete"}, r)
    assert mgr._active["head_version"] == 3
    mgr._apply_report_event({"kind": "done"}, r)
    assert mgr._active["status"] == "completed"


def test_denylist_parser() -> None:
    fp = "a" * 64
    parsed = registry_ops._parse_deny_list_text(f"# header\n{fp.upper()} # note\ninvalid\n")
    assert parsed == {fp}
