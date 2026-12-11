"""Recorded runs and the evidence table.

`replay(run_dir)` turns a four-process run's per-hospital traces into the "train together" timeline: each
owner's batch work (start and finish) and every Backbone step its provider ran for it, in ms on the shared
clock basis the launcher calibrated. The T5.3 run is bundled as `recorded/t53-overlap.json` so the screen
works on a machine without `.medweave_local`; regenerate it with

    python -m observatory.recorded .medweave_local/t53/run-20261201T103016
"""

import json
import sys
from pathlib import Path

from observatory.narration import letter

HERE = Path(__file__).resolve().parent
BUNDLED = HERE / "recorded" / "t53-overlap.json"
HOSPITALS = ("inst-1", "inst-2", "inst-3", "inst-4")


def replay(overlap_dir: Path, evidence: dict) -> dict:
    events = [json.loads(line) for site in HOSPITALS for line in (overlap_dir / "trace" / f"{site}.jsonl").read_text(encoding="utf-8").splitlines()]
    starts = {e["owner"]: e["value"] for e in events if e["point"] == "batches-started" and e["site"] == e["owner"]}
    ends = {e["owner"]: e["value"] for e in events if e["point"] == "batches-finished" and e["site"] == e["owner"]}
    origin = min(starts.values())

    def ms(t: float) -> float:
        return round((t - origin) * 1000, 2)

    owners = []
    for site in HOSPITALS:
        steps = sorted(e["value"] for e in events if e["point"] == "provider-step" and e["owner"] == site)
        provider = next(e["provider"] for e in events if e["owner"] == site and e["point"] == "batches-started")
        owners.append({"site": site, "letter": letter(site), "provider": letter(provider), "start_ms": ms(starts[site]), "end_ms": ms(ends[site]),
                       "steps_ms": [ms(t) for t in steps], "pid": next(e["pid"] for e in events if e["site"] == site)})  # fmt: skip
    timeline = evidence["timeline"]
    bounds = [c["bound_us"] for phase in evidence["calibration"].values() for c in phase.values()]
    return {
        "owners": owners, "overlap_ms": timeline["all_four_overlap_ms"], "latest_start_ms": timeline["latest_start_ms"],
        "earliest_finish_ms": timeline["earliest_finish_ms"], "span_ms": max(o["end_ms"] for o in owners),
        "clock_bound_us": max(bounds), "budget": evidence["committed"]["cursors"]["inst-1"],
        "matches": evidence["matches"], "processes": 11,
    }  # fmt: skip


def bundled() -> dict:
    return json.loads(BUNDLED.read_text(encoding="utf-8"))


# Every number on the evidence screen, where it was measured, and the file that holds the record.
HEADLINES = [
    {"value": "931", "label": "tests passing, none skipped", "revision": "ef37389", "date": "2026-12-02",
     "source": "docs/distributed/WORKLOG.md · 2026-12-02 entry (full suite with live etcd, 10 min 33 s)"},
    {"value": "−50.1%", "label": "bytes per batch, direct vs relay", "revision": "8cee4b0", "date": "2026-11-29",
     "source": "PROGRESS T3.7: 6,422,858 direct vs 12,861,042 relayed bytes per batch, localhost"},
    {"value": "0.99–1.61 s", "label": "new etcd leader with 2 of 5 voters down", "revision": "4ac2ad4", "date": "2026-11-30",
     "source": "PROGRESS C2: 6 runs, 72 checks, loopback voters"},
]  # fmt: skip

PROPERTIES = [
    {"property": "Reliability", "status": "Shown", "evidence": "Lost, repeated, delayed and reordered messages never cause a second step; a killed coordinator's round still lands once.",
     "items": "T3.2, T3.3, T3.6, C5, T5.3"},
    {"property": "Concurrency", "status": "Shown", "evidence": "Four hospital processes trained at once for 1,029.1 ms (±0.07 ms), equal to the same-work reference.",
     "items": "T5.1, T5.3"},
    {"property": "Availability", "status": "Partial", "evidence": "Coordinator and etcd-leader failover shown on one machine. Losing a whole region is not tested yet.",
     "items": "C2, C5, C6"},
    {"property": "Efficiency", "status": "Partial", "evidence": "Half the bytes per batch on the direct path. No faster time-to-accuracy yet.",
     "items": "T3.7"},
    {"property": "Load balancing", "status": "Partial", "evidence": "A lost provider's work is reassigned and still matches the reference. No load-aware placement.",
     "items": "T4.2"},
    {"property": "Priority", "status": "Built", "evidence": "Urgent, routine and batch serving with per-hospital ceilings, on feature/inference-node.",
     "items": "serving/node/scheduler.py @ 6cf2b07"},
    {"property": "Scale out", "status": "Pending", "evidence": "The 1 vs 2 vs 4 owner benchmark has not been run.", "items": "G5"},
    {"property": "Scale up", "status": "Pending", "evidence": "The CPU and thread-count benchmark has not been run.", "items": "G5"},
]  # fmt: skip

HONEST = {
    "title": "What did not work",
    "text": "Averaging all four updates at once scored 9.93 points lower than letting the hospitals take turns, at equal "
            "work (3 seeds: −8.54, −12.37, −8.89). So concurrency is shown as a systems property here, not as a better "
            "model. Whether to keep it as the phase-4 target is a team decision that is still open.",
    "revision": "523a251", "source": "PROGRESS T2.1 and DECISIONS",
}  # fmt: skip


def evidence() -> dict:
    return {"headlines": HEADLINES, "properties": PROPERTIES, "honest": HONEST}


def main(run_dir: str) -> None:
    root = Path(run_dir)
    evidence_ = json.loads((root / "evidence.json").read_text(encoding="utf-8"))
    BUNDLED.parent.mkdir(exist_ok=True)
    data = replay(root / "overlap", evidence_["overlap"])
    data |= {"run": root.name, "revision": "970e971", "date": "2026-12-01", "data": "PathMNIST partitions (real images)",
             "kill": {k: evidence_["kill"][k] for k in ("leader_lapse_s", "old_fence_epoch", "successor_fence", "outcome", "late", "replay", "versions", "matches")}}
    BUNDLED.write_text(json.dumps(data, indent=1, default=str), encoding="utf-8")
    print(f"wrote {BUNDLED} ({BUNDLED.stat().st_size} bytes)")


if __name__ == "__main__":
    main(sys.argv[1])
