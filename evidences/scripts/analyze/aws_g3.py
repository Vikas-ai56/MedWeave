"""Processed tables for AWS run g3-1216 (EXP-AWS-G3-1216), from `evidences/raw/aws/g3-1216/` only.

    python evidences/scripts/analyze/aws_g3.py

Writes `evidences/processed/aws/g3-1216/*.csv`:
- accuracy: per hospital and round, held-out test accuracy and loss (7,180 images);
- rounds: per round, the proven four-owner overlap lower bound, its point estimate and the slowest owner;
- owners: per round and hospital, its own epoch time, the hospital it served, and provider steps;
- intervals: each owner's batch-work interval mapped onto the leader's clock, with its uncertainty;
- batch_cycles: per owner→provider link, the time between consecutive forward steps on the provider (one
  host clock, so no cross-host offset enters);
- wan_icmp, parity, etcd, refusals, isolation.

Cross-host times use only `overlap_bound.offset_range` (calibrated offsets ± half the round trip, widened by
500 ppm slew); nothing subtracts raw timestamps of two hosts.
"""

import itertools
import json
import re
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import HOSPITALS, PROCESSED, RAW, REGION, write_csv

from experiments.distributed.aws_run.analyze import calibrations, owner_work, wan
from experiments.distributed.overlap_bound import DEFAULT_SLEW, offset_range

SOURCE = RAW / "aws" / "g3-1216"
OUT = PROCESSED / "aws" / "g3-1216"
RUNS = ("g3-parity", "g3-train")
IPS = {"10.10.1.15": "inst-1", "10.20.1.234": "inst-2", "10.30.1.39": "inst-3", "10.40.1.104": "inst-4", "10.50.1.208": "witness-w"}


def load(path: Path) -> Any:
    return json.loads(path.read_text())


def read_lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def accuracy() -> list[dict[str, Any]]:
    rows = []
    for site in HOSPITALS:
        for r in load(SOURCE / "records" / "g3-train" / site / "evaluation.json")["rounds"]:
            rows.append({"run": "g3-train", "site": site, "region": REGION[site], "round": r["round"], "version": r["version"],
                         "test_accuracy": r["accuracy"], "test_loss": r["loss"], "test_samples": r["samples"]})  # fmt: skip
    return rows


def rounds_and_owners() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rounds, owners = [], []
    for run in RUNS:
        for o in load(SOURCE / f"summary-{run}.json")["overlap"]:
            rounds.append({"run": run, "round": o["round"], "overlap_lower_bound_s": o["lower_bound_s"], "overlap_point_s": o["point_estimate_s"],
                           "overlap_proven": o["overlap_proven"], "slowest_owner_s": max(v["seconds"] for v in o["owners"].values()),
                           "fastest_owner_s": min(v["seconds"] for v in o["owners"].values()),
                           "max_calibration_bound_ms": max(c["max_bound_ms"] for c in o["calibration"].values()),
                           "max_offset_drift_ms": max(abs(c["offset_drift_ms"]) for c in o["calibration"].values())})  # fmt: skip
            for site, v in o["owners"].items():
                owners.append({"run": run, "round": o["round"], "site": site, "region": REGION[site], "owner_seconds": v["seconds"],
                               "serves_as_provider_for": v["provider_for"][0], "provider_steps": v["provider_steps"]})  # fmt: skip
    return rounds, owners


def intervals() -> list[dict[str, Any]]:
    rows = []
    for run in RUNS:
        records = SOURCE / "records" / run
        cal = calibrations(records)
        count = len(load(SOURCE / f"summary-{run}.json")["overlap"])
        for round_number in range(1, count + 1):
            work = owner_work(records, round_number)
            mapped = {}
            for site, w in work.items():
                (s_lo, s_hi), (f_lo, f_hi) = (offset_range(cal[site], w["start"], DEFAULT_SLEW), offset_range(cal[site], w["finish"], DEFAULT_SLEW))
                mapped[site] = {"start_earliest": w["start"] - s_hi, "start_latest": w["start"] - s_lo,
                                "finish_earliest": w["finish"] - f_hi, "finish_latest": w["finish"] - f_lo}  # fmt: skip
            origin = min(m["start_earliest"] for m in mapped.values())
            for site, m in mapped.items():
                rows.append({"run": run, "round": round_number, "site": site, "region": REGION[site],
                             **{k: round(v - origin, 4) for k, v in m.items()}, "owner_seconds": round(work[site]["seconds"], 3)})  # fmt: skip
    return rows


def batch_cycles() -> list[dict[str, Any]]:
    rows = []
    for run in RUNS:
        for site in HOSPITALS:
            steps: dict[str, list[dict[str, Any]]] = {}
            for e in read_lines(SOURCE / "records" / run / site / "trace.jsonl"):
                if e["point"] == "provider-step":
                    steps.setdefault(e["contribution"], []).append(e)
            for contribution, events in steps.items():
                events.sort(key=lambda e: e["t"])
                forwards = [e["t"] for e in events[0::2]]
                round_number = int(re.search(r"/r(\d+)-", contribution).group(1))
                for index, (a, b) in enumerate(itertools.pairwise(forwards)):
                    rows.append({"run": run, "round": round_number, "owner": events[0]["owner"], "provider": site, "batch": index + 1,
                                 "cycle_ms": round(1000 * (b - a), 3)})  # fmt: skip
    return rows


def wan_icmp() -> list[dict[str, Any]]:
    rows = []
    for source, row in wan(SOURCE / "wan.json").items():
        for target, v in row.items():
            rows.append({"from": source, "to": IPS.get(target, target), "samples": 50, "min_ms": v["min_ms"], "avg_ms": v["avg_ms"],
                         "max_ms": v["max_ms"], "mdev_ms": v["mdev_ms"], "loss_pct": v["loss_pct"]})  # fmt: skip
    return rows


def parity() -> list[dict[str, Any]]:
    p = load(SOURCE / "summary-g3-parity.json")["parity"]
    owners = {o: v for o, v in load(SOURCE / "summary-g3-parity.json")["overlap"][0]["owners"].items()}
    return [{"site": s, "region": REGION[s], "private_identical": p["private_identical_on_each_host"][s], "backbone_identical": p["backbone_identical"],
             "backbone_max_abs_difference": p["backbone_max_abs_difference"], "seconds_alone_in_process": p["seconds_alone"][s],
             "seconds_across_regions": owners[s]["seconds"], "samples": p["samples"][s]} for s in HOSPITALS]  # fmt: skip


def etcd_refusals_isolation() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    etcd, refusals, isolation = [], [], []
    for run in RUNS:
        s = load(SOURCE / f"summary-{run}.json")
        etcd.append({"run": run, "rounds": len(s["outcomes"]), "published_complete": sum(o["state"] == "published" and o["closure"] == "complete" for o in s["outcomes"]),
                     "keys": s["etcd"]["keys"], "revision": s["etcd"]["revision"], "largest_value_bytes": s["etcd"]["largest_value_bytes"]})  # fmt: skip
        for check, result in s["refusals"].items():
            refusals.append({"run": run, "attempt": check, "expected": "refused", "observed": result, "refused": result.startswith("refused")})
        for site, files in s["audits"].items():
            foreign = [f for f in files if any(o in f for o in HOSPITALS if o != site)]
            isolation.append({"run": run, "site": site, "files_opened": len(files), "foreign_files_opened": len(foreign)})
    return etcd, refusals, isolation


def main() -> int:
    rounds, owners = rounds_and_owners()
    etcd, refusals, isolation = etcd_refusals_isolation()
    tables = {"accuracy": accuracy(), "rounds": rounds, "owners": owners, "intervals": intervals(), "batch_cycles": batch_cycles(),
              "wan_icmp": wan_icmp(), "parity": parity(), "etcd": etcd, "refusals": refusals, "isolation": isolation}  # fmt: skip
    for name, rows in tables.items():
        print(write_csv(OUT / f"{name}.csv", rows).relative_to(OUT.parents[2]), len(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
