"""The operator's reading of a fetched AWS run (`ops.fetch`): overlap, timing, parity, WAN and accuracy.

    python -m experiments.distributed.aws_run.analyze --nodes nodes.json --records DIR/records/<run> --run RUN --out summary.json

Every number comes from a record a host wrote: owner intervals from each hospital's `trace.jsonl` on its own
clock, calibrations from the leader host's `calibration.jsonl`, versions and contributions from the etcd
snapshot in `evidence.json`, reference updates from each hospital's `reference.json`, and accuracy from
each hospital's `evaluation.json`. Published Backbones are read from a hospital region's bucket.
"""

import argparse
import base64
import io
import json
import re
from pathlib import Path
from typing import Any

import torch

from coordinator.engine.fingerprint import fingerprint
from coordinator.session.payload import read_backbone
from experiments.distributed.overlap_bound import (
    DEFAULT_SLEW,
    Calibration,
    overlap_lower_bound,
)
from experiments.distributed.sync_backbone_avg import average_backbone_deltas

HOSPITALS = ("inst-1", "inst-2", "inst-3", "inst-4")
LEADER = "inst-3"


def read_lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def versions(evidence: dict[str, Any], run: str) -> dict[int, dict[str, Any]]:
    prefix = f"runs/{run}/versions/"
    return {int(key.rsplit("/", 1)[1]): value[0] for key, value in evidence["records"].items() if prefix in key}


def calibrations(records: Path) -> dict[str, list[Calibration]]:
    rounds = read_lines(records / LEADER / "calibration.jsonl")
    return {site: [Calibration(r[site]["at"], r[site]["offset"], r[site]["bound"]) for r in rounds] for site in HOSPITALS}


def owner_work(records: Path, round_number: int) -> dict[str, dict[str, Any]]:
    """Per owner, for one round: its batch-work interval and step counts on its own host clock."""
    work = {}
    for site in HOSPITALS:
        events = read_lines(records / site / "trace.jsonl")
        mine = [e for e in events if e["owner"] == site and e["site"] == site and re.search(rf"/r{round_number}-", e["contribution"])]
        start = min(e["value"] for e in mine if e["point"] == "batches-started")
        finish = max(e["value"] for e in mine if e["point"] == "batches-finished")
        served = [e for e in events if e["site"] == site and e["point"] == "provider-step" and re.search(rf"/r{round_number}-", e["contribution"])]
        work[site] = {"start": start, "finish": finish, "seconds": finish - start, "provider_for": sorted({e["owner"] for e in served}),
                      "provider_steps": len(served)}  # fmt: skip
    return work


def overlap(records: Path, round_number: int) -> dict[str, Any]:
    work = owner_work(records, round_number)
    bound = overlap_lower_bound({site: (w["start"], w["finish"]) for site, w in work.items()}, calibrations(records), DEFAULT_SLEW)
    cal = calibrations(records)
    owners = {
        site: {"seconds": round(w["seconds"], 2), "provider_for": w["provider_for"], "provider_steps": w["provider_steps"]}
        for site, w in work.items()
    }
    clocks = {
        site: {
            "samples": len(c),
            "max_bound_ms": round(max(x.bound for x in c) * 1000, 2),
            "offset_drift_ms": round((c[-1].offset - c[0].offset) * 1000, 3),
        }
        for site, c in cal.items()
    }
    return {
        "round": round_number,
        "owners": owners,
        "lower_bound_s": round(bound["lower_bound_s"], 3),
        "point_estimate_s": round(bound["point_estimate_s"], 3),
        "overlap_proven": bound["overlap_proven"],
        "calibration": clocks,
    }


def region_object(nodes: dict[str, Any], run: str, digest: str, site: str = LEADER) -> bytes:
    import boto3  # the operator's machine only: pip install -r infra/requirements-operator.txt

    node = nodes[site]
    s3 = boto3.client("s3", region_name=node["region"])
    return s3.get_object(Bucket=node["shared_bucket"], Key=f"runs/{run}/objects/sha256/{digest}")["Body"].read()


def parity(nodes: dict[str, Any], records: Path, run: str, evidence: dict[str, Any]) -> dict[str, Any]:
    """The published v1 against the sample-weighted merge of the four host-side reference updates."""
    found = versions(evidence, run)
    genesis, published = found[0], found[1]
    parent = read_backbone(region_object(nodes, run, genesis["artifact"]["digest"]), run, 0)
    merged_on_hosts = read_backbone(region_object(nodes, run, published["artifact"]["digest"]), run, 1)
    references = {site: json.loads((records / site / "reference.json").read_text()) for site in HOSPITALS}
    total = sum(r["samples"] for r in references.values())
    updates = {site: (torch.load(io.BytesIO(base64.b64decode(r["update"])), weights_only=True), r["samples"] / total) for site, r in references.items()}
    expected = average_backbone_deltas(parent, updates)
    differences = {name: float((merged_on_hosts[name].double() - expected[name].double()).abs().max()) for name in expected}
    return {
        "backbone_identical": fingerprint(expected) == fingerprint(merged_on_hosts),
        "backbone_max_abs_difference": max(differences.values()),
        "private_identical_on_each_host": {site: r["private_reference"] == r["private_committed"] for site, r in references.items()},
        "seconds_alone": {site: r["seconds_alone"] for site, r in references.items()},
        "samples": {site: r["samples"] for site, r in references.items()},
        "published_digest": published["artifact"]["digest"],
    }


def wan(path: Path) -> dict[str, dict[str, dict[str, float]]]:
    """`ping -q` summaries per measuring host: min, avg, max and mdev in ms, and loss."""
    matrix: dict[str, dict[str, dict[str, float]]] = {}
    for site, output in json.loads(path.read_text()).items():
        current = None
        for line in output.splitlines():
            if line.startswith("== "):
                current = line.split()[1]
            elif "packet loss" in line and current:
                matrix.setdefault(site, {})[current] = {"loss_pct": float(re.search(r"([\d.]+)% packet loss", line).group(1))}
            elif line.startswith("rtt") and current:
                low, avg, high, mdev = (float(x) for x in line.split("=")[1].split()[0].split("/"))
                matrix[site][current].update({"min_ms": low, "avg_ms": avg, "max_ms": high, "mdev_ms": mdev})
    return matrix


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Read a fetched AWS run")
    parser.add_argument("--nodes", type=Path, required=True)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    nodes = json.loads(args.nodes.read_text())
    evidence = json.loads((args.records / LEADER / "evidence.json").read_text())
    report = read_lines(args.records / LEADER / "report.jsonl")
    rounds = sorted({e["round_number"] for e in (a["assignment"] for r in report if r["kind"] == "trained" for a in r["attempts"])})
    summary: dict[str, Any] = {
        "run": args.run,
        "outcomes": [{k: e[k] for k in ("state", "closure", "version", "weights", "included", "excluded")} for e in report if e["kind"] == "outcome"],
        "overlap": [overlap(args.records, r) for r in rounds],
        "versions": {v: r["artifact"]["digest"] for v, r in versions(evidence, args.run).items()},
        "cursors": evidence["cursors"], "layouts": evidence["layouts"], "etcd": evidence["etcd"], "refusals": evidence["refusals"],
        "audits": evidence["audits"],
    }  # fmt: skip
    if all((args.records / site / "reference.json").exists() for site in HOSPITALS):
        summary["parity"] = parity(nodes, args.records, args.run, evidence)
    if all((args.records / site / "evaluation.json").exists() for site in HOSPITALS):
        summary["evaluation"] = {site: json.loads((args.records / site / "evaluation.json").read_text())["rounds"] for site in HOSPITALS}
    args.out.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("audits", "layouts")}, indent=2, default=str)[:6000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
