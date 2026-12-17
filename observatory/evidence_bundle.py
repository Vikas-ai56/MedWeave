"""Build the recorded-evidence bundle and sample images the Observatory page ships with.

    python -m observatory.evidence_bundle [--ref docs/ieee-paper] [--samples PATH/pathmnist.npz]

The page has to work with no backend and no AWS, so it reads one JSON file of recorded results. This script
writes it from three sources, keeping metrics only (no addresses, instance ids, account ids or log lines):

- `evidences/processed/**` and `evidences/manifest.csv`, read from a git ref with `git show` (the evidence
  lives on the paper branch), so the bundle names the exact commit it came from;
- `experiments/results/inference/*.json` in the working tree (the inference team's AWS measurements);
- `observatory/recorded/t53-overlap.json` (the local four-process replay).

With `--samples`, it also writes one PathMNIST test image per class (public dataset, CC BY 4.0) as PNG.
"""

import argparse
import csv
import io
import json
import struct
import subprocess
import zlib
from datetime import UTC, datetime
from pathlib import Path

from observatory import recorded

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "observatory" / "web"
OUT = WEB / "src" / "records" / "recorded.json"
SAMPLES = WEB / "public" / "samples"
INFERENCE = ROOT / "experiments" / "results" / "inference"
T53 = ROOT / "observatory" / "recorded" / "t53-overlap.json"
CLASS_NAMES = (
    "adipose", "background", "debris", "lymphocytes", "mucus", "smooth muscle",
    "normal colon mucosa", "cancer-associated stroma", "colorectal adenocarcinoma epithelium",
)  # fmt: skip


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True, encoding="utf-8").stdout


def _number(value: str) -> object:
    if value in ("True", "False"):
        return value == "True"
    try:
        number = float(value)
    except ValueError:
        return value
    return int(number) if number.is_integer() and "." not in value else number


def _rows(ref: str, path: str) -> list[dict]:
    text = _git("show", f"{ref}:evidences/{path}")
    return [{key: _number(value) for key, value in row.items()} for row in csv.DictReader(io.StringIO(text))]


def _source(ref: str, commit: str, path: str, date: str, environment: str, **extra: object) -> dict:
    return {"path": f"evidences/{path}", "ref": ref, "commit": commit[:7], "date": date, "environment": environment, **extra}


def _inference() -> dict:
    load = lambda name: json.loads((INFERENCE / f"{name}.json").read_text(encoding="utf-8"))
    matrix = load("matrix_4x4")
    pairs = [
        {"from": source, "to": target, "tcp_p50_ms": cell["tcp_connect_ms"]["p50_ms"], "cold_ms": round(cell["cold_infer_ms"], 2),
         "warm_p50_ms": cell["warm_infer_ms"]["p50_ms"], "warm_p95_ms": cell["warm_infer_ms"]["p95_ms"]}
        for source, row in matrix.items() for target, cell in row["targets"].items()
    ]  # fmt: skip
    scale_out = [
        {"nodes": step["node_count"], "clients": step["total_concurrent_clients"], "rps": step["cluster_throughput_rps"],
         "errors": step["total_errors"], "speedup": step["speedup_vs_1"], "efficiency_pct": step["scaling_efficiency_pct"],
         "per_node": [{"region": n["region"], "rps": n["throughput_rps"], "p50_ms": n["p50_ms"], "p95_ms": n["p95_ms"], "p99_ms": n.get("p99_ms")} for n in step["nodes"]]}
        for step in load("scale_out_and_concurrency").values() if isinstance(step, dict) and "node_count" in step
    ]  # fmt: skip
    up = load("scale_up_priority_loadbalance")
    scale_up = [{"slots": v["capacity"], "rps": v["throughput_rps"], "p50_ms": v["p50_ms"], "p95_ms": v["p95_ms"], "errors": v["err"]}
                for v in up["vertical_scale_up"].values()]  # fmt: skip
    priority = {key: value for key, value in up.items() if key != "vertical_scale_up"}
    availability = {
        name: {phase: {k: result[phase][k] for k in ("n", "ok", "availability", "forwarded_share", "p50_ms", "p95_ms", "served_by_counts")}
               for phase in ("before", "during", "after")} | {"overall": result["overall_availability"]}
        for name, result in load("availability_aws").items()
    }  # fmt: skip
    stay_down = load("worker_stay_down_neighbour")
    correctness = load("correctness_7180")
    decomposition = load("decomposition_and_bytes")
    return {
        "source": {"path": "experiments/results/inference/*.json", "report": "docs/inference/AWS_EVALUATION_REPORT.md", "date": "2026-12-16",
                   "environment": "AWS, four regions (inference deployment)", "release": correctness["release_id"][:12], "model": "path_cnn_v1-group (ONNX)"},
        "correctness": {"requested": correctness["requested"], "passed": correctness["passed"], "max_abs_error": correctness["max_abs_error_overall"],
                        "label_agreement": correctness["label_agreement_rate"], "cold_ms": round(correctness["cold_first_request_ms"], 2),
                        "warm": correctness["warm_latency_ms"]},
        "decomposition": decomposition,
        "matrix": pairs,
        "scale_out": scale_out,
        "scale_up": scale_up,
        "priority": priority,
        "availability": availability,
        "stay_down": stay_down,
    }  # fmt: skip


def _quantile(ordered: list[float], q: float) -> float:
    return round(ordered[min(len(ordered) - 1, int(q * len(ordered)))], 1)


def _cycles(rows: list[dict]) -> list[dict]:
    """Per-batch cycles summarised per run, round and owner -> provider link (the raw rows are ~0.9 MB)."""
    groups: dict[tuple, list[float]] = {}
    for row in rows:
        groups.setdefault((row["run"], row["round"], row["owner"], row["provider"]), []).append(row["cycle_ms"])
    summary = []
    for (run, round_, owner, provider), values in sorted(groups.items()):
        ordered = sorted(values)
        summary.append({"run": run, "round": round_, "owner": owner, "provider": provider, "batches": len(ordered),
                        "p50_ms": _quantile(ordered, 0.5), "p95_ms": _quantile(ordered, 0.95), "max_ms": round(ordered[-1], 1)})  # fmt: skip
    return summary


def build(ref: str) -> dict:
    commit = _git("rev-parse", ref).strip()
    aws = "AWS, four hospital regions and the Seoul witness (run g3-1216)"
    g3 = {name: _rows(ref, f"processed/aws/g3-1216/{name}.csv")
          for name in ("rounds", "owners", "intervals", "accuracy", "wan_icmp", "etcd", "parity", "refusals", "isolation")}  # fmt: skip
    g3["batch_cycles"] = _cycles(_rows(ref, "processed/aws/g3-1216/batch_cycles.csv"))
    return {
        "generated": datetime.now(UTC).strftime("%Y-%m-%d"),
        "ref": ref,
        "commit": commit[:7],
        "g3": g3 | {"source": _source(ref, commit, "processed/aws/g3-1216/", "2026-12-16", aws, cost_usd_estimate=0.85,
                                       cost_note="compute only, from on-demand prices; inter-region transfer not metered by the run")},
        "c2_failover": {"rows": _rows(ref, "processed/consensus/c2_failover.csv"),
                        "source": _source(ref, commit, "processed/consensus/c2_failover.csv", "2026-11-30", "local, five etcd voters on loopback")},
        "transport": {"bytes": _rows(ref, "processed/networking/transport_bench/bytes.csv"),
                      "latency": _rows(ref, "processed/networking/transport_bench/latency.csv"),
                      "source": _source(ref, commit, "processed/networking/transport_bench/", "2026-11-29", "local, loopback, 6 runs x 40 batches")},
        "local_overlap": {"rows": _rows(ref, "processed/training/local_overlap.csv"),
                          "source": _source(ref, commit, "processed/training/local_overlap.csv", "2026-12-01", "local, four hospital processes")},
        "noise": {"rows": _rows(ref, "processed/training/noise-comparison/final_round.csv"),
                  "source": _source(ref, commit, "processed/training/noise-comparison/final_round.csv", "2026-11-28", "local, one seed, 3 sequential rounds")},
        "t21": {"rows": _rows(ref, "processed/training/t2.1-original/summary.csv"),
                "source": _source(ref, commit, "processed/training/t2.1-original/summary.csv", "2026-11-28", "local, in process, 3 seeds")},
        "derived": _rows(ref, "processed/paper/derived.csv"),
        "claims": _rows(ref, "manifest.csv"),
        "inference": _inference(),
        "t53": json.loads(T53.read_text(encoding="utf-8")),
        "observatory": recorded.evidence(),
    }  # fmt: skip


def _png(pixels: bytes, width: int, height: int) -> bytes:
    rows = b"".join(b"\x00" + pixels[y * width * 3 : (y + 1) * width * 3] for y in range(height))
    chunk = lambda kind, data: struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(rows, 9)) + chunk(b"IEND", b"")


def samples(npz: Path) -> list[dict]:
    import numpy as np

    data = np.load(npz)
    images, labels = data["test_images"], data["test_labels"].reshape(-1)
    SAMPLES.mkdir(parents=True, exist_ok=True)
    picked = []
    for label in range(len(CLASS_NAMES)):
        index = int(np.flatnonzero(labels == label)[0])
        (SAMPLES / f"test-{index}.png").write_bytes(_png(images[index].tobytes(), 28, 28))
        picked.append({"index": index, "label": label, "name": CLASS_NAMES[label], "file": f"samples/test-{index}.png"})
    (SAMPLES / "index.json").write_text(json.dumps({"split": "test", "dataset": "PathMNIST (MedMNIST v2, CC BY 4.0)", "images": picked}, indent=1),
                                        encoding="utf-8")  # fmt: skip
    return picked


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ref", default="docs/ieee-paper", help="git ref holding evidences/ (default: docs/ieee-paper)")
    parser.add_argument("--samples", type=Path, help="pathmnist.npz to take one test image per class from")
    args = parser.parse_args()
    bundle = build(args.ref)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(bundle, indent=1), encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size:,} bytes) from {args.ref} @ {bundle['commit']}")
    if args.samples:
        print(f"wrote {len(samples(args.samples))} sample images to {SAMPLES.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
