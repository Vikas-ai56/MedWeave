"""Compare a deployed inference path with the same release's local ONNX chain.

Run with ``python -m serving.deploy.smoke``. The JSON report contains timings and aggregate correctness
only; it never writes images, tensors, or prediction values.
"""

import argparse
import json
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from serving.artifacts import read_backbone, read_release
from serving.client import (
    Credentials,
    InferenceClient,
    InvalidOutput,
    NotAnswered,
    Rejected,
)
from serving.contract import RequestClass


def compare(client: InferenceClient, backbone, inputs: dict[str, np.ndarray]) -> tuple[bool, float, bool, float]:
    """Return tolerance, maximum-error, and labelled top-class checks for a generic named input sample."""
    cut = client.plugs.head.run(inputs)
    features = backbone.run(cut)
    expected = client.plugs.tail.run(features)
    started = time.perf_counter()
    observed = client.predict(inputs, request_class=RequestClass.URGENT)
    elapsed_ms = (time.perf_counter() - started) * 1000
    errors = []
    labels_agree = True
    for name, expected_values in expected.items():
        actual_values = observed.outputs.get(name)
        if actual_values is None or actual_values.shape != expected_values.shape:
            return False, float("inf"), False, elapsed_ms
        errors.append(float(np.max(np.abs(actual_values - expected_values), initial=0.0)))
        labels = observed.labels.get(name)
        if labels and int(actual_values.argmax()) != int(expected_values.argmax()):
            labels_agree = False
    maximum = max(errors, default=0.0)
    return maximum <= 1e-3 and labels_agree, maximum, labels_agree, elapsed_ms


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m serving.deploy.smoke")
    parser.add_argument("release", type=Path)
    parser.add_argument("dataset", type=Path, help="NPZ with arrays named for the Head inputs; first dimension is samples")
    parser.add_argument("--site", required=True)
    parser.add_argument("--node", action="append", required=True, help="host:port; repeatable")
    parser.add_argument("--authority", type=Path, required=True)
    parser.add_argument("--cert", type=Path, required=True)
    parser.add_argument("--key", type=Path, required=True)
    parser.add_argument("--head")
    parser.add_argument("--tail")
    parser.add_argument("--count", type=int, help="number of images; defaults to the full test set")
    parser.add_argument("--deadline", type=float, default=5.0)
    parser.add_argument("--out", type=Path, default=Path("experiments/results/inference/deployed_smoke.json"))
    args = parser.parse_args(argv)

    manifest = read_release(args.release)
    head = args.head or next(card.name for card in manifest.heads if card.site_id == args.site)
    tail = args.tail or next(card.name for card in manifest.tails if card.site_id == args.site)
    client = InferenceClient(
        args.release,
        args.site,
        head,
        tail,
        args.node,
        Credentials(args.authority, args.cert, args.key),
    )
    try:
        backbone = read_backbone(args.release, client.manifest)
        input_names = tuple(spec.name for spec in client.plugs.head_card.inputs)
        with np.load(args.dataset, allow_pickle=False) as archive:
            missing = set(input_names) - set(archive.files)
            if missing:
                parser.error(f"dataset NPZ is missing Head input fields: {sorted(missing)}")
            arrays = {name: archive[name] for name in input_names}
        lengths = {len(values) for values in arrays.values()}
        if len(lengths) != 1:
            parser.error("all Head input arrays must have the same sample count")
        total = next(iter(lengths), 0)
        count = total if args.count is None else min(args.count, total)
        if count < 1:
            parser.error("the selected test set must contain at least one image")
        records = []
        passed = 0
        cold_ms = None
        for index in range(count):
            try:
                correct, max_abs_error, label_agreement, elapsed_ms = compare(
                    client, backbone, {name: values[index : index + 1] for name, values in arrays.items()}
                )
                if cold_ms is None:
                    cold_ms = elapsed_ms
                passed += int(correct)
                records.append(
                    {
                        "index": index,
                        "passed": correct,
                        "max_abs_error": max_abs_error,
                        "label_agreement": label_agreement,
                        "elapsed_ms": round(elapsed_ms, 3),
                    }
                )
            except (NotAnswered, Rejected, InvalidOutput, ValueError) as error:
                records.append({"index": index, "passed": False, "error": type(error).__name__})
        warm = [row["elapsed_ms"] for row in records[1:] if row["passed"]]
        report = {
            "created_at": datetime.now(UTC).isoformat(),
            "model": client.model_name,
            "release_id": client.release_id,
            "site_id": args.site,
            "endpoint_count": len(args.node),
            "requested": count,
            "passed": passed,
            "failed": count - passed,
            "tolerance": 1e-3,
            "cold_first_request_ms": cold_ms,
            "warm_latency_ms": latency_summary(warm),
            "requests": records,
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"{passed}/{count} passed; report: {args.out}")
        return 0 if passed == count else 1
    finally:
        client.close()


def latency_summary(samples: list[float]) -> dict[str, float | None]:
    if not samples:
        return {"p50_ms": None, "p95_ms": None, "p99_ms": None}
    return {
        "p50_ms": round(float(np.percentile(samples, 50)), 3),
        "p95_ms": round(float(np.percentile(samples, 95)), 3),
        "p99_ms": round(float(np.percentile(samples, 99)), 3),
    }


if __name__ == "__main__":
    raise SystemExit(main())
