"""Tabulate the original T2.1 comparison (sequential vs synchronous Backbone averaging), unchanged.

    python evidences/scripts/analyze/t21_original.py

Reads raw/training/t2.1-sync-avg-original and writes processed/training/t2.1-original/:
- evaluations.csv: validation accuracy per seed, arm, round and hospital;
- learning_rates.csv: the learning rate each owner used in each round (identical in both arms);
- summary.csv: final macro accuracy per seed and arm, and the paired difference.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import HOSPITALS, PROCESSED, RAW, write_csv

SOURCE = RAW / "training" / "t2.1-sync-avg-original"
TARGET = PROCESSED / "training" / "t2.1-original"
ARMS = ("sequential", "averaging")


def load(seed: int, arm: str) -> dict:
    return json.loads((SOURCE / f"seed{seed}_{arm}.json").read_text(encoding="utf-8"))


def seeds() -> list[int]:
    return sorted(int(p.stem.split("_")[0].removeprefix("seed")) for p in SOURCE.glob("seed*_averaging.json"))


def evaluations() -> list[dict]:
    return [
        {"seed": seed, "arm": arm, "round": index + 1, "site": site, "val_accuracy": round(scores[site], 6)}
        for seed in seeds()
        for arm in ARMS
        for index, scores in enumerate(load(seed, arm)["evaluations"])
        for site in HOSPITALS
    ]


def learning_rates() -> list[dict]:
    rows = []
    for seed in seeds():
        both = [load(seed, arm)["learning_rates"] for arm in ARMS]
        if both[0] != both[1]:
            raise SystemExit(f"seed {seed}: the arms used different learning rates")
        rows += [
            {"seed": seed, "round": index + 1, "site": site, "learning_rate": rate}
            for site in HOSPITALS
            for index, rate in enumerate(both[0][site])
        ]
    return rows


def summary() -> list[dict]:
    data = json.loads((SOURCE / "summary.json").read_text(encoding="utf-8"))
    return [
        {
            "seed": seed,
            "macro_sequential": round(values["macro_sequential"], 6),
            "macro_averaging": round(values["macro_averaging"], 6),
            "difference_pp": round(values["macro_difference_pp"], 3),
            "worst_site_difference_pp": round(values["worst_site_difference_pp"], 3),
        }
        for seed, values in sorted(data["seeds"].items())
    ]


def main() -> int:
    TARGET.mkdir(parents=True, exist_ok=True)
    write_csv(TARGET / "evaluations.csv", evaluations())
    write_csv(TARGET / "learning_rates.csv", learning_rates())
    rows = summary()
    write_csv(TARGET / "summary.csv", rows)
    mean = sum(row["difference_pp"] for row in rows) / len(rows)
    print(f"{len(rows)} seeds, mean macro difference {mean:+.2f} pp")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
