"""Figures for the original T2.1 comparison.

    python evidences/scripts/plot/t21_original.py

- figures/training/t21_original_accuracy_by_round: validation accuracy per round, both arms, one panel per seed;
- figures/training/t21_original_owner_learning_rates: the per-owner learning rate in each round.
"""

import csv
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import FIGURES, HOSPITALS, PROCESSED, SITE_COLOR, label, save_figure, style

SOURCE = PROCESSED / "training" / "t2.1-original"
ARM_STYLE = {"sequential": "-", "averaging": "--"}


def rows(name: str) -> list[dict]:
    with (SOURCE / name).open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def accuracy() -> None:
    import matplotlib.pyplot as plt

    series = defaultdict(list)
    for row in rows("evaluations.csv"):
        series[row["seed"], row["arm"], row["site"]].append((int(row["round"]), float(row["val_accuracy"])))
    seeds = sorted({key[0] for key in series})
    fig, axes = plt.subplots(1, len(seeds), figsize=(7.0, 2.3), sharey=True)
    for ax, seed in zip(axes, seeds, strict=True):
        for (s, arm, site), points in series.items():
            if s == seed:
                x, y = zip(*sorted(points), strict=True)
                ax.plot(x, y, ARM_STYLE[arm], color=SITE_COLOR[site], marker="o", markersize=3, linewidth=1)
        ax.set_title(f"seed {seed}")
        ax.set_xlabel("round")
        ax.set_xticks([1, 2, 3])
    axes[0].set_ylabel("validation accuracy")
    handles = [plt.Line2D([], [], color=SITE_COLOR[s], marker="o", markersize=3, label=label(s)) for s in HOSPITALS]
    handles += [plt.Line2D([], [], color="black", linestyle=ARM_STYLE[a], label=a) for a in ARM_STYLE]
    fig.legend(handles=handles, loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.08), frameon=False)
    save_figure(fig, FIGURES / "training" / "t21_original_accuracy_by_round")
    plt.close(fig)


def learning_rates() -> None:
    import matplotlib.pyplot as plt

    seed0 = [row for row in rows("learning_rates.csv") if row["seed"] == "0"]
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    width = 0.2
    for offset, site in enumerate(HOSPITALS):
        points = sorted((int(r["round"]), float(r["learning_rate"])) for r in seed0 if r["site"] == site)
        ax.bar([x + (offset - 1.5) * width for x, _ in points], [y for _, y in points], width, color=SITE_COLOR[site], label=label(site))
    ax.set_yscale("log")
    ax.set_xticks([1, 2, 3])
    ax.set_xlabel("round")
    ax.set_ylabel("owner learning rate")
    ax.legend(frameon=False, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 1.0))
    save_figure(fig, FIGURES / "training" / "t21_original_owner_learning_rates")
    plt.close(fig)


def main() -> int:
    style()
    accuracy()
    learning_rates()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
