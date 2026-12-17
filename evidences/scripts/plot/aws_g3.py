"""Figures for AWS run g3-1216 from `evidences/processed/aws/g3-1216/` (run analyze/aws_g3.py first).

    python evidences/scripts/plot/aws_g3.py

Each figure is written as PDF (vector, for LaTeX) and 300 dpi PNG under `evidences/figures/`.
"""

import csv
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import FIGURES, HOSPITALS, PROCESSED, SITE_COLOR, label, save_figure, style

DATA = PROCESSED / "aws" / "g3-1216"
NOTE = "AWS run g3-1216, 4 x c7i.xlarge + t3.small witness, single run"


def rows(name: str) -> list[dict[str, str]]:
    with (DATA / f"{name}.csv").open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def accuracy(plt) -> list[Path]:
    data = rows("accuracy")
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    for site in HOSPITALS:
        points = sorted((int(r["round"]), 100 * float(r["test_accuracy"])) for r in data if r["site"] == site)
        ax.plot([p[0] for p in points], [p[1] for p in points], marker="o", ms=3, lw=1.2, color=SITE_COLOR[site], label=label(site))
    ax.set_xlabel("Round (published Backbone version)")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_xticks(range(1, 6))
    ax.set_title("Held-out test accuracy per hospital (n = 7,180 images each)")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="y", lw=0.3, alpha=0.5)
    return save_figure(fig, FIGURES / "training" / "g3_test_accuracy_by_round")


def gantt(plt) -> list[Path]:
    data = rows("intervals")
    bounds = {(r["run"], int(r["round"])): float(r["overlap_lower_bound_s"]) for r in rows("rounds")}
    panels = [("g3-parity", 1)] + [("g3-train", n) for n in range(1, 6)]
    fig, axes = plt.subplots(len(panels), 1, figsize=(3.4, 4.6), sharex=True)
    for ax, (run, number) in zip(axes, panels, strict=True):
        chosen = {r["site"]: r for r in data if r["run"] == run and int(r["round"]) == number}
        latest_start = max(float(r["start_latest"]) for r in chosen.values())
        for y, site in enumerate(HOSPITALS):
            r = chosen[site]
            start, finish = float(r["start_latest"]), float(r["finish_earliest"])
            ax.barh(y, finish - start, left=start, height=0.6, color=SITE_COLOR[site])
            ax.plot([float(r["start_earliest"]), float(r["start_latest"])], [y, y], color="black", lw=0.8)
            ax.plot([float(r["finish_earliest"]), float(r["finish_latest"])], [y, y], color="black", lw=0.8)
        ax.axvspan(latest_start, latest_start + bounds[(run, number)], color="0.85", zorder=0)
        ax.set_yticks(range(4), [s.replace("inst-", "") for s in HOSPITALS])
        ax.set_ylabel(f"{'P' if run == 'g3-parity' else 'T'}{number}", rotation=0, ha="right", va="center", labelpad=14)
        ax.invert_yaxis()
    axes[-1].set_xlabel("Seconds on the leader's clock (bars: certain interval; whiskers: clock uncertainty)")
    axes[0].set_title("Owner batch work per round; grey = proven four-owner overlap", fontsize=7)
    handles = [plt.Rectangle((0, 0), 1, 1, color=SITE_COLOR[s]) for s in HOSPITALS]
    fig.legend(handles, [label(s) for s in HOSPITALS], loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.06))
    return save_figure(fig, FIGURES / "training" / "g3_concurrency_gantt")


def owner_times(plt) -> list[Path]:
    data = [r for r in rows("owners") if r["run"] == "g3-train"]
    bounds = sorted((int(r["round"]), float(r["overlap_lower_bound_s"])) for r in rows("rounds") if r["run"] == "g3-train")
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    width = 0.2
    for i, site in enumerate(HOSPITALS):
        values = sorted((int(r["round"]), float(r["owner_seconds"])) for r in data if r["site"] == site)
        ax.bar([v[0] + (i - 1.5) * width for v in values], [v[1] for v in values], width, color=SITE_COLOR[site], label=label(site))
    ax.plot([b[0] for b in bounds], [b[1] for b in bounds], color="black", lw=1, ls="--", marker="_", label="Proven overlap (lower bound)")
    ax.set_xlabel("Round (round 1: fixed ring; later: adaptive placement)")
    ax.set_ylabel("Seconds")
    ax.set_xticks(range(1, 6))
    ax.set_title("Owner epoch time across regions (351 batches of 64)")
    ax.legend(frameon=False, fontsize=6, ncol=2, loc="upper right")
    return save_figure(fig, FIGURES / "training" / "g3_owner_epoch_seconds")


def wan_heatmap(plt) -> list[Path]:
    import numpy as np

    data = rows("wan_icmp")
    sites = [*HOSPITALS, "witness-w"]
    grid = np.full((5, 5), np.nan)
    for r in data:
        grid[sites.index(r["from"]), sites.index(r["to"])] = float(r["avg_ms"])
    fig, ax = plt.subplots(figsize=(3.4, 2.8))
    image = ax.imshow(grid, cmap="cividis")
    for i in range(5):
        for j in range(5):
            if not np.isnan(grid[i, j]):
                ax.text(j, i, f"{grid[i, j]:.0f}", ha="center", va="center", fontsize=7, color="white" if grid[i, j] < 110 else "black")
    names = [label(s).replace("witness-w", "witness") for s in sites]
    ax.set_xticks(range(5), names, rotation=35, ha="right")
    ax.set_yticks(range(5), names)
    ax.set_xlabel("To")
    ax.set_ylabel("From")
    ax.set_title("ICMP round-trip time, ms (avg of 50, 0% loss)")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="ms")
    return save_figure(fig, FIGURES / "networking" / "g3_icmp_rtt_heatmap")


def cycles(plt) -> list[Path]:
    data = [r for r in rows("batch_cycles") if r["run"] == "g3-train"]
    links = defaultdict(list)
    for r in data:
        links[(r["owner"], r["provider"])].append(float(r["cycle_ms"]))
    order = sorted(links, key=lambda k: sorted(links[k])[len(links[k]) // 2])
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    parts = ax.violinplot([links[k] for k in order], showmedians=True, showextrema=False, widths=0.8)
    for body, key in zip(parts["bodies"], order, strict=True):
        body.set_facecolor(SITE_COLOR[key[0]])
        body.set_alpha(0.7)
    ax.set_xticks(range(1, len(order) + 1), [f"{o[-1]}→{p[-1]}" for o, p in order])
    for x, key in enumerate(order, start=1):
        ax.text(x, max(links[key]) * 1.08, f"{len(links[key])}", ha="center", fontsize=5.5, color="0.35")
    ax.set_ylabel("Batch cycle on provider (ms)")
    ax.set_xlabel("Owner→provider link (colour = owner; number = batches)")
    ax.set_title("Per-batch cycle time per link, run g3-train")
    ax.set_yscale("log")
    return save_figure(fig, FIGURES / "networking" / "g3_batch_cycle_by_link")


def main() -> int:
    style()
    import matplotlib.pyplot as plt

    for make in (accuracy, gantt, owner_times, wan_heatmap, cycles):
        paths = make(plt)
        plt.close("all")
        print(*[p.relative_to(FIGURES.parent) for p in paths])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
