"""Figures and a results table for the curated PathMNIST runs.

    python -m experiments.pathmnist.report               # latest reproduction in mlflow.db -> docs/figures/

`reproduce.py` calls `build` itself; run this module to redraw the figures
without retraining. It reads only MLflow: parent-run summaries, the per-round
metrics of every repeat, and each repeat's `test_logits.pt`.
"""

import argparse
import os
import statistics
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from mlflow import MlflowClient
from sklearn.metrics import confusion_matrix, roc_curve

from experiments.pathmnist.data import CLASS_LABELS, CLASS_NAMES

REPO_ROOT = Path(__file__).resolve().parents[2]
STEP_ORDER = ("1", "2", "3", "reference")
LABELS = {
    "1": "Step 1: baseline",
    "2": "Step 2: + augmentation",
    "3": "Step 3: + GroupNorm, weight decay, cosine LR",
    "reference": "Reference: centralized baseline",
}
SHORT_LABELS = {
    "1": "Step 1\nbaseline",
    "2": "Step 2\n+ augmentation",
    "3": "Step 3\n+ GroupNorm,\nWD, cosine",
    "reference": "Reference\ncentralized",
}
SURFACE, INK, INK_2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e7e6e1"
STEP_COLORS = {"1": "#2a78d6", "2": "#eb6834", "3": "#1baf7a", "reference": INK_2}
STEP_LINES = {"1": "-", "2": "-", "3": "-", "reference": (0, (4, 3))}
METRICS = {"accuracy": "Accuracy", "macro_f1": "Macro F1", "auc": "ROC AUC"}
SPLITS = {"training": ("train_eval", "o", MUTED), "validation": ("val", "s", INK_2), "test": ("test", "D", INK)}
FPR_GRID = np.logspace(-3, 0, 300)

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK_2, "axes.titlecolor": INK, "axes.titlesize": 11,
    "axes.titleweight": "semibold", "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "xtick.color": INK_2, "ytick.color": INK_2,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.frameon": False, "legend.fontsize": 9,
    "font.size": 10, "lines.linewidth": 2,
})


@dataclass(frozen=True)
class StepRuns:
    key: str
    name: str
    summary: Mapping[str, float]
    children: Sequence[str]


def load(client: MlflowClient, parents: Mapping[str, str]) -> list[StepRuns]:
    steps = []
    for key in STEP_ORDER:
        if key not in parents:
            continue
        parent = client.get_run(parents[key])
        children = client.search_runs(
            [parent.info.experiment_id], f"tags.mlflow.parentRunId = '{parent.info.run_id}'"
        )
        steps.append(StepRuns(key, parent.info.run_name, parent.data.metrics, [c.info.run_id for c in children]))
    return steps


def history(client: MlflowClient, run_ids: Sequence[str], key: str) -> np.ndarray:
    """Rounds x repeats."""
    columns = []
    for run_id in run_ids:
        points = sorted(client.get_metric_history(run_id, key), key=lambda point: point.step)
        columns.append([point.value for point in points])
    length = min(len(column) for column in columns)
    return np.array([column[:length] for column in columns]).T


def test_logits(client: MlflowClient, run_ids: Sequence[str]) -> list[tuple[np.ndarray, np.ndarray]]:
    """(labels, probabilities) for every model: each hospital of each repeat."""
    models = []
    with tempfile.TemporaryDirectory() as tmp:
        for run_id in run_ids:
            path = client.download_artifacts(run_id, "test_logits.pt", tmp)
            saved = torch.load(path, weights_only=True)
            labels = saved["labels"].numpy()
            models += [(labels, logits.double().softmax(dim=1).numpy()) for logits in saved["logits"].values()]
    return models


def save(figure: plt.Figure, path: Path) -> Path:
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)
    return path


# ------------------------------------------------------------------- figures


def metrics_by_split(steps: Sequence[StepRuns], path: Path) -> Path:
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    x = np.arange(len(steps))
    for ax, (metric, title) in zip(axes, METRICS.items()):
        for offset, (split, (_, marker, colour)) in zip((-0.22, 0.0, 0.22), SPLITS.items()):
            means = [step.summary.get(f"{split}_{metric}", np.nan) for step in steps]
            stds = [step.summary.get(f"{split}_{metric}_std", 0.0) for step in steps]
            filled = split == "test"
            ax.errorbar(
                x + offset, means, yerr=stds, fmt=marker, markersize=8, color=colour, ecolor=colour,
                elinewidth=1.5, capsize=3, markerfacecolor=colour if filled else SURFACE, markeredgewidth=1.8,
                label=split.capitalize(),
            )
            if filled:
                for xi, mean in zip(x + offset, means):
                    ax.annotate(f"{mean:.3f}", (xi, mean), xytext=(7, -3), textcoords="offset points",
                                fontsize=8.5, color=INK)
        ax.set_title(title if metric != "auc" else "ROC AUC (macro, one-vs-rest)", loc="left")
        ax.set_xticks(x, [SHORT_LABELS[step.key] for step in steps], fontsize=8.5)
        ax.set_xlim(-0.5, len(steps) - 0.5)
        ax.grid(axis="x", visible=False)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper right", ncol=3, bbox_to_anchor=(1.0, 1.0))
    figure.suptitle("Training vs validation vs test, at the round chosen on validation (mean ± std over repeats)",
                    x=0.01, y=0.985, ha="left", fontsize=12, color=INK)
    figure.tight_layout(rect=(0, 0, 1, 0.93))
    return save(figure, path)


def learning_curves(client: MlflowClient, steps: Sequence[StepRuns], path: Path) -> Path:
    figure, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True, sharey="col")
    for row, (split, (prefix, _, _)) in enumerate(list(SPLITS.items())[:2]):
        for col, (metric, title) in enumerate(METRICS.items()):
            ax = axes[row, col]
            for step in steps:
                values = history(client, step.children, f"{prefix}/{metric}/mean")
                rounds = np.arange(1, len(values) + 1)
                colour = STEP_COLORS[step.key]
                ax.plot(rounds, values.mean(axis=1), color=colour, linestyle=STEP_LINES[step.key],
                        label=LABELS[step.key])
                if values.shape[1] > 1:
                    ax.fill_between(rounds, values.min(axis=1), values.max(axis=1), color=colour, alpha=0.12,
                                    linewidth=0)
            ax.set_title(f"{split.capitalize()} {title if metric != 'accuracy' else 'accuracy'}", loc="left")
            if row == 1:
                ax.set_xlabel("Round (one pass over the training data)")
            ax.set_xticks(rounds)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.suptitle("Per-round training and validation metrics (line = mean over repeats, band = min to max)",
                    x=0.01, y=0.995, ha="left", fontsize=12, color=INK)
    figure.legend(handles, labels, loc="upper left", ncol=4, bbox_to_anchor=(0.005, 0.965))
    figure.text(0.01, 0.0, "Training metrics: every model scored in eval mode, without augmentation, on a fixed "
                "10,000-image sample of its own training data.", fontsize=8.5, color=INK_2)
    figure.tight_layout(rect=(0, 0.02, 1, 0.93))
    return save(figure, path)


def roc_by_class(models: Sequence[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    """Classes x FPR grid: true-positive rate averaged over models."""
    curves = np.zeros((len(CLASS_NAMES), len(FPR_GRID)))
    for labels, probabilities in models:
        for c in range(len(CLASS_NAMES)):
            fpr, tpr, _ = roc_curve(labels == c, probabilities[:, c])
            curves[c] += np.interp(FPR_GRID, fpr, tpr)
    return curves / len(models)


def roc_figures(client: MlflowClient, steps: Sequence[StepRuns], out_dir: Path) -> list[Path]:
    curves = {step.key: roc_by_class(test_logits(client, step.children)) for step in steps}

    figure, ax = plt.subplots(figsize=(7.5, 5.5))
    for step in steps:
        ax.plot(FPR_GRID, curves[step.key].mean(axis=0), color=STEP_COLORS[step.key],
                linestyle=STEP_LINES[step.key],
                label=f"{LABELS[step.key]}  (AUC {step.summary['test_auc']:.3f})")
    ax.plot(FPR_GRID, FPR_GRID, color=MUTED, linewidth=1, linestyle=":", label="Chance")
    ax.set_xscale("log")
    ax.set_xlim(FPR_GRID[0], 1)
    ax.set_ylim(0, 1.01)
    ax.set_xlabel("False-positive rate (log scale, to separate curves near the top-left corner)")
    ax.set_ylabel("True-positive rate")
    ax.set_title("Test ROC, macro average over the 9 tissue classes", loc="left")
    ax.legend(loc="lower right")
    paths = [save(figure, out_dir / "roc_test_macro.png")]

    figure, axes = plt.subplots(3, 3, figsize=(13, 11), sharex=True, sharey=True)
    for c, (ax, name) in enumerate(zip(axes.flat, CLASS_NAMES)):
        for step in steps:
            ax.plot(FPR_GRID, curves[step.key][c], color=STEP_COLORS[step.key], linestyle=STEP_LINES[step.key],
                    linewidth=1.6, label=LABELS[step.key])
        ax.set_title(f"{name}: {CLASS_LABELS[name].replace('_', ' ')}", loc="left", fontsize=10)
        ax.set_xscale("log")
        ax.set_xlim(FPR_GRID[0], 1)
        ax.set_ylim(0, 1.01)
    for ax in axes[-1]:
        ax.set_xlabel("False-positive rate (log)")
    for ax in axes[:, 0]:
        ax.set_ylabel("True-positive rate")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.03))
    figure.tight_layout(rect=(0, 0, 1, 0.97))
    paths.append(save(figure, out_dir / "roc_test_per_class.png"))
    return paths


def confusion_figure(client: MlflowClient, steps: Sequence[StepRuns], path: Path) -> Path:
    chosen = [step for step in steps if step.key in ("1", "3")] or list(steps[:1])
    figure, axes = plt.subplots(1, len(chosen), figsize=(6.6 * len(chosen), 6))
    for ax, step in zip(np.atleast_1d(axes), chosen):
        total = sum(
            confusion_matrix(labels, probabilities.argmax(axis=1), labels=range(len(CLASS_NAMES)))
            for labels, probabilities in test_logits(client, step.children)
        )
        rates = total / total.sum(axis=1, keepdims=True)
        ax.imshow(rates, cmap="Blues", vmin=0, vmax=1)
        for (i, j), rate in np.ndenumerate(rates):
            if rate >= 0.01:
                ax.text(j, i, f"{100 * rate:.0f}", ha="center", va="center", fontsize=8.5,
                        color=SURFACE if rate > 0.55 else INK)
        ax.set_xticks(range(len(CLASS_NAMES)), CLASS_NAMES, fontsize=8.5)
        ax.set_yticks(range(len(CLASS_NAMES)), CLASS_NAMES, fontsize=8.5)
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("True class")
        ax.grid(visible=False)
        ax.set_title(f"{LABELS[step.key]}\ntest accuracy {step.summary['test_accuracy']:.3f}", loc="left")
    figure.suptitle("Test confusion matrices, % of each true class (all hospitals and repeats pooled)",
                    x=0.01, ha="left", fontsize=12, color=INK)
    figure.tight_layout()
    return save(figure, path)


def hospital_figure(client: MlflowClient, steps: Sequence[StepRuns], path: Path) -> Path:
    figure, ax = plt.subplots(figsize=(10, 5))
    for x, step in enumerate(steps):
        runs = [client.get_run(run_id).data.metrics for run_id in step.children]
        ids = sorted({key.rsplit("/", 1)[1] for key in runs[0] if key.startswith("test/accuracy/")} - {"mean"})
        values = [statistics.fmean(run[f"test/accuracy/{id_}"] for run in runs) for id_ in ids]
        colour = STEP_COLORS[step.key]
        ax.plot([x, x], [min(values), max(values)], color=colour, linewidth=2, alpha=0.5)
        ax.scatter([x] * len(values), values, s=60, color=colour, edgecolor=SURFACE, linewidth=1.5, zorder=3)
        note = (f"gap {100 * (max(values) - min(values)):.1f} pts" if len(values) > 1 else "one central model")
        ax.annotate(note, (x, max(values)), xytext=(10, 4), textcoords="offset points", fontsize=9, color=INK)
    ax.set_xticks(range(len(steps)), [SHORT_LABELS[step.key] for step in steps], fontsize=9)
    ax.set_xlim(-0.5, len(steps) - 0.3)
    ax.set_ylabel("Test accuracy")
    ax.grid(axis="x", visible=False)
    ax.set_title("Test accuracy of each hospital's model (mean over repeats)", loc="left")
    figure.tight_layout()
    return save(figure, path)


def build(client: MlflowClient, parents: Mapping[str, str], out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    steps = load(client, parents)
    return [
        metrics_by_split(steps, out_dir / "metrics_by_split.png"),
        learning_curves(client, steps, out_dir / "learning_curves.png"),
        *roc_figures(client, steps, out_dir),
        confusion_figure(client, steps, out_dir / "confusion_test.png"),
        hospital_figure(client, steps, out_dir / "hospital_agreement.png"),
    ]


def summary_table(client: MlflowClient, parents: Mapping[str, str]) -> str:
    columns = [(f"{split}_{metric}", f"{split.capitalize()} {name}")
               for split in SPLITS for metric, name in (("accuracy", "acc"), ("macro_f1", "F1"), ("auc", "AUC"))]
    lines = ["| Model | " + " | ".join(title for _, title in columns) + " | Hospital gap |",
             "| --- |" + " --- |" * (len(columns) + 1)]
    for step in load(client, parents):
        cells = [f"{step.summary[key]:.3f} ± {step.summary.get(f'{key}_std', 0):.3f}" for key, _ in columns]
        gap = step.summary.get("hospital_gap_points")
        lines.append(f"| {step.name} | " + " | ".join(cells) + f" | {f'{gap:.1f} pts' if gap is not None else '-'} |")
    return "\n".join(lines)


def latest_parents(client: MlflowClient, experiment: str) -> dict[str, str]:
    experiment_id = client.get_experiment_by_name(experiment).experiment_id
    runs = client.search_runs(
        [experiment_id], "tags.curated = 'true' and tags.phase = 'reproduce' and attributes.status = 'FINISHED'",
        order_by=["attributes.start_time DESC"],
    )
    parents: dict[str, str] = {}
    for run in runs:
        parents.setdefault(run.data.tags["step"], run.info.run_id)
    return parents


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", default="medweave-pathmnist")
    parser.add_argument("--figures-dir", default=str(REPO_ROOT / "docs" / "figures"))
    args = parser.parse_args()
    client = MlflowClient(os.environ.get("MLFLOW_TRACKING_URI") or f"sqlite:///{(REPO_ROOT / 'mlflow.db').as_posix()}")
    parents = latest_parents(client, args.experiment)
    for path in build(client, parents, Path(args.figures_dir)):
        print(path)
    print(summary_table(client, parents))


if __name__ == "__main__":
    main()
