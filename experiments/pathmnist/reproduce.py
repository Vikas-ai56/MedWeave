"""Retrain the four curated PathMNIST models from scratch and log them to MLflow.

    python -m experiments.pathmnist.reproduce                 # exact rerun: 3 repeats per step (2 for Step 3)
    python -m experiments.pathmnist.reproduce --quick         # 1 repeat per step, about a third of the time
    python -m experiments.pathmnist.reproduce --workers 2     # fewer parallel trainers on a small laptop

Each step becomes one top-level MLflow run with a readable name, a description
of what changed, mean and standard deviation over repeats, per-round training
and validation curves, and the figures from `report.py`. The repeats it averages
are nested child runs. Same seeds and code give the same partitions, shuffles
and initial weights on every machine; floating-point results can still differ
slightly between CPUs and thread counts.
"""

import argparse
import os
import statistics
from collections.abc import Mapping, Sequence
from concurrent.futures import Future, ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import mlflow
from mlflow import MlflowClient

from experiments.pathmnist import report
from experiments.pathmnist.data import CLASS_LABELS, CLASS_NAMES, ensure_pathmnist
from experiments.pathmnist.run import INSTITUTION_IDS, REPO_ROOT, Metrics, RunConfig, aggregate, run_seed

EXPERIMENT = "medweave-pathmnist"
PHASE = "reproduce"
COMMON_PARAMS = {
    "dataset": "PathMNIST (28x28 colon histology, 9 tissue classes)",
    "architecture": "MedWeavePathCNN-v1 (3 conv layers, ~95k parameters)",
    "rounds": 10,
    "batch_size": 64,
    "learning_rate": 0.001,
    "model_selection": "round with best mean validation accuracy",
    "training_metrics": "eval mode on a fixed 10,000-image sample of the training data",
}


@dataclass(frozen=True)
class Step:
    key: str
    name: str
    description: str
    params: Mapping[str, object]
    config: RunConfig
    seeds: tuple[int, ...]


def steps(quick: bool, experiment: str, data_dir: str) -> tuple[Step, ...]:
    base = RunConfig(rounds=10, phase=PHASE, experiment=experiment, data_dir=data_dir)
    three, two = ((0,), (0,)) if quick else ((0, 1, 2), (0, 1))
    return (
        Step(
            key="1",
            name="Step 1 - Baseline: CNN split across 4 hospitals",
            description=(
                "Starting point. MedWeavePathCNN-v1 (3 conv layers with BatchNorm) trained with U-shaped split "
                "learning: 4 simulated hospitals keep their own data, Head and Tail; one shared Backbone is passed "
                "from hospital to hospital. Adam at a constant learning rate, no data augmentation. Problem: the "
                "shared Backbone's BatchNorm statistics are overwritten by whichever hospital trained last."
            ),
            params={
                "what_changed": "nothing (baseline)", "training": "split learning, 4 hospitals",
                "normalization": "BatchNorm", "data_augmentation": "none", "optimizer": "Adam",
                "lr_schedule": "constant", "weight_decay": 0,
            },
            config=replace(base, label="step-1-baseline"),
            seeds=three,
        ),
        Step(
            key="2",
            name="Step 2 - Add data augmentation",
            description=(
                "Step 1 plus training-time augmentation: random flips and 90-degree rotations (tissue patches have "
                "no natural orientation) and brightness/contrast/saturation jitter (imitates staining and scanner "
                "differences between hospitals). Biggest single gain."
            ),
            params={
                "what_changed": "added flips, rotations and colour jitter", "training": "split learning, 4 hospitals",
                "normalization": "BatchNorm", "data_augmentation": "flips + 90-degree rotations + colour jitter 0.2",
                "optimizer": "Adam", "lr_schedule": "constant", "weight_decay": 0,
            },
            config=replace(base, label="step-2-augmentation", augment=True, tta=True),
            seeds=three,
        ),
        Step(
            key="3",
            name="Step 3 - Add GroupNorm, weight decay and cosine LR (best)",
            description=(
                "Step 2 plus GroupNorm instead of BatchNorm (normalises each image on its own, so there are no "
                "running statistics for hospitals to overwrite), weight decay 1e-4 (AdamW) and a cosine "
                "learning-rate schedule with a 5% warm-up. Best model: highest test accuracy, F1 and AUC, and the "
                "hospitals agree closely."
            ),
            params={
                "what_changed": "GroupNorm instead of BatchNorm, weight decay 1e-4, cosine learning-rate schedule",
                "training": "split learning, 4 hospitals", "normalization": "GroupNorm (8 groups)",
                "data_augmentation": "flips + 90-degree rotations + colour jitter 0.2", "optimizer": "AdamW",
                "lr_schedule": "cosine with 5% warm-up", "weight_decay": 0.0001,
            },
            config=replace(
                base, label="step-3-groupnorm", augment=True, tta=True, norm="group", weight_decay=1e-4,
                schedule="cosine",
            ),
            seeds=two,
        ),
        Step(
            key="reference",
            name="Reference - Same baseline CNN trained centrally (no split)",
            description=(
                "Not a MedWeave model: the Step 1 network and recipe trained on all data in one place, to show "
                "what the baseline could reach without split learning."
            ),
            params={
                "what_changed": "reference: no split learning", "training": "centralized (all data in one place)",
                "normalization": "BatchNorm", "data_augmentation": "none", "optimizer": "Adam",
                "lr_schedule": "constant", "weight_decay": 0,
            },
            config=replace(base, label="reference-centralized", centralized=True),
            seeds=three,
        ),
    )


# ------------------------------------------------------------------ summaries

SUMMARY_KEYS = {
    "training_accuracy": "best_train_eval/accuracy/mean",
    "training_macro_f1": "best_train_eval/macro_f1/mean",
    "training_auc": "best_train_eval/auc/mean",
    "validation_accuracy": "best_val/accuracy/mean",
    "validation_macro_f1": "best_val/macro_f1/mean",
    "validation_auc": "best_val/auc/mean",
    "test_accuracy": "test/accuracy/mean",
    "test_macro_f1": "test/macro_f1/mean",
    "test_auc": "test/auc/mean",
    "test_balanced_accuracy": "test/balanced_accuracy/mean",
    "test_accuracy_with_tta": "test_tta/accuracy/mean",
    "test_macro_f1_with_tta": "test_tta/macro_f1/mean",
    "test_auc_with_tta": "test_tta/auc/mean",
    "best_round": "best_round",
}
CURVES = {"training": "train_eval", "validation": "val"}
CURVE_METRICS = ("accuracy", "macro_f1", "auc", "loss")


def hospital_gap(result: Metrics) -> float | None:
    values = [result[f"test/accuracy/{id_}"] for id_ in INSTITUTION_IDS if f"test/accuracy/{id_}" in result]
    return 100 * (max(values) - min(values)) if values else None


def readable_summary(results: Sequence[Metrics]) -> Metrics:
    """Plain-named means over repeats, each with a `_std` companion."""
    rows = []
    for result in results:
        row = {name: result[key] for name, key in SUMMARY_KEYS.items() if key in result}
        row |= {f"test_recall_{CLASS_LABELS[c]}": result[f"test/recall_{c}/mean"] for c in CLASS_NAMES}
        row["training_minutes"] = result["train_seconds"] / 60
        if (gap := hospital_gap(result)) is not None:
            row["hospital_gap_points"] = gap
        rows.append({key: float(value) for key, value in row.items()})
    return {
        (key if not key.startswith("std/") else f"{key[4:]}_std"): value for key, value in aggregate(rows).items()
    }


def mean_curves(client: MlflowClient, child_ids: Sequence[str]) -> dict[str, dict[int, float]]:
    curves: dict[str, dict[int, float]] = {}
    for split, prefix in CURVES.items():
        for metric in CURVE_METRICS:
            by_round: dict[int, list[float]] = {}
            for run_id in child_ids:
                for point in client.get_metric_history(run_id, f"{prefix}/{metric}/mean"):
                    by_round.setdefault(point.step, []).append(point.value)
            curves[f"by_round/{split}_{metric}"] = {s: statistics.fmean(v) for s, v in sorted(by_round.items())}
    return curves


def finish_step(client: MlflowClient, step: Step, parent_id: str, results: Sequence[Metrics]) -> Metrics:
    summary = readable_summary(results)
    children = client.search_runs(
        [client.get_run(parent_id).info.experiment_id], f"tags.mlflow.parentRunId = '{parent_id}'"
    )
    for name, value in summary.items():
        client.log_metric(parent_id, name, value)
    for name, curve in mean_curves(client, [run.info.run_id for run in children]).items():
        for round_, value in curve.items():
            client.log_metric(parent_id, name, value, step=round_)
    client.set_terminated(parent_id, "FINISHED")
    return summary


# --------------------------------------------------------------------- driver


def start_parent(client: MlflowClient, experiment_id: str, step: Step) -> str:
    run = client.create_run(
        experiment_id,
        run_name=step.name,
        tags={
            "step": step.key, "dataset": "PathMNIST", "curated": "true", "phase": PHASE,
            "label": step.config.label, "mode": step.config.mode, "mlflow.note.content": step.description,
        },
    )
    params = COMMON_PARAMS | dict(step.params) | {
        "repeats_averaged": f"{len(step.seeds)} independent runs (mean, with _std)",
        "seeds": ",".join(map(str, step.seeds)),
        "command": f"python -m experiments.pathmnist.run {cli_flags(step.config)} --seeds "
                   + ",".join(map(str, step.seeds)),
    }
    for key, value in params.items():
        client.log_param(run.info.run_id, key, value)
    return run.info.run_id


def cli_flags(config: RunConfig) -> str:
    """The equivalent `run.py` flags, so a single step can be rerun by hand."""
    defaults = asdict(RunConfig())
    skip = {"seeds", "workers", "threads", "data_dir", "experiment"}
    flags = []
    for key, value in asdict(config).items():
        if key in skip or value == defaults[key]:
            continue
        flag = f"--{key.replace('_', '-')}"
        flags.append(flag if isinstance(value, bool) else f"{flag} {value}")
    return " ".join(flags)


def soft_delete_older(client: MlflowClient, experiment_id: str, names: Sequence[str], keep: set[str]) -> int:
    """Soft-delete earlier top-level runs with these names, and their child runs."""
    runs = client.search_runs([experiment_id], max_results=5000)
    older = {
        run.info.run_id for run in runs
        if run.info.run_name in names and run.info.run_id not in keep and "mlflow.parentRunId" not in run.data.tags
    }
    doomed = older | {run.info.run_id for run in runs if run.data.tags.get("mlflow.parentRunId") in older}
    for run_id in doomed:
        client.delete_run(run_id)
    return len(doomed)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="one repeat per step instead of 3 (2 for Step 3)")
    parser.add_argument("--workers", type=int, default=3, help="trainers in parallel; each needs about 2.5 GB RAM")
    parser.add_argument("--steps", default="1,2,3,reference", help="comma-separated subset of 1,2,3,reference")
    parser.add_argument("--experiment", default=EXPERIMENT)
    parser.add_argument("--data-dir", default=str(REPO_ROOT / "data"))
    parser.add_argument("--figures-dir", default=str(REPO_ROOT / "docs" / "figures"))
    parser.add_argument(
        "--replace", action="store_true",
        help="afterwards, soft-delete older runs with the same names and every older child run",
    )
    args = parser.parse_args(argv)

    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI") or f"sqlite:///{(REPO_ROOT / 'mlflow.db').as_posix()}"
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient()
    experiment = client.get_experiment_by_name(args.experiment)
    experiment_id = experiment.experiment_id if experiment else client.create_experiment(args.experiment)
    ensure_pathmnist(Path(args.data_dir))

    wanted = set(args.steps.split(","))
    chosen = [step for step in steps(args.quick, args.experiment, args.data_dir) if step.key in wanted]
    chosen = [replace(step, config=replace(step.config, workers=args.workers)) for step in chosen]
    parents = {step.key: start_parent(client, experiment_id, step) for step in chosen}

    jobs: dict[str, list[Future[Metrics]]] = {}
    summaries: dict[str, Metrics] = {}
    try:
        with ProcessPoolExecutor(args.workers) as pool:
            for step in chosen:
                jobs[step.key] = [
                    pool.submit(
                        run_seed, replace(step.config, seeds=str(seed)), seed, parents[step.key], tracking_uri,
                        run_name=f"Repeat {index} of {len(step.seeds)}", tags={"step": step.key},
                    )
                    for index, seed in enumerate(step.seeds, start=1)
                ]
            for step in chosen:
                results = [future.result() for future in jobs[step.key]]
                summaries[step.key] = finish_step(client, step, parents[step.key], results)
                print(f"done: {step.name}  test accuracy {summaries[step.key]['test_accuracy']:.4f}", flush=True)
    finally:
        for key, run_id in parents.items():
            if key not in summaries:
                client.set_terminated(run_id, "FAILED")

    figures = report.build(client, parents, Path(args.figures_dir))
    for run_id in parents.values():
        for figure in figures:
            client.log_artifact(run_id, str(figure), "figures")
    if args.replace:
        deleted = soft_delete_older(client, experiment_id, [s.name for s in chosen], set(parents.values()))
        print(f"soft-deleted {deleted} older runs")

    print()
    print(report.summary_table(client, parents))
    print(f"\nfigures: {args.figures_dir}")
    print(f"open: mlflow ui --backend-store-uri {tracking_uri}")


if __name__ == "__main__":
    main()
