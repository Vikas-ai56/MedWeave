"""Reproduction driver and report: summaries, curves and figures from tiny synthetic runs."""

import mlflow
import pytest
from mlflow import MlflowClient

from experiments.pathmnist import report
from experiments.pathmnist.reproduce import cli_flags, finish_step, readable_summary, start_parent, steps
from experiments.pathmnist.run import RunConfig, run_centralized, run_split
from tests.unit.experiments.test_pathmnist_run import synthetic_split


def test_steps_match_the_original_recipes() -> None:
    full = {step.key: step for step in steps(quick=False, experiment="e", data_dir="d")}

    assert {key: step.seeds for key, step in full.items()} == {
        "1": (0, 1, 2), "2": (0, 1, 2), "3": (0, 1), "reference": (0, 1, 2)
    }
    assert cli_flags(full["3"].config) == (
        "--rounds 10 --weight-decay 0.0001 --schedule cosine --augment --tta --norm group "
        "--phase reproduce --label step-3-groupnorm"
    )
    assert full["reference"].config.centralized and not full["1"].config.augment
    assert all(len(step.seeds) == 1 for step in steps(quick=True, experiment="e", data_dir="d"))


def test_readable_summary_names_means_and_stds() -> None:
    def result(accuracy: float) -> dict[str, float]:
        return {
            "test/accuracy/mean": accuracy, "test/accuracy/inst-1": accuracy, "test/accuracy/inst-2": accuracy - 0.1,
            "best_train_eval/auc/mean": 0.99, "train_seconds": 120.0,
            **{f"test/recall_{name}/mean": 0.5 for name in ("ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM",
                                                            "STR", "TUM")},
        }

    summary = readable_summary([result(0.8), result(0.9)])

    assert summary["test_accuracy"] == pytest.approx(0.85)
    assert summary["test_accuracy_std"] == pytest.approx(0.0707, abs=1e-4)
    assert summary["hospital_gap_points"] == pytest.approx(10.0)
    assert summary["training_auc"] == 0.99 and summary["training_minutes"] == 2.0
    assert summary["test_recall_tumour_epithelium"] == 0.5


def test_finish_step_and_report_on_tiny_runs(tmp_path, monkeypatch) -> None:
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    mlflow.set_tracking_uri(uri)
    client = MlflowClient()
    experiment_id = client.create_experiment("tiny", artifact_location=(tmp_path / "artifacts").as_uri())
    splits = {"train": synthetic_split(32, 0), "val": synthetic_split(18, 1), "test": synthetic_split(18, 2)}
    tiny = {"rounds": 2, "batch_size": 8}

    parents = {}
    for step in steps(quick=False, experiment="tiny", data_dir="d"):
        parents[step.key] = start_parent(client, experiment_id, step)
        runner = run_centralized if step.config.centralized else run_split
        results = []
        for seed in (0, 1):
            workdir = tmp_path / f"{step.key}-{seed}"
            workdir.mkdir()
            with mlflow.start_run(experiment_id=experiment_id, parent_run_id=parents[step.key], nested=True):
                config = RunConfig(**{**vars(step.config), **tiny})
                results.append(runner(config, seed, splits, workdir))
        summary = finish_step(client, step, parents[step.key], results)
        assert {"training_macro_f1", "validation_auc", "test_auc_std"} <= set(summary)

    parent = client.get_run(parents["3"])
    assert parent.info.status == "FINISHED" and parent.info.run_name.startswith("Step 3")
    assert len(client.get_metric_history(parents["3"], "by_round/training_auc")) == 2

    figures = report.build(client, parents, tmp_path / "figures")
    assert len(figures) == 6 and all(path.stat().st_size > 10_000 for path in figures)
    assert len(report.summary_table(client, parents).splitlines()) == 2 + 4
