"""The PathCNN adapters: a seeded, untrained PathCNN and the tiny PathMNIST fixture become a release matching
torch; each adapter prepares images exactly like the training pipeline it is named for; and, where the trained
test checkpoint is on this machine, only the right adapter reaches the accuracy training recorded."""

import json
from datetime import UTC, datetime

import pytest
import torch

from experiments.pathmnist.data import load_splits, to_model_input
from institution_data.batches import to_model_inputs
from institution_data.pathmnist import FILE_NAME, load_split
from institution_data.provision import dataset_dir, default_data_dir
from serving.contract import Criticality, FileFormat
from serving.importers import ImporterError, find_adapter, import_backbone, import_plugs
from serving.importers.adapters.path_cnn import CONFIG, DISTRIBUTED, EXPERIMENT
from serving.release import assemble
from split_learning.backbone import build_backbone
from split_learning.checkpoint import save_backbone_checkpoint
from split_learning.errors import CheckpointError
from split_learning.head import build_head
from split_learning.path_cnn import path_cnn_v1_config
from split_learning.tail import build_tail


@pytest.fixture
def checkpoints(tmp_path):
    backbone, site = tmp_path / "backbone.pt", tmp_path / "inst-1.pt"
    save_backbone_checkpoint(backbone, build_backbone(CONFIG).state_dict(), "v0")
    torch.save({"head": build_head(CONFIG).state_dict(), "tail": build_tail(CONFIG).state_dict()}, site)
    return backbone, site


@pytest.fixture
def pathmnist_file(provisioned_data_dir):
    return dataset_dir(provisioned_data_dir) / FILE_NAME


def test_an_untrained_pathcnn_becomes_a_release_that_matches_torch(tmp_path, checkpoints, pathmnist_file, file_format):
    backbone_checkpoint, site_checkpoint = checkpoints
    adapter = find_adapter("path_cnn_v1-group")
    release = tmp_path / "release"
    backbone_report = import_backbone(
        adapter, file_format=file_format, model_name="pathmnist", checkpoint=backbone_checkpoint, release=release
    )
    report = import_plugs(
        adapter,
        file_format=file_format,
        site_id="inst-1",
        checkpoint=site_checkpoint,
        backbone_checkpoint=backbone_checkpoint,
        data=pathmnist_file,
        release=release,
        training_accuracy=0.0,
    )
    manifest = assemble(release, Criticality.ROUTINE, datetime(2026, 12, 5, tzinfo=UTC))

    assert backbone_report.passed
    assert report.passed
    assert report.pairs[0].check.samples == 8
    assert report.pairs[0].check.label_agreement == {"probabilities": 1.0}
    assert [(card.name, card.inputs[0].shape) for card in manifest.heads] == [("tile", (1, 28, 28, 3))]
    assert [(card.name, len(card.labels["probabilities"])) for card in manifest.tails] == [("tissue-class", 9)]
    assert not list(release.rglob("*.data"))


def head_input(adapter, checkpoint, images):
    [head] = adapter.load_heads(checkpoint)
    seen = []
    head.module.head.register_forward_pre_hook(lambda module, inputs: seen.append(inputs[0].clone()))
    with torch.inference_mode():
        head.module(torch.from_numpy(images))
    return seen[0]


def test_the_distributed_head_prepares_images_exactly_like_distributed_training(checkpoints, pathmnist_file):
    images = load_split(pathmnist_file, "test").images
    assert torch.equal(head_input(DISTRIBUTED, checkpoints[1], images), to_model_inputs(images))


def test_the_experiment_head_prepares_images_exactly_like_the_experiment_runner(checkpoints, pathmnist_file):
    images = load_split(pathmnist_file, "test").images
    trained = to_model_input(load_splits(pathmnist_file)["test"].images)
    assert torch.equal(head_input(EXPERIMENT, checkpoints[1], images), trained)


def test_both_pipelines_have_an_adapter_and_they_scale_images_differently(checkpoints, pathmnist_file):
    images = torch.from_numpy(load_split(pathmnist_file, "test").images)
    distributed, experiment = find_adapter("path_cnn_v1-group"), find_adapter("path_cnn_v1-group-experiment")
    with torch.inference_mode():
        first = distributed.load_heads(checkpoints[1])[0].module(images)
        second = experiment.load_heads(checkpoints[1])[0].module(images)
    assert not torch.allclose(first, second)


def test_the_tail_returns_probabilities(checkpoints):
    [tail] = DISTRIBUTED.load_tails(checkpoints[1])
    features = torch.randn(4, *CONFIG.backbone_output_shape, generator=torch.Generator().manual_seed(0))
    with torch.inference_mode():
        totals = tail.module(features).sum(dim=-1)
    assert torch.allclose(totals, torch.ones(4), atol=1e-6)


def test_unknown_adapters_and_checkpoints_that_do_not_fit_are_refused(tmp_path, checkpoints):
    backbone_checkpoint, site_checkpoint = checkpoints
    other_split = tmp_path / "other-split.pt"
    torch.save({"head": build_head(path_cnn_v1_config(head_stages=2, norm="group")).state_dict()}, other_split)
    with pytest.raises(ImporterError):
        find_adapter("path_cnn_v9")
    with pytest.raises(CheckpointError):
        DISTRIBUTED.load_heads(backbone_checkpoint)
    with pytest.raises(CheckpointError):
        DISTRIBUTED.load_backbone(site_checkpoint)
    with pytest.raises(CheckpointError):
        DISTRIBUTED.load_heads(other_split)


TRAINED = default_data_dir().parent / "fixtures" / "pathcnn-v1-group-seed0"
REAL_PATHMNIST = dataset_dir(default_data_dir()) / FILE_NAME


@pytest.mark.skipif(
    not (TRAINED / "checkpoint.json").exists() or not REAL_PATHMNIST.exists(),
    reason="the trained test checkpoint and the real PathMNIST file are only on the inference lead's machine",
)
def test_only_the_adapter_of_the_training_pipeline_reaches_the_accuracy_training_recorded(tmp_path):
    recorded = json.loads((TRAINED / "checkpoint.json").read_text())["metrics"]["test/accuracy/inst-2"]
    backbone = TRAINED / "backbone_best.pt"

    def imported_with(adapter_name: str):
        adapter = find_adapter(adapter_name)
        release = tmp_path / adapter_name
        import_backbone(adapter, file_format=FileFormat.ONNX, model_name="pathmnist", checkpoint=backbone, release=release)
        return import_plugs(
            adapter,
            file_format=FileFormat.ONNX,
            site_id="inst-2",
            checkpoint=TRAINED / "inst-2_best.pt",
            backbone_checkpoint=backbone,
            data=REAL_PATHMNIST,
            release=release,
            training_accuracy=recorded,
        )

    right, wrong = imported_with("path_cnn_v1-group-experiment"), imported_with("path_cnn_v1-group")
    assert right.passed
    assert right.pairs[0].check.accuracy["probabilities"] == pytest.approx(recorded, abs=1e-3)
    assert wrong.pairs[0].check.passed
    assert not wrong.passed
