"""The PathCNN adapter: a seeded, untrained PathCNN and the tiny PathMNIST fixture become a release matching torch."""

from datetime import UTC, datetime

import pytest
import torch

from institution_data.batches import to_model_inputs
from institution_data.pathmnist import FILE_NAME, load_split
from institution_data.provision import dataset_dir
from serving.contract import Criticality
from serving.importers import ImporterError, find_adapter, import_backbone, import_plugs
from serving.importers.adapters.path_cnn import CONFIG, PathCnnAdapter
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
    )
    manifest = assemble(release, Criticality.ROUTINE, datetime(2026, 12, 5, tzinfo=UTC))

    assert backbone_report.passed
    assert report.passed
    assert report.pairs[0].check.samples == 8
    assert report.pairs[0].check.label_agreement == {"probabilities": 1.0}
    assert [(card.name, card.inputs[0].shape) for card in manifest.heads] == [("tile", (1, 28, 28, 3))]
    assert [(card.name, len(card.labels["probabilities"])) for card in manifest.tails] == [("tissue-class", 9)]
    assert not list(release.rglob("*.data"))


def test_the_head_prepares_images_exactly_like_training(checkpoints, pathmnist_file):
    images = load_split(pathmnist_file, "test").images
    [head] = PathCnnAdapter().load_heads(checkpoints[1])
    with torch.inference_mode():
        served = head.module(torch.from_numpy(images))
        trained = head.module.head(to_model_inputs(images))
    assert torch.equal(served, trained)


def test_the_tail_returns_probabilities(checkpoints):
    [tail] = PathCnnAdapter().load_tails(checkpoints[1])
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
        PathCnnAdapter().load_heads(backbone_checkpoint)
    with pytest.raises(CheckpointError):
        PathCnnAdapter().load_backbone(site_checkpoint)
    with pytest.raises(CheckpointError):
        PathCnnAdapter().load_heads(other_split)
