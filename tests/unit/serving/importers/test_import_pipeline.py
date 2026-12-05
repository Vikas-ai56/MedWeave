"""The import pipeline and `assemble` work unchanged for a model unlike PathCNN (the test-only toy adapter)."""

from datetime import UTC, datetime

import numpy as np

from serving.artifacts import load_backbone, load_head, load_tail
from serving.contract import Criticality, DType
from serving.importers import import_backbone, import_plugs
from serving.release import assemble


def test_a_model_unlike_pathcnn_goes_through_import_and_assemble(tmp_path, toy_adapter, toy_checkpoints):
    backbone_checkpoint, site_checkpoint = toy_checkpoints
    release = tmp_path / "release"
    import_backbone(toy_adapter, "toy-model", backbone_checkpoint, release)
    report = import_plugs(toy_adapter, "site-a", site_checkpoint, backbone_checkpoint, tmp_path, release)
    manifest = assemble(release, Criticality.ROUTINE, datetime(2026, 12, 4, tzinfo=UTC))

    assert report.passed
    [check] = report.checks
    assert check.samples == 6
    assert set(check.max_abs_diff) == {"head/head_output", "backbone/backbone_output", "tail/classes", "tail/score"}
    assert check.label_agreement == {"classes": 1.0}
    assert [spec.dtype for spec in manifest.heads[0].inputs] == [DType.FLOAT32, DType.INT64]
    assert manifest.tails[0].labels == {"classes": ("low", "medium", "high")}
    assert not list(release.rglob("*.data"))


def test_the_written_files_run_as_a_chain_from_their_cards(tmp_path, toy_adapter, toy_checkpoints):
    backbone_checkpoint, site_checkpoint = toy_checkpoints
    release = tmp_path / "release"
    import_backbone(toy_adapter, "toy-model", backbone_checkpoint, release)
    import_plugs(toy_adapter, "site-a", site_checkpoint, backbone_checkpoint, tmp_path, release)
    manifest = assemble(release, Criticality.ROUTINE, datetime(2026, 12, 4, tzinfo=UTC))
    [head_card], [tail_card] = manifest.heads, manifest.tails
    site = release / "plugs" / "site-a"
    head = load_head(head_card, manifest.contract, (site / "heads" / f"{head_card.name}.onnx").read_bytes())
    backbone = load_backbone(manifest.backbone, manifest.contract, (release / "backbone.onnx").read_bytes())
    tail = load_tail(tail_card, manifest.contract, (site / "tails" / f"{tail_card.name}.onnx").read_bytes())

    sample = next(toy_adapter.samples(head_card.name, tmp_path))
    answer = tail.run(backbone.run(head.run(sample)))

    assert answer["classes"].shape == (1, 3)
    assert np.isclose(answer["classes"].sum(), 1.0, atol=1e-6)
    assert answer["score"].shape == (1, 1)
