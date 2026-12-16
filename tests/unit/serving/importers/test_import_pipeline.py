"""The import pipeline and `assemble` work unchanged for a model unlike PathCNN (the test-only toy adapter),
in every file format (the TensorRT formats only where an NVIDIA GPU and their libraries are present)."""

import copy
from datetime import UTC, datetime

import numpy as np
import pytest
import torch

from serving.artifacts import load_backbone, load_head, load_tail
from serving.contract import (
    ACCURACY_TOLERANCE,
    PARITY_TOLERANCE,
    Criticality,
    DType,
    FileFormat,
    part_file_name,
)
from serving.importers import (
    ImporterError,
    export_part,
    import_backbone,
    import_plugs,
    pipeline,
)
from serving.release import ReleaseError, assemble


def import_release(tmp_path, adapter, checkpoints, file_format):
    backbone_checkpoint, site_checkpoint = checkpoints
    release = tmp_path / "release"
    backbone_report = import_backbone(
        adapter, file_format=file_format, model_name="toy-model", checkpoint=backbone_checkpoint, release=release
    )
    plug_report = import_plugs(
        adapter,
        file_format=file_format,
        site_id="site-a",
        checkpoint=site_checkpoint,
        backbone_checkpoint=backbone_checkpoint,
        data=tmp_path,
        release=release,
        training_accuracy=0.0,
    )
    return release, backbone_report, plug_report


def test_a_model_unlike_pathcnn_goes_through_import_and_assemble(tmp_path, toy_adapter, toy_checkpoints, file_format):
    release, backbone_report, plug_report = import_release(tmp_path, toy_adapter, toy_checkpoints, file_format)
    manifest = assemble(release, Criticality.ROUTINE, datetime(2026, 12, 5, tzinfo=UTC))

    assert backbone_report.passed
    assert backbone_report.check.samples == 64
    assert set(backbone_report.check.max_abs_diff) == {"backbone/backbone_output"}
    assert plug_report.passed
    [pair] = plug_report.pairs
    assert pair.check.samples == 6
    assert set(pair.check.max_abs_diff) == {"head/head_output", "backbone/backbone_output", "tail/classes", "tail/score"}
    assert pair.check.label_agreement == {"classes": 1.0}
    assert {manifest.backbone.file_format, *(card.file_format for card in (*manifest.heads, *manifest.tails))} == {file_format}
    assert [spec.dtype for spec in manifest.heads[0].inputs] == [DType.FLOAT32, DType.INT64]
    assert manifest.tails[0].labels == {"classes": ("low", "medium", "high")}
    assert not list(release.rglob("*.data"))


def test_the_written_files_run_as_a_chain_from_their_cards(tmp_path, toy_adapter, toy_checkpoints, file_format):
    release, _, _ = import_release(tmp_path, toy_adapter, toy_checkpoints, file_format)
    manifest = assemble(release, Criticality.ROUTINE, datetime(2026, 12, 5, tzinfo=UTC))
    [head_card], [tail_card] = manifest.heads, manifest.tails
    site = release / "plugs" / "site-a"
    head = load_head(head_card, manifest.contract, (site / "heads" / part_file_name(head_card.name, file_format)).read_bytes())
    backbone_file = release / part_file_name("backbone", manifest.backbone.file_format)
    backbone = load_backbone(manifest.backbone, manifest.contract, backbone_file.read_bytes())
    tail = load_tail(tail_card, manifest.contract, (site / "tails" / part_file_name(tail_card.name, file_format)).read_bytes())

    sample = next(toy_adapter.samples(head_card.name, tmp_path))
    answer = tail.run(backbone.run(head.run(sample)))

    assert answer["classes"].shape == (1, 3)
    assert np.isclose(answer["classes"].sum(), 1.0, atol=1e-6)
    assert answer["score"].shape == (1, 1)


def test_hospitals_may_mix_formats_with_the_backbone(tmp_path, toy_adapter, toy_checkpoints):
    backbone_checkpoint, site_checkpoint = toy_checkpoints
    release = tmp_path / "release"
    import_backbone(
        toy_adapter, file_format=FileFormat.TORCH_EXPORT, model_name="toy-model", checkpoint=backbone_checkpoint, release=release
    )
    report = import_plugs(
        toy_adapter,
        file_format=FileFormat.ONNX,
        site_id="site-a",
        checkpoint=site_checkpoint,
        backbone_checkpoint=backbone_checkpoint,
        data=tmp_path,
        release=release,
        training_accuracy=0.0,
    )
    manifest = assemble(release, Criticality.ROUTINE, datetime(2026, 12, 5, tzinfo=UTC))
    assert report.passed
    assert manifest.backbone.file_format == FileFormat.TORCH_EXPORT
    assert manifest.heads[0].file_format == FileFormat.ONNX


def test_a_backbone_checkpoint_other_than_the_releases_is_refused(tmp_path, toy_adapter, toy_checkpoints):
    backbone_checkpoint, site_checkpoint = toy_checkpoints
    release = tmp_path / "release"
    import_backbone(toy_adapter, file_format=FileFormat.ONNX, model_name="toy-model", checkpoint=backbone_checkpoint, release=release)
    retrained = tmp_path / "retrained-backbone.pt"
    state = torch.load(backbone_checkpoint, weights_only=True)
    state["backbone"] = {name: tensor + 0.01 for name, tensor in state["backbone"].items()}
    torch.save(state, retrained)
    with pytest.raises(ImporterError, match="not the checkpoint"):
        import_plugs(
            toy_adapter,
            file_format=FileFormat.ONNX,
            site_id="site-a",
            checkpoint=site_checkpoint,
            backbone_checkpoint=retrained,
            data=tmp_path,
            release=release,
            training_accuracy=0.0,
        )
    assert not (release / "plugs").exists()


@pytest.mark.parametrize("drifting_part", ["head", "backbone", "tail"])
def test_a_file_that_computes_something_else_fails_its_own_check(
    tmp_path, toy_adapter, toy_checkpoints, monkeypatch, drifting_part
):
    contract = toy_adapter.contract
    part_specs = {
        "head": lambda inputs, outputs: outputs == contract.inputs,
        "backbone": lambda inputs, outputs: (inputs, outputs) == (contract.inputs, contract.outputs),
        "tail": lambda inputs, outputs: inputs == contract.outputs,
    }

    def drifting_export(file_format, module, inputs, outputs, max_batch=1):
        if part_specs[drifting_part](inputs, outputs):
            module = copy.deepcopy(module)
            with torch.no_grad():
                for parameter in module.parameters():
                    parameter.add_(0.01)
        return export_part(file_format, module, inputs, outputs, max_batch)

    monkeypatch.setattr(pipeline, "export_part", drifting_export)
    release, backbone_report, plug_report = import_release(tmp_path, toy_adapter, toy_checkpoints, FileFormat.ONNX)
    over_tolerance = {
        key
        for check in (backbone_report.check, *(pair.check for pair in plug_report.pairs))
        for key, difference in check.max_abs_diff.items()
        if difference > PARITY_TOLERANCE
    }
    assert {key.split("/")[0] for key in over_tolerance} >= {drifting_part}
    assert backbone_report.passed == (drifting_part != "backbone")
    assert plug_report.passed == (drifting_part == "backbone")
    with pytest.raises(ReleaseError):
        assemble(release, Criticality.ROUTINE, datetime(2026, 12, 5, tzinfo=UTC))


def test_a_pair_less_accurate_than_training_recorded_is_refused(tmp_path, toy_adapter, toy_checkpoints):
    backbone_checkpoint, site_checkpoint = toy_checkpoints
    release, _, measured = import_release(tmp_path, toy_adapter, toy_checkpoints, FileFormat.ONNX)
    [accuracy] = measured.pairs[0].check.accuracy.values()
    assert accuracy < 1.0 - 2 * ACCURACY_TOLERANCE

    def imported_with(training_accuracy: float):
        return import_plugs(
            toy_adapter,
            file_format=FileFormat.ONNX,
            site_id="site-a",
            checkpoint=site_checkpoint,
            backbone_checkpoint=backbone_checkpoint,
            data=tmp_path,
            release=release,
            training_accuracy=training_accuracy,
        )

    assert imported_with(min(1.0, accuracy + ACCURACY_TOLERANCE / 2)).passed
    falls_short = imported_with(min(1.0, accuracy + 2 * ACCURACY_TOLERANCE))
    assert falls_short.pairs[0].check.passed
    assert not falls_short.passed
    with pytest.raises(ReleaseError):
        assemble(release, Criticality.ROUTINE, datetime(2026, 12, 5, tzinfo=UTC))
