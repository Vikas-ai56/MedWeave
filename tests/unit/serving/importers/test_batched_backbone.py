"""A Backbone made to run several requests at once: the file has an open batch dim, the card records how
many, a full batch is checked row by row against PyTorch, and everything that cannot honour it refuses."""

import numpy as np
import pytest

from serving.artifacts import ModelFileError, load_backbone, load_runner
from serving.contract import BackboneCard, FileFormat
from serving.importers import ImporterError, import_backbone
from serving.importers.parity import batch_differences


def make(tmp_path, adapter, checkpoints, max_batch, file_format=FileFormat.ONNX):
    backbone_checkpoint, _ = checkpoints
    release = tmp_path / f"release-{max_batch}"
    report = import_backbone(
        adapter,
        file_format=file_format,
        model_name="toy-model",
        checkpoint=backbone_checkpoint,
        release=release,
        max_batch=max_batch,
    )
    card = BackboneCard.model_validate_json((release / "backbone.json").read_text())
    return card, (release / "backbone.onnx").read_bytes(), report


def test_a_batched_backbone_records_its_size_and_is_checked_row_by_row(tmp_path, toy_adapter, toy_checkpoints):
    card, _, report = make(tmp_path, toy_adapter, toy_checkpoints, 6)

    assert card.max_batch == 6
    assert report.passed
    assert set(report.check.max_abs_diff) == {"backbone/backbone_output", "backbone-batch/backbone_output"}


def test_a_fixed_backbone_has_no_batch_check_and_a_size_of_one(tmp_path, toy_adapter, toy_checkpoints):
    card, _, report = make(tmp_path, toy_adapter, toy_checkpoints, 1)

    assert card.max_batch == 1
    assert set(report.check.max_abs_diff) == {"backbone/backbone_output"}


def test_the_batched_file_gives_each_row_the_answer_it_gives_alone(tmp_path, toy_adapter, toy_checkpoints):
    card, data, _ = make(tmp_path, toy_adapter, toy_checkpoints, 6)
    runner = load_backbone(card, toy_adapter.contract, data)
    rows = np.random.default_rng(1).standard_normal((6, 6)).astype(np.float32)

    together = runner.run({"head_output": rows})["backbone_output"]
    alone = np.concatenate([runner.run({"head_output": rows[i : i + 1]})["backbone_output"] for i in range(6)])

    assert together.shape == (6, 5)
    assert np.abs(together - alone).max() < 1e-5


def test_more_requests_than_the_card_allows_are_refused(tmp_path, toy_adapter, toy_checkpoints):
    card, data, _ = make(tmp_path, toy_adapter, toy_checkpoints, 4)
    runner = load_backbone(card, toy_adapter.contract, data)

    with pytest.raises(ValueError, match="at most 4"):
        runner.run({"head_output": np.zeros((5, 6), np.float32)})


def test_a_fixed_file_is_refused_for_a_card_that_promises_batches(tmp_path, toy_adapter, toy_checkpoints):
    card, data, _ = make(tmp_path, toy_adapter, toy_checkpoints, 1)

    with pytest.raises(ModelFileError, match="inputs"):
        load_backbone(card.model_copy(update={"max_batch": 4}), toy_adapter.contract, data)


def test_an_open_file_is_refused_for_a_card_that_says_one(tmp_path, toy_adapter, toy_checkpoints):
    card, data, _ = make(tmp_path, toy_adapter, toy_checkpoints, 4)

    with pytest.raises(ModelFileError, match="inputs"):
        load_backbone(card.model_copy(update={"max_batch": 1}), toy_adapter.contract, data)


def test_only_onnx_can_be_made_or_loaded_for_batches(tmp_path, toy_adapter, toy_checkpoints):
    with pytest.raises(ImporterError, match="only ONNX"):
        make(tmp_path, toy_adapter, toy_checkpoints, 4, FileFormat.TORCH_EXPORT)
    with pytest.raises(ModelFileError, match="only ONNX"):
        load_runner(FileFormat.TORCH_EXPORT, b"", "0" * 64, toy_adapter.contract.inputs, toy_adapter.contract.outputs, 4)


class Doubler:
    """A stand-in runner: doubles its input; `swap` mixes up which row gets which answer."""

    def __init__(self, inputs, outputs, swap=False):
        self.inputs, self.outputs, self.swap = inputs, outputs, swap

    def run(self, arrays):
        values = arrays[self.inputs[0].name] * 2
        return {self.outputs[0].name: values[::-1] if self.swap else values}


def test_the_batch_check_sees_a_row_that_gets_another_rows_answer(toy_adapter):
    contract = toy_adapter.contract
    specs = contract.inputs
    outputs = contract.inputs  # same shape in and out is all the stand-in needs
    reference = Doubler(specs, outputs)

    assert batch_differences(reference, Doubler(specs, outputs), specs, 4) == {"backbone-batch/head_output": 0.0}
    mixed = batch_differences(reference, Doubler(specs, outputs, swap=True), specs, 4)
    assert mixed["backbone-batch/head_output"] > 1.0
