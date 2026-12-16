"""`compare`: finds where a served chain drifts from its reference, counts top-label disagreements, measures
integer outputs without wrapping around, and refuses an empty sample stream."""

import numpy as np
import pytest

from serving.contract import DType, TensorSpec
from serving.importers import ImporterError
from serving.importers.parity import Stage, compare, cut_samples

X = TensorSpec(name="x", dtype=DType.FLOAT32, shape=(1, 3))
Y = TensorSpec(name="y", dtype=DType.FLOAT32, shape=(1, 3))


class FunctionRunner:
    def __init__(self, function, inputs, outputs) -> None:
        self.function = function
        self.inputs = inputs
        self.outputs = outputs

    def run(self, arrays):
        return {self.outputs[0].name: self.function(arrays[self.inputs[0].name])}


def identity(inputs, outputs) -> FunctionRunner:
    return FunctionRunner(lambda array: array.copy(), inputs, outputs)


def samples(*rows):
    return [{"x": np.array([row], dtype=np.float32)} for row in rows]


def test_a_drifting_stage_shows_in_its_own_key_and_in_later_stages():
    head = Stage(role="head", reference=identity((X,), (Y,)), served=FunctionRunner(lambda a: a + 0.01, (X,), (Y,)))
    tail_runner = identity((Y,), (TensorSpec(name="z", dtype=DType.FLOAT32, shape=(1, 3)),))
    tail = Stage(role="tail", reference=tail_runner, served=tail_runner)
    check = compare((head, tail), (), samples([0.0, 1.0, 2.0]))
    assert check.max_abs_diff == pytest.approx({"head/y": 0.01, "tail/z": 0.01})
    assert not check.passed


def test_label_agreement_counts_samples_whose_top_value_moves():
    swap = FunctionRunner(lambda a: a[:, ::-1].copy(), (X,), (Y,))
    stage = Stage(role="tail", reference=identity((X,), (Y,)), served=swap)
    check = compare((stage,), ("y",), samples([0.0, 0.0, 1.0], [0.0, 5.0, 0.0]))
    assert check.label_agreement == {"y": 0.5}
    assert not check.passed


def test_integer_outputs_are_compared_without_wrapping_around():
    codes = TensorSpec(name="code", dtype=DType.UINT8, shape=(1, 1))
    reference = FunctionRunner(lambda a: np.array([[5]], dtype=np.uint8), (X,), (codes,))
    served = FunctionRunner(lambda a: np.array([[3]], dtype=np.uint8), (X,), (codes,))
    check = compare((Stage(role="tail", reference=reference, served=served),), (), samples([0.0, 0.0, 0.0]))
    assert check.max_abs_diff == {"tail/code": 2.0}


def test_an_empty_sample_stream_is_refused():
    stage = Stage(role="head", reference=identity((X,), (Y,)), served=identity((X,), (Y,)))
    with pytest.raises(ImporterError, match="no samples"):
        compare((stage,), (), [])


def test_cut_samples_are_fixed_float32_tensors_of_the_contract_shape():
    first, second = list(cut_samples((X,), count=2)), list(cut_samples((X,), count=2))
    assert all(np.array_equal(a["x"], b["x"]) for a, b in zip(first, second, strict=True))
    assert first[0]["x"].dtype == np.float32
    assert first[0]["x"].shape == (1, 3)
    assert not np.array_equal(first[0]["x"], first[1]["x"])


def test_accuracy_counts_samples_whose_served_top_label_is_the_true_one():
    stage = Stage(role="tail", reference=identity((X,), (Y,)), served=identity((X,), (Y,)))
    check = compare((stage,), ("y",), samples([0.0, 0.0, 1.0], [0.0, 5.0, 0.0], [3.0, 0.0, 0.0]), truths=[2, 0, 0])
    assert check.accuracy == {"y": pytest.approx(2 / 3)}
    assert check.label_agreement == {"y": 1.0}


def test_true_labels_must_match_the_samples_one_for_one():
    stage = Stage(role="tail", reference=identity((X,), (Y,)), served=identity((X,), (Y,)))
    with pytest.raises(ImporterError, match="true labels"):
        compare((stage,), ("y",), samples([0.0, 0.0, 1.0], [0.0, 5.0, 0.0]), truths=[2])
    with pytest.raises(ImporterError, match="true labels"):
        compare((stage,), ("y",), samples([0.0, 0.0, 1.0]), truths=[2, 0])
