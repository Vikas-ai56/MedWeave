"""Tensor sizes, and the shapes a spec refuses."""

import pytest

from serving.contract import DType, TensorSpec, ValidationError


def test_pathcnn_cut_tensors_are_25088_bytes_each(contract):
    assert contract.inputs[0].nbytes == 25_088
    assert contract.outputs[0].nbytes == 25_088


def test_bytes_per_value_follow_the_number_type():
    assert TensorSpec(name="image", dtype=DType.UINT8, shape=(1, 28, 28, 3)).nbytes == 2_352
    assert TensorSpec(name="token_ids", dtype=DType.INT64, shape=(1, 256)).nbytes == 2_048


@pytest.mark.parametrize("shape", [(), (2, 32), (1, 0)], ids=["empty", "batch-of-2", "zero-dim"])
def test_a_shape_starts_with_a_batch_of_one_and_has_no_empty_dims(shape):
    with pytest.raises(ValidationError):
        TensorSpec(name="head_output", dtype=DType.FLOAT32, shape=shape)
