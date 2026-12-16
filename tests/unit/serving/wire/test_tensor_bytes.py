"""Tensors to bytes and back: exact, in contract order, read without a copy, sizes checked."""

import numpy as np
import pytest

from serving.contract import DType, TensorSpec
from serving.wire import TensorSizeError, from_bytes, to_bytes


def test_round_trip_is_exact(contract):
    head_output = np.random.default_rng(0).standard_normal((1, 32, 14, 14), dtype=np.float32)
    payloads = to_bytes({"head_output": head_output}, contract.inputs)
    assert [len(payload) for payload in payloads] == [25_088]
    assert np.array_equal(from_bytes(payloads, contract.inputs)["head_output"], head_output)


def test_tensors_travel_in_contract_order():
    specs = (
        TensorSpec(name="tile", dtype=DType.FLOAT32, shape=(1, 4)),
        TensorSpec(name="clinical", dtype=DType.FLOAT32, shape=(1, 2)),
    )
    arrays = {"clinical": np.full((1, 2), 7.0, np.float32), "tile": np.arange(4, dtype=np.float32).reshape(1, 4)}
    assert to_bytes(arrays, specs) == [arrays["tile"].tobytes(), arrays["clinical"].tobytes()]


def test_from_bytes_reads_in_place_without_a_copy(contract):
    payload = bytes(contract.inputs[0].nbytes)
    array = from_bytes([payload], contract.inputs)["head_output"]
    assert not array.flags.owndata and not array.flags.writeable


@pytest.mark.parametrize("payloads", [[], [bytes(25_087)], [bytes(25_088), bytes(25_088)]], ids=["none", "short", "extra"])
def test_wrong_tensor_count_or_size_is_refused(contract, payloads):
    with pytest.raises(TensorSizeError):
        from_bytes(payloads, contract.inputs)
