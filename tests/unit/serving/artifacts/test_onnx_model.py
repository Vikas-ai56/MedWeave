"""`OnnxModel`: runs a file that matches its card; refuses a wrong SHA-256, separate weight files and other specs."""

import hashlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from serving.artifacts import ModelFileError, OnnxModel
from serving.contract import DType, TensorSpec

WEIGHTS = np.arange(12, dtype=np.float32).reshape(4, 3)
INPUTS = (TensorSpec(name="x", dtype=DType.FLOAT32, shape=(1, 4)),)
OUTPUTS = (TensorSpec(name="y", dtype=DType.FLOAT32, shape=(1, 3)),)


def matmul_model() -> onnx.ModelProto:
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["x", "weights"], ["y"])],
        "matmul",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 3])],
        [numpy_helper.from_array(WEIGHTS, "weights")],
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 23)], ir_version=11)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def test_a_matching_file_loads_and_runs():
    data = matmul_model().SerializeToString()
    model = OnnxModel.load(data, sha256(data), INPUTS, OUTPUTS)
    x = np.ones((1, 4), np.float32)
    assert np.array_equal(model.run({"x": x})["y"], x @ WEIGHTS)


def test_a_sha256_mismatch_is_refused_before_the_bytes_are_parsed():
    with pytest.raises(ModelFileError, match="SHA-256"):
        OnnxModel.load(b"not an onnx file", sha256(b"another file"), INPUTS, OUTPUTS)


def test_weights_in_a_separate_file_are_refused_even_from_the_working_directory(tmp_path, monkeypatch):
    path = tmp_path / "model.onnx"
    onnx.save_model(matmul_model(), path, save_as_external_data=True, location="model.onnx.data", size_threshold=0)
    monkeypatch.chdir(tmp_path)
    data = path.read_bytes()
    with pytest.raises(ModelFileError, match="inside the file"):
        OnnxModel.load(data, sha256(data), INPUTS, OUTPUTS)


@pytest.mark.parametrize(
    ("inputs", "outputs"),
    [
        ((TensorSpec(name="image", dtype=DType.FLOAT32, shape=(1, 4)),), OUTPUTS),
        ((TensorSpec(name="x", dtype=DType.INT64, shape=(1, 4)),), OUTPUTS),
        (INPUTS, (TensorSpec(name="y", dtype=DType.FLOAT32, shape=(1, 4)),)),
    ],
    ids=["input-name", "input-type", "output-shape"],
)
def test_declared_inputs_and_outputs_must_equal_the_specs(inputs, outputs):
    data = matmul_model().SerializeToString()
    with pytest.raises(ModelFileError, match="differ"):
        OnnxModel.load(data, sha256(data), inputs, outputs)


def test_one_session_runs_on_several_threads_at_once():
    data = matmul_model().SerializeToString()
    model = OnnxModel.load(data, sha256(data), INPUTS, OUTPUTS)
    batches = [np.full((1, 4), value, np.float32) for value in range(64)]
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda x: model.run({"x": x})["y"], batches))
    assert all(np.array_equal(result, x @ WEIGHTS) for result, x in zip(results, batches, strict=True))
