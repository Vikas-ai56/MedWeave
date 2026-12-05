"""`load_runner`: the SHA-256 is checked before any runtime sees the bytes, a missing runtime is reported
plainly, and a machine loads only the runtimes it serves."""

import hashlib
import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

from serving.artifacts import ModelFileError, load_runner
from serving.contract import DType, FileFormat, TensorSpec

SPECS = (TensorSpec(name="x", dtype=DType.FLOAT32, shape=(1, 4)),)
REPOSITORY = Path(__file__).resolve().parents[4]


@pytest.mark.parametrize("file_format", list(FileFormat))
def test_a_sha256_mismatch_is_refused_before_any_runtime_reads_the_file(file_format):
    with pytest.raises(ModelFileError, match="SHA-256"):
        load_runner(file_format, b"any bytes", hashlib.sha256(b"other bytes").hexdigest(), SPECS, SPECS)


@pytest.mark.parametrize(
    ("file_format", "library"),
    [(FileFormat.TENSORRT, "tensorrt"), (FileFormat.TORCH_TENSORRT, "torch_tensorrt")],
)
def test_a_format_whose_runtime_is_not_installed_is_refused_plainly(file_format, library):
    if importlib.util.find_spec(library) is not None:
        pytest.skip(f"{library} is installed on this machine")
    data = b"an engine"
    with pytest.raises(ModelFileError, match="not installed"):
        load_runner(file_format, data, hashlib.sha256(data).hexdigest(), SPECS, SPECS)


def test_a_machine_with_onnx_parts_never_imports_torch():
    script = """
import hashlib, sys
from onnx import TensorProto, helper
from serving.artifacts import load_runner
from serving.contract import DType, FileFormat, TensorSpec
graph = helper.make_graph(
    [helper.make_node("Relu", ["x"], ["y"])], "relu",
    [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
    [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
)
data = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 23)], ir_version=11).SerializeToString()
x = TensorSpec(name="x", dtype=DType.FLOAT32, shape=(1, 4))
y = TensorSpec(name="y", dtype=DType.FLOAT32, shape=(1, 4))
runner = load_runner(FileFormat.ONNX, data, hashlib.sha256(data).hexdigest(), (x,), (y,))
import numpy as np
runner.run({"x": np.ones((1, 4), np.float32)})
print(sorted(name for name in sys.modules if name.split(".")[0] in {"torch", "tensorrt", "torch_tensorrt"}))
"""
    result = subprocess.run([sys.executable, "-c", script], cwd=REPOSITORY, capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "[]"
