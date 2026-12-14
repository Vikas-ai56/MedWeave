"""The interface every runtime implements, and loading a part file with the runtime its format names.

`load_runner` checks the file's SHA-256 before any runtime sees the bytes, then imports only the runner
module for that format, so a machine needs only the runtimes it serves: a hospital PC with ONNX parts
never imports torch. A runner refuses a file whose declared inputs and outputs differ from the specs.
Design: docs/inference/02-artifacts-and-importer.md.
"""

import hashlib
import importlib
from collections.abc import Mapping, Sequence
from typing import Any, Protocol, runtime_checkable

import numpy as np

from serving.contract import FileFormat, TensorSpecs

RUNNERS = {
    FileFormat.ONNX: "serving.artifacts.onnx_runner:OnnxRunner",
    FileFormat.TORCH_EXPORT: "serving.artifacts.torch_runner:TorchRunner",
    FileFormat.TENSORRT: "serving.artifacts.tensorrt_runner:TensorRtRunner",
    FileFormat.TORCH_TENSORRT: "serving.artifacts.torch_tensorrt_runner:TorchTensorRtRunner",
}


class ModelFileError(ValueError):
    pass


@runtime_checkable
class Runner(Protocol):
    inputs: TensorSpecs
    outputs: TensorSpecs

    def run(self, arrays: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]: ...


def load_runner(
    file_format: FileFormat, data: bytes, sha256: str, inputs: TensorSpecs, outputs: TensorSpecs, max_batch: int = 1
) -> Runner:
    if max_batch > 1 and file_format != FileFormat.ONNX:
        raise ModelFileError(f"only ONNX parts can run several requests at once, not {file_format}")
    if hashlib.sha256(data).hexdigest() != sha256:
        raise ModelFileError("the file's SHA-256 does not match its card")
    module_name, class_name = RUNNERS[file_format].split(":")
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as error:
        raise ModelFileError(f"{file_format} parts need {error.name!r}, which is not installed here") from error
    load = getattr(module, class_name).load
    return load(data, inputs, outputs, max_batch) if max_batch > 1 else load(data, inputs, outputs)


def check_declared(side: str, found: Sequence[tuple[Any, ...]], expected: Sequence[tuple[Any, ...]]) -> None:
    if list(found) != list(expected):
        raise ModelFileError(f"the file's {side} {list(found)} differ from the card's {list(expected)}")
