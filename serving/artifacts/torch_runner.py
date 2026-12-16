"""PyTorch parts: a `torch.export` file, run with PyTorch on CPU. No training code is needed to load one.

torch opens these files with pickle, so `load_runner` checks the file's SHA-256 against its card before
`TorchRunner.load` sees the bytes. Inputs are passed in spec order; names come from the specs because a
`torch.export` file keeps only positions, so the declared check compares types and shapes in order. The
exported module itself refuses inputs of another shape. Importers also wrap a live module in a
`TorchRunner` as the parity reference. Design: docs/inference/02-artifacts-and-importer.md.
"""

import io
import zipfile
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Self

import numpy as np
import torch

from serving.artifacts.runner import ModelFileError, check_declared
from serving.contract import DType, TensorSpecs

TORCH_TYPES = {DType.FLOAT32: torch.float32, DType.UINT8: torch.uint8, DType.INT64: torch.int64}


class TorchRunner:
    device = "cpu"

    def __init__(self, module: Callable[..., Any], inputs: TensorSpecs, outputs: TensorSpecs) -> None:
        self.module = module
        self.inputs = inputs
        self.outputs = outputs

    @classmethod
    def load(cls, data: bytes, inputs: TensorSpecs, outputs: TensorSpecs) -> Self:
        try:
            program = torch.export.load(io.BytesIO(data))
        except (zipfile.BadZipFile, RuntimeError) as error:
            raise ModelFileError(f"not a torch.export file: {error}") from error
        signature = program.graph_signature
        check_declared("inputs", declared(program, signature.user_inputs), expected(inputs))
        check_declared("outputs", declared(program, signature.user_outputs), expected(outputs))
        return cls(program.module(), inputs, outputs)

    def run(self, arrays: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        with torch.inference_mode():
            results = self.module(*(torch.from_numpy(arrays[spec.name]).to(self.device) for spec in self.inputs))
        results = results if isinstance(results, tuple) else (results,)
        return {spec.name: result.cpu().numpy() for spec, result in zip(self.outputs, results, strict=True)}


def declared(program: torch.export.ExportedProgram, names: Sequence[str]) -> list[tuple[object, tuple[int, ...]]]:
    nodes = {node.name: node for node in program.graph.nodes}
    return [described(nodes[name].meta.get("val")) for name in names]


def described(value: object) -> tuple[object, tuple[int, ...]]:
    if isinstance(value, torch.Tensor):
        return value.dtype, tuple(value.shape)
    return value, ()


def expected(specs: TensorSpecs) -> list[tuple[object, tuple[int, ...]]]:
    return [(TORCH_TYPES[spec.dtype], spec.shape) for spec in specs]
