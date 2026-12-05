"""Export a torch module to one ONNX file (opset 23) with its weights inside, named by the given specs.

Saving the exporter's result to disk puts the weights in a separate file, so the bytes are taken from the
in-memory model instead. Every dim is fixed by the specs.
"""

import torch
from torch import nn

from serving.contract import DType, TensorSpecs

OPSET = 23
TORCH_TYPES = {DType.FLOAT32: torch.float32, DType.UINT8: torch.uint8, DType.INT64: torch.int64}


def export_onnx(module: nn.Module, inputs: TensorSpecs, outputs: TensorSpecs) -> bytes:
    examples = tuple(torch.zeros(spec.shape, dtype=TORCH_TYPES[spec.dtype]) for spec in inputs)
    program = torch.onnx.export(
        module,
        examples,
        input_names=[spec.name for spec in inputs],
        output_names=[spec.name for spec in outputs],
        dynamo=True,
        opset_version=OPSET,
        verbose=False,
    )
    return program.model_proto.SerializeToString()
