"""Export a torch module to one ONNX file (opset 23) with its weights inside, named by the given specs.

Saving the exporter's result to disk puts the weights in a separate file, so the bytes are taken from the
in-memory model instead.
"""

import torch
from torch import nn

from serving.contract import TensorSpecs
from serving.importers.exporters.examples import example_inputs

OPSET = 23


def export_onnx(module: nn.Module, inputs: TensorSpecs, outputs: TensorSpecs) -> bytes:
    program = torch.onnx.export(
        module,
        example_inputs(inputs),
        input_names=[spec.name for spec in inputs],
        output_names=[spec.name for spec in outputs],
        dynamo=True,
        opset_version=OPSET,
        verbose=False,
    )
    return program.model_proto.SerializeToString()
