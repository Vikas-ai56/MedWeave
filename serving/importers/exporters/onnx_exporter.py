"""Export a torch module to one ONNX file (opset 23) with its weights inside, named by the given specs.

Saving the exporter's result to disk puts the weights in a separate file, so the bytes are taken from the
in-memory model instead. With `max_batch` above 1 the batch dim is left open, up to that many.
"""

import torch
from torch import nn

from serving.contract import TensorSpecs
from serving.importers.exporters.examples import example_inputs

OPSET = 23


def export_onnx(module: nn.Module, inputs: TensorSpecs, outputs: TensorSpecs, max_batch: int = 1) -> bytes:
    batched = max_batch > 1
    batch = torch.export.Dim("batch", min=1, max=max_batch) if batched else None
    program = torch.onnx.export(
        module,
        example_inputs(inputs, batch=2 if batched else None),
        input_names=[spec.name for spec in inputs],
        output_names=[spec.name for spec in outputs],
        dynamo=True,
        opset_version=OPSET,
        dynamic_shapes=tuple({0: batch} for _ in inputs) if batched else None,
        verbose=False,
    )
    return program.model_proto.SerializeToString()
