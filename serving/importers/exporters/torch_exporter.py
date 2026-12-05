"""Export a torch module to one `torch.export` file. The file keeps inputs and outputs by position, not
name; `TorchRunner` applies the spec names."""

import io

import torch
from torch import nn

from serving.contract import TensorSpecs
from serving.importers.exporters.examples import example_inputs


def export_torch(module: nn.Module, inputs: TensorSpecs, outputs: TensorSpecs) -> bytes:
    program = torch.export.export(module, example_inputs(inputs))
    buffer = io.BytesIO()
    torch.export.save(program, buffer)
    return buffer.getvalue()
