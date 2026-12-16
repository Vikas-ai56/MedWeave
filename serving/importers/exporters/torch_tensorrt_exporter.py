"""Compile a torch module with Torch-TensorRT and save it as one `torch.export` file: TensorRT runs the
operations it supports and PyTorch the rest. FP32 only with TF32 off, so results stay within the parity
tolerance. Run it on the GPU type that will serve the part. A copy of the module goes to the GPU, so the
caller's module stays on the CPU as the parity reference."""

import copy
import tempfile
from pathlib import Path

import torch
import torch_tensorrt
from torch import nn

from serving.contract import TensorSpecs
from serving.importers.exporters.examples import example_inputs


def export_torch_tensorrt(module: nn.Module, inputs: TensorSpecs, outputs: TensorSpecs) -> bytes:
    examples = example_inputs(inputs, device="cuda")
    program = torch.export.export(copy.deepcopy(module).to("cuda"), examples)
    compiled = torch_tensorrt.dynamo.compile(
        program, arg_inputs=examples, enabled_precisions={torch.float32}, disable_tf32=True
    )
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "part.pt2"
        torch_tensorrt.save(compiled, str(path), output_format="exported_program", arg_inputs=list(examples))
        return path.read_bytes()
