"""Torch-TensorRT parts: a `torch.export` file in which TensorRT engines run what they support on the GPU
and PyTorch runs the rest. Needs torch, torch_tensorrt and an NVIDIA GPU.

Importing `torch_tensorrt` registers the engine type these files refer to, so this module imports it
before any file is opened. Inputs move to the GPU and outputs come back to the CPU. Design:
docs/inference/02-artifacts-and-importer.md.
"""

import importlib

from serving.artifacts.torch_runner import TorchRunner

importlib.import_module("torch_tensorrt")


class TorchTensorRtRunner(TorchRunner):
    device = "cuda"
