"""Example inputs every exporter traces with: zeros of each spec's exact type and shape, so no dim varies."""

import torch

from serving.artifacts.torch_runner import TORCH_TYPES
from serving.contract import TensorSpecs


def example_inputs(specs: TensorSpecs, device: str = "cpu") -> tuple[torch.Tensor, ...]:
    return tuple(torch.zeros(spec.shape, dtype=TORCH_TYPES[spec.dtype], device=device) for spec in specs)
