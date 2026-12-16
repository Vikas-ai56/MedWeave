"""Example inputs every exporter traces with: zeros of each spec's exact type and shape, so no dim varies.

A part that must accept several requests at once is traced with a batch of 2, so the batch dim is not fixed."""

import torch

from serving.artifacts.torch_runner import TORCH_TYPES
from serving.contract import TensorSpecs


def example_inputs(specs: TensorSpecs, device: str = "cpu", batch: int | None = None) -> tuple[torch.Tensor, ...]:
    return tuple(
        torch.zeros(spec.shape if batch is None else (batch, *spec.shape[1:]), dtype=TORCH_TYPES[spec.dtype], device=device)
        for spec in specs
    )
