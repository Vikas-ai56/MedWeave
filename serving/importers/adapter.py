"""What a model family supplies to the importer: its cut contract, its parts as torch modules, and samples.

`name` is the adapter name training records for a run (`RunManifest.adapter`). Modules come back in
evaluation mode with their weights loaded. A module's `forward` takes its inputs in spec order and returns
one tensor, or a tuple in output order. Heads and Tails are complete: a Head takes the input as the
hospital's app has it, a Tail returns the final answer. `sample_labels` gives the true label of every sample
`samples` yields, in the same order, so the import can hold the served chain to training's recorded test
accuracy. An adapter prepares inputs exactly as the training pipeline that made the checkpoint did; two
pipelines that prepare inputs differently need two adapters. Design: docs/inference/02-artifacts-and-importer.md.
"""

from collections.abc import Iterator
from pathlib import Path
from typing import Protocol

import numpy as np
from pydantic import ConfigDict, Field
from torch import nn

from serving.contract import CutContract, TensorSpecs
from serving.contract.base import FrozenModel


class ImporterError(ValueError):
    pass


class TorchHead(FrozenModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    name: str
    module: nn.Module
    inputs: TensorSpecs


class TorchTail(FrozenModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    name: str
    module: nn.Module
    outputs: TensorSpecs
    labels: dict[str, tuple[str, ...]] = Field(default_factory=dict)


class Adapter(Protocol):
    name: str
    contract: CutContract

    def load_backbone(self, checkpoint: Path) -> nn.Module: ...

    def load_heads(self, checkpoint: Path) -> list[TorchHead]: ...

    def load_tails(self, checkpoint: Path) -> list[TorchTail]: ...

    def samples(self, head_name: str, data: Path) -> Iterator[dict[str, np.ndarray]]: ...

    def sample_labels(self, head_name: str, data: Path) -> np.ndarray: ...
