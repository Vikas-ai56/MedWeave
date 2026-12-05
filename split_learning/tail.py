from collections.abc import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from split_learning.config import SplitModelConfig, seeded


class Dropout(nn.Module):
    """`nn.Dropout` that can draw its mask from its own generator instead of the process-wide one.

    With `generator` unset it is exactly `nn.Dropout`. It has no parameters, so checkpoints are unchanged.
    """

    def __init__(self, p: float) -> None:
        super().__init__()
        self.p = p
        self.generator: torch.Generator | None = None

    def forward(self, inputs: Tensor) -> Tensor:
        if not self.training or self.p == 0:
            return inputs
        if self.generator is None:
            return F.dropout(inputs, self.p, training=True)
        keep = torch.empty_like(inputs).bernoulli_(1 - self.p, generator=self.generator)
        return inputs * keep / (1 - self.p)


class Tail(nn.Module):
    """Institution-local end of the U: Backbone output -> class logits (no softmax)."""

    def __init__(
        self, in_channels: int, hidden: Sequence[int], num_classes: int, dropout: float = 0.0
    ) -> None:
        super().__init__()
        widths = [in_channels, *hidden]
        layers: list[nn.Module] = [nn.AdaptiveAvgPool2d(1), nn.Flatten()]
        for in_features, out_features in zip(widths, widths[1:]):
            layers += [nn.Linear(in_features, out_features), nn.ReLU()]
        if dropout > 0:
            layers.append(Dropout(dropout))
        layers.append(nn.Linear(widths[-1], num_classes))
        self.layers = nn.Sequential(*layers)

    def forward(self, activations: Tensor) -> Tensor:
        return self.layers(activations)


def build_tail(config: SplitModelConfig) -> Tail:
    with seeded(config.seed + 2):
        return Tail(config.backbone_channels[-1], config.tail_hidden, config.num_classes, config.tail_dropout)
