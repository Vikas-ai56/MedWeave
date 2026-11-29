"""Forward half of the U-shaped split.

Each function returns a detached copy (what crosses the network) plus a pass
object holding the local autograd graph, which the matching backward function
in `split_learning.backward` consumes. Copying means that, even in one process,
a receiver can never write into the sender's tensors.

A received tensor is made contiguous before it is used: that is the layout the
split-step wire carries (C-contiguous bytes). CPU kernels round differently per
memory layout, and the data loader's NHWC-to-NCHW permute makes in-process
activations channels-last, so without this an in-process turn and a networked
one would differ in the last bits.
"""

from collections.abc import Callable
from dataclasses import dataclass

import torch.nn.functional as F
from torch import Tensor

from split_learning.backbone import Backbone
from split_learning.head import Head
from split_learning.tail import Tail

LossFn = Callable[[Tensor, Tensor], Tensor]


@dataclass(frozen=True)
class HeadPass:
    activations: Tensor


@dataclass(frozen=True)
class BackbonePass:
    received: Tensor
    output: Tensor


@dataclass(frozen=True)
class TailPass:
    received: Tensor
    logits: Tensor
    loss: Tensor


def head_forward(head: Head, inputs: Tensor) -> tuple[Tensor, HeadPass]:
    activations = head(inputs)
    return activations.detach().clone(), HeadPass(activations)


def backbone_forward(backbone: Backbone, smashed: Tensor) -> tuple[Tensor, BackbonePass]:
    received = smashed.detach().contiguous().requires_grad_()
    output = backbone(received)
    return output.detach().clone(), BackbonePass(received, output)


def tail_forward(
    tail: Tail,
    backbone_output: Tensor,
    labels: Tensor,
    loss_fn: LossFn = F.cross_entropy,
) -> TailPass:
    received = backbone_output.detach().contiguous().requires_grad_()
    logits = tail(received)
    return TailPass(received, logits, loss_fn(logits, labels))
