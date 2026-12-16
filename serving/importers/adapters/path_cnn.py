"""PathCNN v1 with GroupNorm on PathMNIST, built only with training's own code, one adapter per training pipeline.

Same structure as training's `MODEL_CONFIG` (`coordinator/engine/turn.py`). The two pipelines that train it
scale images differently, and a checkpoint is only correct with the scaling it was trained on:
- `path_cnn_v1-group`, distributed training (the name `coordinator/session/driver.py` records as the run's
  adapter): ÷255 into [0, 1], the same values as `institution_data.batches.to_model_inputs`.
- `path_cnn_v1-group-experiment`, the experiment runner (`experiments/pathmnist/run.py`): ÷127.5 − 1 into
  [−1, 1], through the runner's own `experiments.pathmnist.data.to_model_input`.
Head `tile`: uint8 image [1, 28, 28, 3] → float → channels first → the pipeline's scaling → Head (the cast
comes first because TensorRT takes a uint8 input only straight into a cast). Tail `tissue-class`: Tail →
softmax → `probabilities` [1, 9], labelled with PathMNIST's classes. Samples and their true labels: the test
split of a PathMNIST `.npz` file, the split both pipelines report their test accuracy on.
"""

from collections.abc import Callable, Iterator, Mapping
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from experiments.pathmnist.data import to_model_input
from institution_data.pathmnist import CLASS_NAMES, IMAGE_SHAPE, load_split
from serving.contract import CutContract, DType, TensorSpec
from serving.importers.adapter import TorchHead, TorchTail
from split_learning.backbone import build_backbone
from split_learning.checkpoint import (
    load_module_state,
    read_backbone_checkpoint,
    read_checkpoint,
)
from split_learning.head import build_head
from split_learning.path_cnn import path_cnn_v1_config
from split_learning.tail import build_tail

CONFIG = path_cnn_v1_config(norm="group")
IMAGE = TensorSpec(name="image", dtype=DType.UINT8, shape=(1, *IMAGE_SHAPE))
PROBABILITIES = TensorSpec(name="probabilities", dtype=DType.FLOAT32, shape=(1, len(CLASS_NAMES)))
SAMPLE_SPLIT = "test"


def scale_to_unit(images: Tensor) -> Tensor:
    return images / 255.0


class ImageHead(nn.Module):
    def __init__(self, head: nn.Module, scale: Callable[[Tensor], Tensor]) -> None:
        super().__init__()
        self.head = head
        self.scale = scale

    def forward(self, image: Tensor) -> Tensor:
        return self.head(self.scale(image.float().permute(0, 3, 1, 2)))


class ProbabilityTail(nn.Module):
    def __init__(self, tail: nn.Module) -> None:
        super().__init__()
        self.tail = tail

    def forward(self, activations: Tensor) -> Tensor:
        return torch.softmax(self.tail(activations), dim=-1)


class PathCnnAdapter:
    contract = CutContract(
        inputs=(TensorSpec(name="head_output", dtype=DType.FLOAT32, shape=(1, *CONFIG.head_output_shape)),),
        outputs=(TensorSpec(name="backbone_output", dtype=DType.FLOAT32, shape=(1, *CONFIG.backbone_output_shape)),),
    )

    def __init__(self, name: str, scale: Callable[[Tensor], Tensor]) -> None:
        self.name = name
        self.scale = scale

    def load_backbone(self, checkpoint: Path) -> nn.Module:
        state, _ = read_backbone_checkpoint(checkpoint)
        return with_weights(build_backbone(CONFIG), state, "Backbone")

    def load_heads(self, checkpoint: Path) -> list[TorchHead]:
        head = with_weights(build_head(CONFIG), read_checkpoint(checkpoint, ("head",))["head"], "Head")
        return [TorchHead(name="tile", module=ImageHead(head, self.scale).eval(), inputs=(IMAGE,))]

    def load_tails(self, checkpoint: Path) -> list[TorchTail]:
        tail = with_weights(build_tail(CONFIG), read_checkpoint(checkpoint, ("tail",))["tail"], "Tail")
        return [
            TorchTail(
                name="tissue-class",
                module=ProbabilityTail(tail).eval(),
                outputs=(PROBABILITIES,),
                labels={PROBABILITIES.name: CLASS_NAMES},
            )
        ]

    def samples(self, head_name: str, data: Path) -> Iterator[dict[str, np.ndarray]]:
        images = load_split(data, SAMPLE_SPLIT).images
        for index in range(len(images)):
            yield {IMAGE.name: images[index : index + 1]}

    def sample_labels(self, head_name: str, data: Path) -> np.ndarray:
        return load_split(data, SAMPLE_SPLIT).labels


DISTRIBUTED = PathCnnAdapter("path_cnn_v1-group", scale_to_unit)
EXPERIMENT = PathCnnAdapter("path_cnn_v1-group-experiment", to_model_input)


def with_weights(module: nn.Module, state: Mapping[str, Tensor], name: str) -> nn.Module:
    load_module_state(module, state, name)
    return module.eval()
