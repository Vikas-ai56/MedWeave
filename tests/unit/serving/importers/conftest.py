"""A made-up adapter unlike PathCNN, so the import pipeline is tested on more than one kind of model, and
the `file_format` fixture, which runs a test once per file format.

The adapter's Head takes two inputs (float32 measurements and int64 codes). Its Tail returns labelled class
probabilities and an unlabelled score; the samples' true classes are fixed (0, 1, 2, 0, 1, 2). Weights are seeded; checkpoints are plain state dictionaries. The
TensorRT formats are skipped on machines without an NVIDIA GPU and their libraries.
"""

import importlib.util
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import Tensor, nn

from serving.contract import CutContract, DType, FileFormat, TensorSpec
from serving.importers import TorchHead, TorchTail

SAMPLES = 6
GPU_LIBRARIES = {FileFormat.TENSORRT: ("tensorrt", "cuda"), FileFormat.TORCH_TENSORRT: ("tensorrt", "torch_tensorrt")}


class ToyHead(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(4, 6)
        self.embedding = nn.Embedding(10, 6)

    def forward(self, measurements: Tensor, codes: Tensor) -> Tensor:
        return self.linear(measurements) + self.embedding(codes).mean(dim=1)


class ToyBackbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(6, 5), nn.ReLU())

    def forward(self, features: Tensor) -> Tensor:
        return self.layers(features)


class ToyTail(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.classes = nn.Linear(5, 3)
        self.score = nn.Linear(5, 1)

    def forward(self, features: Tensor) -> tuple[Tensor, Tensor]:
        return torch.softmax(self.classes(features), dim=-1), torch.sigmoid(self.score(features))


class ToyAdapter:
    name = "toy"
    contract = CutContract(
        inputs=(TensorSpec(name="head_output", dtype=DType.FLOAT32, shape=(1, 6)),),
        outputs=(TensorSpec(name="backbone_output", dtype=DType.FLOAT32, shape=(1, 5)),),
    )

    def load_backbone(self, checkpoint: Path) -> nn.Module:
        return with_weights(ToyBackbone(), checkpoint, "backbone")

    def load_heads(self, checkpoint: Path) -> list[TorchHead]:
        inputs = (
            TensorSpec(name="measurements", dtype=DType.FLOAT32, shape=(1, 4)),
            TensorSpec(name="codes", dtype=DType.INT64, shape=(1, 3)),
        )
        return [TorchHead(name="measurements-and-codes", module=with_weights(ToyHead(), checkpoint, "head"), inputs=inputs)]

    def load_tails(self, checkpoint: Path) -> list[TorchTail]:
        outputs = (
            TensorSpec(name="classes", dtype=DType.FLOAT32, shape=(1, 3)),
            TensorSpec(name="score", dtype=DType.FLOAT32, shape=(1, 1)),
        )
        return [
            TorchTail(
                name="grade-and-score",
                module=with_weights(ToyTail(), checkpoint, "tail"),
                outputs=outputs,
                labels={"classes": ("low", "medium", "high")},
            )
        ]

    def sample_labels(self, head_name: str, data: Path) -> np.ndarray:
        return np.arange(SAMPLES) % 3

    def samples(self, head_name: str, data: Path) -> Iterator[dict[str, np.ndarray]]:
        generator = np.random.default_rng(0)
        for _ in range(SAMPLES):
            yield {
                "measurements": generator.standard_normal((1, 4), dtype=np.float32),
                "codes": generator.integers(0, 10, (1, 3), dtype=np.int64),
            }


def with_weights(module: nn.Module, checkpoint: Path, key: str) -> nn.Module:
    module.load_state_dict(torch.load(checkpoint, weights_only=True)[key])
    return module.eval()


@pytest.fixture(params=list(FileFormat), ids=str)
def file_format(request: pytest.FixtureRequest) -> FileFormat:
    libraries = GPU_LIBRARIES.get(request.param, ())
    missing = [library for library in libraries if importlib.util.find_spec(library) is None]
    if libraries and (missing or not torch.cuda.is_available()):
        pytest.skip(f"{request.param} needs an NVIDIA GPU and {list(libraries)}")
    return request.param


@pytest.fixture
def toy_adapter() -> ToyAdapter:
    return ToyAdapter()


@pytest.fixture
def toy_checkpoints(tmp_path: Path) -> tuple[Path, Path]:
    backbone, site = tmp_path / "backbone.pt", tmp_path / "site.pt"
    with torch.random.fork_rng():
        torch.manual_seed(0)
        torch.save({"backbone": ToyBackbone().state_dict()}, backbone)
        torch.save({"head": ToyHead().state_dict(), "tail": ToyTail().state_dict()}, site)
    return backbone, site
