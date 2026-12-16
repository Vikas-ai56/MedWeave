"""PyTorch parts: a `torch.export` file runs like its module without the module's code; other specs are refused."""

import hashlib
import io

import numpy as np
import pytest
import torch
from torch import Tensor, nn

from serving.artifacts import ModelFileError, load_runner
from serving.contract import DType, FileFormat, TensorSpec

INPUTS = (
    TensorSpec(name="image", dtype=DType.UINT8, shape=(1, 4, 4, 3)),
    TensorSpec(name="codes", dtype=DType.INT64, shape=(1, 2)),
)
OUTPUTS = (
    TensorSpec(name="features", dtype=DType.FLOAT32, shape=(1, 5)),
    TensorSpec(name="score", dtype=DType.FLOAT32, shape=(1, 1)),
)


class ImageAndCodes(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(48, 5)
        self.embedding = nn.Embedding(10, 5)

    def forward(self, image: Tensor, codes: Tensor) -> tuple[Tensor, Tensor]:
        features = self.linear(image.flatten(1).float() / 255.0) + self.embedding(codes).sum(dim=1)
        return features, torch.sigmoid(features.sum(dim=1, keepdim=True))


def exported(module: nn.Module) -> bytes:
    program = torch.export.export(module, (torch.zeros(1, 4, 4, 3, dtype=torch.uint8), torch.zeros(1, 2, dtype=torch.int64)))
    buffer = io.BytesIO()
    torch.export.save(program, buffer)
    return buffer.getvalue()


def load(data: bytes, inputs=INPUTS, outputs=OUTPUTS):
    return load_runner(FileFormat.TORCH_EXPORT, data, hashlib.sha256(data).hexdigest(), inputs, outputs)


@pytest.fixture
def module() -> nn.Module:
    with torch.random.fork_rng():
        torch.manual_seed(0)
        return ImageAndCodes().eval()


def test_a_file_runs_like_its_module_and_names_outputs_from_the_specs(module):
    runner = load(exported(module))
    generator = np.random.default_rng(0)
    arrays = {
        "image": generator.integers(0, 256, (1, 4, 4, 3), dtype=np.uint8),
        "codes": generator.integers(0, 10, (1, 2), dtype=np.int64),
    }
    with torch.inference_mode():
        features, score = module(torch.from_numpy(arrays["image"]), torch.from_numpy(arrays["codes"]))
    results = runner.run(arrays)
    assert set(results) == {"features", "score"}
    assert np.array_equal(results["features"], features.numpy())
    assert np.array_equal(results["score"], score.numpy())


@pytest.mark.parametrize(
    ("inputs", "outputs"),
    [
        ((INPUTS[1], INPUTS[0]), OUTPUTS),
        ((INPUTS[0].model_copy(update={"dtype": DType.FLOAT32}), INPUTS[1]), OUTPUTS),
        (INPUTS, (OUTPUTS[0].model_copy(update={"shape": (1, 6)}), OUTPUTS[1])),
        (INPUTS, (OUTPUTS[0],)),
    ],
    ids=["input-order", "input-type", "output-shape", "output-count"],
)
def test_declared_inputs_and_outputs_must_equal_the_specs(module, inputs, outputs):
    with pytest.raises(ModelFileError, match="differ"):
        load(exported(module), inputs, outputs)


def test_bytes_that_are_not_a_torch_export_file_are_refused():
    with pytest.raises(ModelFileError, match="not a torch.export file"):
        load(b"not a zip archive")


def test_an_input_of_another_batch_size_is_refused(module):
    runner = load(exported(module))
    arrays = {"image": np.zeros((2, 4, 4, 3), np.uint8), "codes": np.zeros((2, 2), np.int64)}
    with pytest.raises(AssertionError):
        runner.run(arrays)
