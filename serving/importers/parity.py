"""Compare a site's ONNX chain with its torch chain on the adapter's samples, for one Head–Tail pair.

Each sample goes Head → Backbone → Tail twice, once in torch and once in ONNX. The largest absolute
difference is kept per tensor (`head/…`, `backbone/…`, `tail/…`), and for each labelled Tail output the
share of samples whose top label is the same.
"""

from collections.abc import Collection, Iterable, Mapping

import numpy as np
import torch
from pydantic import ConfigDict
from torch import nn

from serving.artifacts import OnnxModel
from serving.contract import ParityCheck
from serving.contract.base import FrozenModel
from serving.importers.adapter import ImporterError


class Part(FrozenModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    name: str
    module: nn.Module
    onnx_model: OnnxModel

    def run_torch(self, arrays: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        with torch.inference_mode():
            results = self.module(*(torch.from_numpy(arrays[spec.name]) for spec in self.onnx_model.inputs))
        results = results if isinstance(results, tuple) else (results,)
        return {spec.name: result.numpy() for spec, result in zip(self.onnx_model.outputs, results, strict=True)}


def check_chain(
    head: Part, backbone: Part, tail: Part, labelled_outputs: Collection[str], samples: Iterable[dict[str, np.ndarray]]
) -> ParityCheck:
    differences: dict[str, float] = {}
    matches = dict.fromkeys(labelled_outputs, 0)
    count = 0
    for sample in samples:
        torch_arrays = onnx_arrays = sample
        for role, part in (("head", head), ("backbone", backbone), ("tail", tail)):
            torch_arrays, onnx_arrays = part.run_torch(torch_arrays), part.onnx_model.run(onnx_arrays)
            for name, expected in torch_arrays.items():
                key = f"{role}/{name}"
                difference = float(np.max(np.abs(onnx_arrays[name] - expected)))
                differences[key] = max(differences.get(key, 0.0), difference)
        for name in matches:
            matches[name] += int(np.argmax(torch_arrays[name]) == np.argmax(onnx_arrays[name]))
        count += 1
    if count == 0:
        raise ImporterError(f"the adapter gave no samples for Head {head.name!r}")
    return ParityCheck(
        head_name=head.name,
        tail_name=tail.name,
        samples=count,
        max_abs_diff=differences,
        label_agreement={name: matched / count for name, matched in matches.items()},
    )
