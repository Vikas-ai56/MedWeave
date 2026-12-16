"""Compare served part files with the PyTorch parts they came from, stage by stage, on the same samples.

A `Stage` holds one role's reference runner (the PyTorch module) and served runner (the part file). Each
sample goes through the stages twice, once through the references and once through the served runners,
each chain feeding its own outputs forward. The largest absolute difference is kept per `<role>/<tensor>`,
and for each labelled output the share of samples whose top label is the same. When the true label of
each sample is given (`truths`, in sample order), `accuracy` is the share whose served top label is the
true one; that is what catches a part prepared differently from training in both chains. A stage whose reference and
served runner are one object (the PyTorch Backbone in `import-plugs`) carries earlier differences forward.
`cut_samples` gives the fixed random cut tensors the Backbone is checked on, because MedWeave holds no
hospital Head. `batch_differences` checks a Backbone made to run several requests at once: one full batch
through the served file against each row run alone through PyTorch. Design: docs/inference/02-artifacts-and-importer.md.
"""

from collections.abc import Collection, Iterable, Iterator, Sequence

import numpy as np
from pydantic import ConfigDict

from serving.artifacts import Runner
from serving.contract import ParityCheck, TensorSpecs
from serving.contract.base import FrozenModel
from serving.importers.adapter import ImporterError

BACKBONE_SAMPLES = 64
BACKBONE_SEED = 0


class Stage(FrozenModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    role: str
    reference: Runner
    served: Runner


def compare(
    stages: Sequence[Stage],
    labelled_outputs: Collection[str],
    samples: Iterable[dict[str, np.ndarray]],
    truths: Sequence[int] = (),
) -> ParityCheck:
    differences: dict[str, float] = {}
    matches = dict.fromkeys(labelled_outputs, 0)
    correct = dict.fromkeys(labelled_outputs if len(truths) else (), 0)
    count = 0
    for sample in samples:
        reference_arrays = served_arrays = sample
        for stage in stages:
            reference_arrays, served_arrays = stage.reference.run(reference_arrays), stage.served.run(served_arrays)
            for name, expected in reference_arrays.items():
                key = f"{stage.role}/{name}"
                difference = float(np.max(np.abs(served_arrays[name].astype(np.float64) - expected.astype(np.float64))))
                differences[key] = max(differences.get(key, 0.0), difference)
        for name in matches:
            matches[name] += int(np.argmax(reference_arrays[name]) == np.argmax(served_arrays[name]))
        for name in correct:
            if count >= len(truths):
                raise ImporterError(f"more samples than true labels ({len(truths)})")
            correct[name] += int(np.argmax(served_arrays[name]) == truths[count])
        count += 1
    if count == 0:
        raise ImporterError(f"no samples to compare for {[stage.role for stage in stages]}")
    if correct and count != len(truths):
        raise ImporterError(f"{count} samples but {len(truths)} true labels")
    return ParityCheck(
        samples=count,
        max_abs_diff=differences,
        label_agreement={name: matched / count for name, matched in matches.items()},
        accuracy={name: right / count for name, right in correct.items()},
    )


def cut_samples(specs: TensorSpecs, count: int = BACKBONE_SAMPLES) -> Iterator[dict[str, np.ndarray]]:
    generator = np.random.default_rng(BACKBONE_SEED)
    for _ in range(count):
        yield {spec.name: generator.standard_normal(spec.shape, dtype=np.float32) for spec in specs}


def batch_differences(reference: Runner, served: Runner, specs: TensorSpecs, size: int) -> dict[str, float]:
    samples = list(cut_samples(specs, size))
    stacked = {spec.name: np.concatenate([sample[spec.name] for sample in samples]) for spec in specs}
    together = served.run(stacked)
    differences: dict[str, float] = {}
    for row, sample in enumerate(samples):
        alone = reference.run(sample)
        for name, expected in alone.items():
            difference = float(np.max(np.abs(together[name][row : row + 1].astype(np.float64) - expected.astype(np.float64))))
            key = f"backbone-batch/{name}"
            differences[key] = max(differences.get(key, 0.0), difference)
    return differences
