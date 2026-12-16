"""Parity reports: how closely served part files match the PyTorch parts they were exported from, and whether
the served chain is as accurate as training measured.

`import-backbone` writes a `BackboneParityReport` (the Backbone file against PyTorch on fixed random cut
tensors). `import-plugs` writes a `PlugParityReport` per site, one `PairCheck` per Head–Tail pair, with the
PyTorch Backbone in both chains. `assemble` reads both. In a `ParityCheck`, `max_abs_diff` is keyed
`<role>/<tensor>` (`head/…`, `backbone/…`, `tail/…`), `label_agreement` holds, per labelled output, the share
of samples whose top label matches PyTorch, and `accuracy` the share whose served top label is the true one.
A check passes when every difference is at most `PARITY_TOLERANCE` and every agreement is 1. A pair passes
when its check passes and its served accuracy is at most `ACCURACY_TOLERANCE` below `training_accuracy`, the
test accuracy the training run recorded for that site. Parity alone cannot catch a part prepared differently
from training in both chains (an input scaled the wrong way agrees with itself); the accuracy check can.
Design: docs/inference/02-artifacts-and-importer.md.
"""

from pydantic import Field, PositiveInt

from serving.contract.base import FrozenModel

PARITY_TOLERANCE = 1e-3
ACCURACY_TOLERANCE = 0.01


class ParityCheck(FrozenModel):
    samples: PositiveInt
    max_abs_diff: dict[str, float]
    label_agreement: dict[str, float] = Field(default_factory=dict)
    accuracy: dict[str, float] = Field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return all(difference <= PARITY_TOLERANCE for difference in self.max_abs_diff.values()) and all(
            agreement == 1.0 for agreement in self.label_agreement.values()
        )


class PairCheck(FrozenModel):
    head_name: str
    tail_name: str
    check: ParityCheck
    training_accuracy: float = Field(ge=0.0, le=1.0)

    @property
    def accurate(self) -> bool:
        return bool(self.check.accuracy) and all(
            value >= self.training_accuracy - ACCURACY_TOLERANCE for value in self.check.accuracy.values()
        )

    @property
    def passed(self) -> bool:
        return self.check.passed and self.accurate


class BackboneParityReport(FrozenModel):
    backbone_sha256: str
    check: ParityCheck

    @property
    def passed(self) -> bool:
        return self.check.passed


class PlugParityReport(FrozenModel):
    site_id: str
    backbone_sha256: str
    head_sha256s: dict[str, str]
    tail_sha256s: dict[str, str]
    pairs: tuple[PairCheck, ...]

    @property
    def passed(self) -> bool:
        return bool(self.pairs) and all(pair.passed for pair in self.pairs)
