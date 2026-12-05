"""Parity report: how closely a site's ONNX chain matches torch. Written by `import-plugs`, read by `assemble`.

One check per Head–Tail pair at the site. `max_abs_diff` is keyed `head/<tensor>`, `backbone/<tensor>` and
`tail/<tensor>`. `label_agreement` holds, per labelled Tail output, the share of samples whose top label
matches torch. A report passes when every difference is at most `PARITY_TOLERANCE` and every agreement is 1.
"""

from pydantic import PositiveInt

from serving.contract.base import FrozenModel

PARITY_TOLERANCE = 1e-3


class ParityCheck(FrozenModel):
    head_name: str
    tail_name: str
    samples: PositiveInt
    max_abs_diff: dict[str, float]
    label_agreement: dict[str, float]


class ParityReport(FrozenModel):
    site_id: str
    backbone_sha256: str
    head_sha256s: dict[str, str]
    tail_sha256s: dict[str, str]
    checks: tuple[ParityCheck, ...]

    @property
    def passed(self) -> bool:
        return bool(self.checks) and all(
            all(difference <= PARITY_TOLERANCE for difference in check.max_abs_diff.values())
            and all(agreement == 1.0 for agreement in check.label_agreement.values())
            for check in self.checks
        )
