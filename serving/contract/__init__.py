"""Serving types (pydantic) and content ids."""

from pydantic import ValidationError

from serving.contract.cards import (
    BackboneCard,
    Criticality,
    CutContract,
    HeadCard,
    ModelCard,
    ReleaseManifest,
    TailCard,
)
from serving.contract.classes import RANK, RequestClass, lowest, model_ceiling
from serving.contract.formats import FileFormat, part_file_name
from serving.contract.ids import contract_id, release_id
from serving.contract.parity import (
    ACCURACY_TOLERANCE,
    PARITY_TOLERANCE,
    BackboneParityReport,
    PairCheck,
    ParityCheck,
    PlugParityReport,
)
from serving.contract.serving_manifest import (
    ServedModel,
    ServedRelease,
    ServingManifest,
    SiteRule,
)
from serving.contract.tensors import DType, TensorSpec, TensorSpecs

__all__ = [
    "ACCURACY_TOLERANCE",
    "PARITY_TOLERANCE",
    "RANK",
    "BackboneCard",
    "BackboneParityReport",
    "Criticality",
    "CutContract",
    "DType",
    "FileFormat",
    "HeadCard",
    "ModelCard",
    "PairCheck",
    "ParityCheck",
    "PlugParityReport",
    "ReleaseManifest",
    "RequestClass",
    "ServedModel",
    "ServedRelease",
    "ServingManifest",
    "SiteRule",
    "TailCard",
    "TensorSpec",
    "TensorSpecs",
    "ValidationError",
    "contract_id",
    "lowest",
    "model_ceiling",
    "part_file_name",
    "release_id",
]
