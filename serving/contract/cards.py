"""Cards describing a model, its cut contract, its Backbone, its Heads and Tails, and a release.

Every part card names its file's format and SHA-256. The Backbone card also records the SHA-256 of the
checkpoint it was made from, which hospitals must use for their parity check, and `max_batch`, the most
requests its file can run at once (1 means the file is fixed at one). A site can have several
Heads (one per input type) and several Tails (one per task), told apart by `name`. A Tail's `labels`
name the values along the last dim of an output; outputs such as scores or embeddings have none.
"""

from enum import StrEnum
from typing import Annotated, Self

from pydantic import AwareDatetime, Field, PositiveInt, field_validator, model_validator

from serving.contract.base import FrozenModel
from serving.contract.formats import FileFormat
from serving.contract.tensors import DType, TensorSpecs


class Criticality(StrEnum):
    CRITICAL = "critical"
    ROUTINE = "routine"


class ModelCard(FrozenModel):
    model_name: str
    criticality: Criticality


class CutContract(FrozenModel):
    inputs: TensorSpecs
    outputs: TensorSpecs

    @field_validator("inputs", "outputs")
    @classmethod
    def validate_float32(cls, specs: TensorSpecs) -> TensorSpecs:
        if any(spec.dtype != DType.FLOAT32 for spec in specs):
            raise ValueError("cut tensors must be float32")
        return specs


class BackboneCard(FrozenModel):
    model_name: str
    contract_id: str
    file_format: FileFormat
    file_sha256: str
    checkpoint_sha256: str
    max_batch: PositiveInt = 1


class HeadCard(FrozenModel):
    name: Annotated[str, Field(min_length=1)]
    site_id: str
    backbone_sha256: str
    contract_id: str
    inputs: TensorSpecs
    file_format: FileFormat
    file_sha256: str


class TailCard(FrozenModel):
    name: Annotated[str, Field(min_length=1)]
    site_id: str
    backbone_sha256: str
    contract_id: str
    outputs: TensorSpecs
    labels: dict[str, tuple[str, ...]] = Field(default_factory=dict)
    file_format: FileFormat
    file_sha256: str

    @model_validator(mode="after")
    def validate_labels(self) -> Self:
        sizes = {spec.name: spec.shape[-1] for spec in self.outputs}
        for output, labels in self.labels.items():
            if output not in sizes:
                raise ValueError(f"labels given for unknown output {output!r}")
            if len(labels) != sizes[output]:
                raise ValueError(f"output {output!r} has {sizes[output]} values, got {len(labels)} labels")
        return self


class ReleaseManifest(FrozenModel):
    release_id: str
    model: ModelCard
    contract: CutContract
    backbone: BackboneCard
    heads: tuple[HeadCard, ...]
    tails: tuple[TailCard, ...]
    created_at: AwareDatetime
