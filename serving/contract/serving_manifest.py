"""What the gateway serves: per model, the latest release and, during a handover, the previous one."""

from typing import Self

from pydantic import AwareDatetime, HttpUrl, PositiveInt, model_validator

from serving.contract.base import FrozenModel
from serving.contract.cards import Criticality, CutContract


class ServedRelease(FrozenModel):
    release_id: str
    contract: CutContract
    site_ids: tuple[str, ...]
    worker_url: HttpUrl


class ServedModel(FrozenModel):
    model_name: str
    criticality: Criticality
    latest: ServedRelease
    previous: ServedRelease | None = None
    previous_until: AwareDatetime | None = None

    @model_validator(mode="after")
    def validate_previous(self) -> Self:
        if (self.previous is None) != (self.previous_until is None):
            raise ValueError("previous and previous_until must be set together")
        return self


class ServingManifest(FrozenModel):
    version: PositiveInt
    models: tuple[ServedModel, ...]

    @model_validator(mode="after")
    def validate_unique(self) -> Self:
        names = [model.model_name for model in self.models]
        release_ids = [
            release.release_id for model in self.models for release in (model.latest, model.previous) if release
        ]
        if len(set(names)) != len(names):
            raise ValueError("model names must be unique")
        if len(set(release_ids)) != len(release_ids):
            raise ValueError("release ids must be unique")
        return self
