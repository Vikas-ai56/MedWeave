"""The serving manifest, the release registry every node follows: per model, the latest release and, during
a handover, the previous one; per hospital, the highest request class it may ask for and its weight in the
fair share; and the deny list, the device ids (SHA-256 of a PC's certificate) that may not call any node.
`version` only grows: a node takes a manifest only if its version is higher than the one it has, so
withdrawing a release or blocking a PC is a new version, never an older file. Design:
docs/inference/06-release-lifecycle.md."""

from typing import Annotated, Self

from pydantic import (
    AwareDatetime,
    HttpUrl,
    PositiveInt,
    StringConstraints,
    model_validator,
)

from serving.contract.base import FrozenModel
from serving.contract.cards import Criticality, CutContract
from serving.contract.classes import RequestClass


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


class SiteRule(FrozenModel):
    site_id: str
    ceiling: RequestClass = RequestClass.ROUTINE
    weight: PositiveInt = 1


DeviceId = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]


class ServingManifest(FrozenModel):
    version: PositiveInt
    models: tuple[ServedModel, ...]
    sites: tuple[SiteRule, ...] = ()
    denied_devices: frozenset[DeviceId] = frozenset()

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
        site_ids = [rule.site_id for rule in self.sites]
        if len(set(site_ids)) != len(site_ids):
            raise ValueError("site rules must be unique per site")
        return self
