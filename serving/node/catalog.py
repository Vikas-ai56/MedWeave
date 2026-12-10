"""What a node serves: the serving manifest, read as "which releases may this site use right now".

A site's ceiling (the highest class it may ask for, routine unless the manifest says otherwise) and weight
(its fair-share weight, 1 unless stated) also come from the manifest. A model's latest release is always served. Its previous release is served only until `previous_until`,
the handover window. Both are asked for by release id; a site may use a release only if its id is in the
release's site list.
"""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime

from serving.contract import (
    Criticality,
    RequestClass,
    ServedModel,
    ServedRelease,
    ServingManifest,
)


@dataclass(frozen=True)
class Offer:
    model_name: str
    criticality: Criticality
    release: ServedRelease
    latest: bool


class Catalog:
    def __init__(self, manifest: ServingManifest, now: Callable[[], datetime] = lambda: datetime.now(UTC)) -> None:
        self.manifest = manifest
        self.now = now

    def offers(self) -> list[Offer]:
        moment = self.now()
        offers = []
        for model in self.manifest.models:
            offers.append(Offer(model.model_name, model.criticality, model.latest, latest=True))
            if model.previous is not None and model.previous_until is not None and moment < model.previous_until:
                offers.append(Offer(model.model_name, model.criticality, model.previous, latest=False))
        return offers

    def find(self, release_id: str) -> Offer | None:
        return next((offer for offer in self.offers() if offer.release.release_id == release_id), None)

    def ceiling(self, site_id: str) -> RequestClass:
        rule = self.rule(site_id)
        return rule.ceiling if rule else RequestClass.ROUTINE

    def weight(self, site_id: str) -> int:
        rule = self.rule(site_id)
        return rule.weight if rule else 1

    def rule(self, site_id: str):
        return next((rule for rule in self.manifest.sites if rule.site_id == site_id), None)

    def offers_for(self, site_id: str) -> list[Offer]:
        return [offer for offer in self.offers() if site_id in offer.release.site_ids]


def model_named(manifest: ServingManifest, name: str) -> ServedModel | None:
    return next((model for model in manifest.models if model.model_name == name), None)
