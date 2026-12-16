"""What a node serves: the serving manifest, read as "which releases may this site use right now".

A site's ceiling (the highest class it may ask for, routine unless the manifest says otherwise) and weight
(its fair-share weight, 1 unless stated) also come from the manifest, and so does the deny list of PCs. A
model's latest release is always served. Its previous release is served only until `previous_until`, the
handover window. Both are asked for by release id; a site may use a release only if its id is in the
release's site list. The registry follower (`registry.py`) swaps `manifest` for a newer version while the node
runs; every method reads it once, so one call never mixes two versions.
"""

from collections.abc import Callable
from datetime import UTC, datetime

from serving.contract import (
    Criticality,
    RequestClass,
    ServedModel,
    ServedRelease,
    ServingManifest,
    SiteRule,
)
from serving.contract.base import FrozenModel


class Offer(FrozenModel):
    model_name: str
    criticality: Criticality
    release: ServedRelease
    latest: bool


class Catalog:
    def __init__(self, manifest: ServingManifest, now: Callable[[], datetime] = lambda: datetime.now(UTC)) -> None:
        self.manifest = manifest
        self.now = now

    def offers(self) -> list[Offer]:
        manifest, moment = self.manifest, self.now()
        offers = []
        for model in manifest.models:
            offers.append(Offer(model_name=model.model_name, criticality=model.criticality, release=model.latest, latest=True))
            if model.previous is not None and model.previous_until is not None and moment < model.previous_until:
                offers.append(
                    Offer(model_name=model.model_name, criticality=model.criticality, release=model.previous, latest=False)
                )
        return offers

    def find(self, release_id: str) -> Offer | None:
        return next((offer for offer in self.offers() if offer.release.release_id == release_id), None)

    def ceiling(self, site_id: str) -> RequestClass:
        rule = self.rule(site_id)
        return rule.ceiling if rule else RequestClass.ROUTINE

    def weight(self, site_id: str) -> int:
        rule = self.rule(site_id)
        return rule.weight if rule else 1

    def rule(self, site_id: str) -> SiteRule | None:
        return next((rule for rule in self.manifest.sites if rule.site_id == site_id), None)

    def denied(self, device_id: str) -> bool:
        return device_id in self.manifest.denied_devices

    def offers_for(self, site_id: str) -> list[Offer]:
        return [offer for offer in self.offers() if site_id in offer.release.site_ids]


def model_named(manifest: ServingManifest, name: str) -> ServedModel | None:
    return next((model for model in manifest.models if model.model_name == name), None)
