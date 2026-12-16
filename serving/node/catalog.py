"""What a node serves: the serving manifest, read as "which releases may this site use right now".

A site's ceiling (the highest class it may ask for, routine unless the manifest says otherwise) and weight
(its fair-share weight, 1 unless stated) also come from the manifest. A model's latest release is always served. Its previous release is served only until `previous_until`,
the handover window. Both are asked for by release id; a site may use a release only if its id is in the
release's site list.
"""

import threading
import time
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
from serving.gateway.manifest import ManifestLoadError, ManifestSource

MAX_MESSAGE_BYTES = 8 * 1024 * 1024
PROTOBUF_HEADROOM = 4096


@dataclass(frozen=True)
class Offer:
    model_name: str
    criticality: Criticality
    release: ServedRelease
    latest: bool
    expires_at: datetime | None = None


class Catalog:
    def __init__(
        self,
        manifest: ServingManifest | None = None,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
        source: ManifestSource | None = None,
        poll_seconds: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if manifest is None and source is None:
            raise ValueError("a serving manifest or manifest source is required")
        if poll_seconds <= 0:
            raise ValueError("manifest poll interval must be positive")
        self._manifest = manifest if manifest is not None else source.load()
        self.now = now
        self.source = source
        self.poll_seconds = poll_seconds
        self.clock = clock
        self.last_poll = clock()
        self.refresh_lock = threading.Lock()
        self._offers, self._by_release = self._index(self._manifest)

    @property
    def manifest(self) -> ServingManifest:
        return self._manifest

    @manifest.setter
    def manifest(self, value: ServingManifest) -> None:
        offers, by_release = self._index(value)
        self._manifest = value
        self._offers, self._by_release = offers, by_release

    @staticmethod
    def _index(manifest: ServingManifest) -> tuple[tuple[Offer, ...], dict[str, Offer]]:
        offers = []
        for model in manifest.models:
            offers.append(Offer(model.model_name, model.criticality, model.latest, latest=True))
            if model.previous is not None:
                offers.append(
                    Offer(model.model_name, model.criticality, model.previous, latest=False, expires_at=model.previous_until)
                )
        for offer in offers:
            request_bytes = sum(spec.nbytes for spec in offer.release.contract.inputs) + PROTOBUF_HEADROOM
            if request_bytes > MAX_MESSAGE_BYTES:
                raise ValueError(f"release {offer.release.release_id} exceeds the node receive limit")
        found = tuple(offers)
        return found, {offer.release.release_id: offer for offer in found}

    def refresh(self) -> None:
        if self.source is None or self.clock() - self.last_poll < self.poll_seconds:
            return
        with self.refresh_lock:
            moment = self.clock()
            if moment - self.last_poll < self.poll_seconds:
                return
            self.last_poll = moment
            try:
                manifest = self.source.load()
            except ManifestLoadError:
                return
            try:
                offers, by_release = self._index(manifest)
            except ValueError:
                return
            self.manifest = manifest
            self._offers, self._by_release = offers, by_release

    def offers(self) -> list[Offer]:
        self.refresh()
        moment = self.now()
        return [
            offer
            for offer in self._offers
            if offer.latest or (offer.expires_at is not None and moment < offer.expires_at)
        ]

    def find(self, release_id: str) -> Offer | None:
        self.refresh()
        offer = self._by_release.get(release_id)
        if offer is None or offer.latest:
            return offer
        if offer.expires_at is None or self.now() >= offer.expires_at:
            return None
        return offer

    def ceiling(self, site_id: str) -> RequestClass:
        self.refresh()
        rule = self.rule(site_id)
        return rule.ceiling if rule else RequestClass.ROUTINE

    def weight(self, site_id: str) -> int:
        self.refresh()
        rule = self.rule(site_id)
        return rule.weight if rule else 1

    def rule(self, site_id: str):
        self.refresh()
        return next((rule for rule in self.manifest.sites if rule.site_id == site_id), None)

    def offers_for(self, site_id: str) -> list[Offer]:
        return [offer for offer in self.offers() if site_id in offer.release.site_ids]


def model_named(manifest: ServingManifest, name: str) -> ServedModel | None:
    return next((model for model in manifest.models if model.model_name == name), None)
