"""Content-addressed shared artifacts, replicated to and verified in three hospital regions (C4).

Only shared artifacts pass through here: a published Backbone (`backbone`) or a provider's shared
update (`contribution`). Private Head, Tail and optimizer checkpoints stay at their home hospital
(`coordinator.engine.staging`) and are refused. The witness holds metadata only and is never a
destination: every destination must be an eligible hospital.

`replicate(kind, data)`:

1. computes SHA-256 from the bytes; the object key is `runs/<run>/objects/sha256/<digest>` and the
   manifest key `runs/<run>/manifests/sha256/<digest>.json` (canonical JSON, identical everywhere);
2. in each destination, creates the object and then the manifest only if absent, reads both back and
   verifies them: the object's SHA-256 must equal the digest and the manifest bytes must be exact. An
   existing object (a retry, or a concurrent creator) is verified the same way and never overwritten;
3. returns a `Replication` with one outcome per destination. `evidence()` gives the control store's
   `ArtifactManifest` only when at least three distinct hospital regions verified, and raises
   `NotDurable` otherwise. Regions in the evidence are the configured destinations that verified.

Objects are namespaced by run, so a run's garbage collection only concerns its own references.
"""

import hashlib
import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from coordinator.artifacts.regions import RegionStore
from coordinator.control.records import MIN_ARTIFACT_REGIONS, ArtifactManifest

SHARED_KINDS = frozenset({"backbone", "contribution"})
MANIFEST_FORMAT = 1


class ArtifactError(Exception):
    """The artifact store is misconfigured or was asked to store something it must not."""


class NotDurable(ArtifactError):
    def __init__(self, replication: "Replication") -> None:
        failed = {copy.hospital: copy.error for copy in replication.copies if not copy.verified}
        super().__init__(f"{replication.digest}: verified in {list(replication.verified_regions)}, failed {failed}")
        self.replication = replication


@dataclass(frozen=True)
class Copy:
    hospital: str
    location: str
    object: str = ""  # "created" or "existing"
    manifest: str = ""
    verified: bool = False
    error: str = ""


@dataclass(frozen=True)
class Replication:
    kind: str
    digest: str
    uri: str
    copies: tuple[Copy, ...]

    @property
    def verified_regions(self) -> tuple[str, ...]:
        return tuple(copy.hospital for copy in self.copies if copy.verified)

    @property
    def durable(self) -> bool:
        return len(set(self.verified_regions)) >= MIN_ARTIFACT_REGIONS

    def evidence(self) -> ArtifactManifest:
        if not self.durable:
            raise NotDurable(self)
        return ArtifactManifest(self.digest, self.uri, self.verified_regions)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class ArtifactStore:
    def __init__(self, run_id: str, destinations: Sequence[RegionStore], eligible: Iterable[str]) -> None:
        eligible = frozenset(eligible)
        if not run_id or "/" in run_id:
            raise ArtifactError(f"run id {run_id!r} must be non-empty without '/'")
        hospitals = [d.hospital for d in destinations]
        locations = [d.location() for d in destinations]
        if strangers := sorted(set(hospitals) - eligible):
            raise ArtifactError(f"destinations must be eligible hospital regions, not {strangers}")
        if len(set(hospitals)) != len(hospitals):
            raise ArtifactError(f"a hospital region is configured twice: {hospitals}")
        if len(set(locations)) != len(locations):
            raise ArtifactError(f"two destinations share one physical location: {locations}")
        if len(destinations) < MIN_ARTIFACT_REGIONS:
            raise ArtifactError(f"needs at least {MIN_ARTIFACT_REGIONS} hospital regions, got {hospitals}")
        self.run_id, self.destinations, self.locations = run_id, list(destinations), dict(zip(hospitals, locations, strict=True))

    @property
    def prefix(self) -> str:
        return f"runs/{self.run_id}/"

    def object_key(self, digest: str) -> str:
        return f"{self.prefix}objects/sha256/{digest}"

    def manifest_key(self, digest: str) -> str:
        return f"{self.prefix}manifests/sha256/{digest}.json"

    def manifest_bytes(self, kind: str, digest: str, size: int) -> bytes:
        record = {"format": MANIFEST_FORMAT, "run_id": self.run_id, "kind": kind, "sha256": digest, "size": size, "object": self.object_key(digest)}
        return json.dumps(record, sort_keys=True, separators=(",", ":")).encode()

    def replicate(self, kind: str, data: bytes) -> Replication:
        if kind not in SHARED_KINDS:
            raise ArtifactError(f"{kind!r} is not a shared artifact; private checkpoints stay at their home hospital")
        digest = sha256(data)
        manifest = self.manifest_bytes(kind, digest, len(data))
        copies = tuple(self._replicate_one(destination, digest, data, manifest) for destination in self.destinations)
        return Replication(kind, digest, self.manifest_key(digest), copies)

    def _replicate_one(self, destination: RegionStore, digest: str, data: bytes, manifest: bytes) -> Copy:
        copy = Copy(destination.hospital, self.locations[destination.hospital])
        try:
            created = destination.put_if_absent(self.object_key(digest), data)
            copy = Copy(copy.hospital, copy.location, "created" if created else "existing")
            if problem := self._object_problem(destination, digest):
                return Copy(copy.hospital, copy.location, copy.object, error=problem)
            created = destination.put_if_absent(self.manifest_key(digest), manifest)
            copy = Copy(copy.hospital, copy.location, copy.object, "created" if created else "existing")
            if destination.get(self.manifest_key(digest)) != manifest:
                return Copy(copy.hospital, copy.location, copy.object, copy.manifest, error="stored manifest differs")
            return Copy(copy.hospital, copy.location, copy.object, copy.manifest, verified=True)
        except Exception as error:  # noqa: BLE001 - an unavailable destination is an outcome, not a crash
            return Copy(copy.hospital, copy.location, copy.object, copy.manifest, error=f"{type(error).__name__}: {error}")

    def _object_problem(self, destination: RegionStore, digest: str) -> str | None:
        stored = destination.get(self.object_key(digest))
        if stored is None:
            return "object missing after create"
        if sha256(stored) != digest:
            return "stored bytes do not match the digest"
        return None

    def read(self, digest: str) -> bytes:
        """The artifact's bytes from the first destination whose copy hashes to `digest`."""
        problems = {}
        for destination in self.destinations:
            try:
                data = destination.get(self.object_key(digest))
            except Exception as error:  # noqa: BLE001 - try the next region
                problems[destination.hospital] = f"{type(error).__name__}: {error}"
                continue
            if data is not None and sha256(data) == digest:
                return data
            problems[destination.hospital] = "missing" if data is None else "stored bytes do not match the digest"
        raise ArtifactError(f"no verified copy of {digest}: {problems}")

    def verify(self, digest: str) -> Replication:
        """Read-only check of every destination's copy: the object hashes to `digest` and the manifest names it."""
        copies = []
        kind = ""
        for destination in self.destinations:
            location = self.locations[destination.hospital]
            try:
                raw = destination.get(self.manifest_key(digest))
                manifest = json.loads(raw) if raw else None
                problem = "manifest missing" if manifest is None else self._object_problem(destination, digest)
                if manifest is not None and problem is None and raw != self.manifest_bytes(manifest["kind"], digest, manifest["size"]):
                    problem = "stored manifest differs"
                kind = kind or (manifest or {}).get("kind", "")
                copies.append(Copy(destination.hospital, location, "existing", "existing", problem is None, problem or ""))
            except Exception as error:  # noqa: BLE001 - as above
                copies.append(Copy(destination.hospital, location, error=f"{type(error).__name__}: {error}"))
        return Replication(kind, digest, self.manifest_key(digest), tuple(copies))

    def digests(self) -> tuple[dict[str, float], dict[str, str]]:
        """Every digest with an object or manifest in a destination, with its newest modification time,
        and the hospitals whose listing failed (their copies are unseen, not absent)."""
        newest: dict[str, float] = {}
        unlisted: dict[str, str] = {}
        for destination in self.destinations:
            try:
                listed = destination.list(self.prefix)
            except Exception as error:  # noqa: BLE001 - reported; condemnation, not the listing, keeps cleanup safe
                unlisted[destination.hospital] = f"{type(error).__name__}: {error}"
                continue
            for info in listed:
                name = info.key.rsplit("/", 1)[-1].removesuffix(".json")
                if "/sha256/" in info.key:
                    newest[name] = max(newest.get(name, 0.0), info.modified)
        return newest, unlisted

    def delete(self, digest: str) -> dict[str, str]:
        """Delete the object and manifest everywhere; returns per-hospital errors (empty when all succeeded)."""
        errors = {}
        for destination in self.destinations:
            try:
                destination.delete(self.manifest_key(digest))
                destination.delete(self.object_key(digest))
            except Exception as error:  # noqa: BLE001 - reported to the caller, retried by the next cleanup
                errors[destination.hospital] = f"{type(error).__name__}: {error}"
        return errors
