"""Canonical JSON for control records stored outside the process (etcd values).

`encode` is deterministic (sorted keys, no spaces), so equal records give equal bytes and an etcd
`VALUE` comparison is exact. Each `decode_*` rebuilds the same dataclasses the in-memory store holds,
tuples included, so records compare equal across backends.
"""

import json
from dataclasses import asdict
from typing import Any

from coordinator.control.fence import Fence
from coordinator.control.records import (
    AdmittedContribution,
    ArtifactManifest,
    AttemptRef,
    AttemptState,
    AttemptStatus,
    Collection,
    CollectionStatus,
    VersionRecord,
    WindowRecord,
)
from coordinator.engine.manifest import Assignment, Contribution, RunManifest


def encode(data: Any) -> bytes:
    return json.dumps(data, sort_keys=True, separators=(",", ":")).encode()


def decode(raw: bytes) -> Any:
    return json.loads(raw)


def leader_value(fence: Fence) -> bytes:
    """The leader record's value. Its election revision is the key's creation revision, not stored."""
    return encode({"holder_id": fence.holder_id, "generation": fence.generation, "epoch": fence.epoch})


def decode_leader(raw: bytes, create_revision: int) -> Fence:
    data = decode(raw)
    return Fence(data["holder_id"], data["generation"], data["epoch"], create_revision)


def encode_manifest(manifest: RunManifest) -> bytes:
    return encode(manifest.to_dict())


def decode_manifest(raw: bytes) -> RunManifest:
    return RunManifest.from_dict(decode(raw))


def _artifact(data: dict) -> ArtifactManifest:
    return ArtifactManifest(data["digest"], data["uri"], tuple(data["regions"]))


def encode_version(record: VersionRecord) -> bytes:
    return encode(asdict(record))


def decode_version(raw: bytes) -> VersionRecord:
    data = decode(raw)
    return VersionRecord(
        run_id=data["run_id"],
        version=data["version"],
        parent=data["parent"],
        artifact=_artifact(data["artifact"]),
        publication_id=data["publication_id"],
        accepted=tuple(AttemptRef(**ref) for ref in data["accepted"]),
        consumed=tuple(data["consumed"]),
        cursors=tuple((owner, cursor) for owner, cursor in data["cursors"]),
        published_by=None if data["published_by"] is None else tuple(data["published_by"]),
    )


def encode_attempt(state: AttemptState) -> bytes:
    return encode({**asdict(state), "assignment": state.assignment.to_dict()})


def decode_attempt(raw: bytes) -> AttemptState:
    data = decode(raw)
    return AttemptState(
        Assignment.from_dict(data["assignment"]), AttemptStatus(data["status"]), data["contribution_digest"], data["committed_in"]
    )


def encode_collection(collection: Collection) -> bytes:
    return encode(asdict(collection))


def decode_collection(raw: bytes) -> Collection:
    data = decode(raw)
    return Collection(data["digest"], CollectionStatus(data["status"]), data["collections"])


def encode_admitted(admitted: AdmittedContribution) -> bytes:
    return encode({"contribution": admitted.contribution.to_dict(), "evidence": asdict(admitted.evidence)})


def decode_admitted(raw: bytes) -> AdmittedContribution:
    data = decode(raw)
    return AdmittedContribution(Contribution.from_dict(data["contribution"]), _artifact(data["evidence"]))


def encode_window(window: WindowRecord) -> bytes:
    return encode(asdict(window))


def decode_window(raw: bytes) -> WindowRecord:
    data = decode(raw)
    return WindowRecord(
        run_id=data["run_id"],
        parent_version=data["parent_version"],
        eligible=tuple((owner, cid) for owner, cid in data["eligible"]),
        work_budget=data["work_budget"],
        floor=data["floor"],
        deadline_seconds=data["deadline_seconds"],
        closure=data["closure"],
        frozen=tuple(data["frozen"]),
    )
