"""Agent messages: a JSON header and optional raw bytes, framed as `len(header) | header | body`.

Nothing is pickled. The header carries plain records (assignments, artifact evidence, owner results,
settlements); the body carries an artifact object or an update payload unchanged, so its SHA-256 is the
one the sender computed.
"""

import json
import struct
from dataclasses import asdict
from typing import Any

from coordinator.control.records import ArtifactManifest
from coordinator.engine.manifest import Assignment
from coordinator.session.hospital import OwnerResult
from split_learning.training import Summary

HEADER = struct.Struct(">I")
MAX_HEADER_BYTES = 1 << 20


class WireError(ValueError):
    """A frame or record that does not decode."""


def frame(header: dict[str, Any], body: bytes = b"") -> bytes:
    encoded = json.dumps(header, sort_keys=True, separators=(",", ":")).encode()
    if len(encoded) > MAX_HEADER_BYTES:
        raise WireError(f"header of {len(encoded)} bytes exceeds {MAX_HEADER_BYTES}")
    return HEADER.pack(len(encoded)) + encoded + body


def unframe(data: bytes) -> tuple[dict[str, Any], bytes]:
    if len(data) < HEADER.size:
        raise WireError("frame shorter than its length prefix")
    (size,) = HEADER.unpack_from(data)
    if size > MAX_HEADER_BYTES or HEADER.size + size > len(data):
        raise WireError(f"header length {size} does not fit the frame")
    try:
        header = json.loads(data[HEADER.size : HEADER.size + size])
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise WireError(f"header is not JSON: {error}") from error
    if not isinstance(header, dict):
        raise WireError("header must be a JSON object")
    return header, data[HEADER.size + size :]


def assignment_of(record: dict[str, Any]) -> Assignment:
    try:
        return Assignment.from_dict(record)
    except (KeyError, TypeError, ValueError) as error:
        raise WireError(f"not an assignment: {error}") from error


def manifest_record(manifest: ArtifactManifest) -> dict[str, Any]:
    return asdict(manifest)


def manifest_of(record: dict[str, Any]) -> ArtifactManifest:
    try:
        return ArtifactManifest(str(record["digest"]), str(record["uri"]), tuple(str(r) for r in record["regions"]))
    except (KeyError, TypeError) as error:
        raise WireError(f"not artifact evidence: {error}") from error


def result_record(result: OwnerResult) -> dict[str, Any]:
    return {"assignment": result.assignment.to_dict(), "private_digest": result.private_digest, "summary": asdict(result.summary)}


def result_of(record: dict[str, Any]) -> OwnerResult:
    try:
        return OwnerResult(assignment_of(record["assignment"]), str(record["private_digest"]), Summary(**record["summary"]))
    except (KeyError, TypeError) as error:
        raise WireError(f"not an owner result: {error}") from error
