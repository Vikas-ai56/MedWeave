"""Byte encodings of the two shared artifacts a session replicates through C4.

- A published Backbone: run, version and weights. The provider of the next turn reads it back by the
  digest the head record names and checks run and version before loading it.
- A provider's shared update: the contribution id it answers, its base version, batch count and
  weights. Naming the contribution keeps the updates of two attempts distinct even when their
  weights are equal.

`torch.save` of the same values gives the same bytes, so equal state gives equal digests.
"""

import io
from collections.abc import Mapping
from typing import Any

import torch
from torch import Tensor

from split_learning.compute_peer import BackboneUpdate

PAYLOAD_FORMAT = 1


class PayloadError(ValueError):
    """Artifact bytes are not the payload the reader expects."""


def backbone_bytes(run_id: str, version: int, state_dict: Mapping[str, Tensor]) -> bytes:
    return _encode({"kind": "backbone", "run_id": run_id, "version": version, "state_dict": dict(state_dict)})


def read_backbone(data: bytes, run_id: str, version: int) -> dict[str, Tensor]:
    payload = _decode(data, "backbone")
    if (payload["run_id"], payload["version"]) != (run_id, version):
        raise PayloadError(f"artifact holds {payload['run_id']} v{payload['version']}, expected {run_id} v{version}")
    return payload["state_dict"]


def update_bytes(contribution_id: str, update: BackboneUpdate) -> bytes:
    return _encode({
        "kind": "update", "contribution_id": contribution_id, "base_version": update.base_version,
        "num_batches": update.num_batches, "state_dict": dict(update.state_dict),
    })  # fmt: skip


def read_update(data: bytes, contribution_id: str) -> BackboneUpdate:
    payload = _decode(data, "update")
    if payload["contribution_id"] != contribution_id:
        raise PayloadError(f"update answers {payload['contribution_id']}, not {contribution_id}")
    return BackboneUpdate(payload["base_version"], payload["state_dict"], payload["num_batches"])


def _encode(payload: dict[str, Any]) -> bytes:
    buffer = io.BytesIO()
    torch.save({"format": PAYLOAD_FORMAT, **payload}, buffer)
    return buffer.getvalue()


def _decode(data: bytes, kind: str) -> dict[str, Any]:
    try:
        payload = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    except Exception as error:
        raise PayloadError(f"cannot read the artifact: {error}") from error
    if not isinstance(payload, dict) or payload.get("format") != PAYLOAD_FORMAT or payload.get("kind") != kind:
        raise PayloadError(f"artifact is not a format-{PAYLOAD_FORMAT} {kind} payload")
    return payload
