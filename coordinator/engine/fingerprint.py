"""A deterministic hash of training state, to tell whether two runs ended in exactly the same place.

`fingerprint(value)` hashes a nested structure of mappings, sequences, tensors and
plain scalars. The encoding is canonical:

- Every value is written with a type tag and, where it has a length, the length,
  so different structures cannot produce the same byte stream.
- Mapping keys are sorted (by their encoded bytes), because state dicts are
  loaded by name and their key order does not affect training.
- Sequence order is kept, because it does: an optimizer's `params` list decides
  which moment estimates belong to which parameter.
- A tensor contributes its dtype, shape and raw element bytes from a contiguous
  CPU copy. Device, strides and `requires_grad` are not training state.
- Floats are hashed by their exact IEEE-754 bits; `0` and `0.0` differ, as do
  `0.0` and `-0.0`.
- Anything else raises `TypeError` instead of being hashed by `repr`.

Two fingerprints are comparable on the same torch version and byte order: torch
adds optimizer settings between versions, and the encoding is little-endian.

`TrainingFingerprint` combines named parts (the Backbone, each institution, a
compute peer) into one digest and keeps the per-part digests, so a mismatch says
which part diverged.
"""

import hashlib
import struct
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import torch
from torch import Tensor

from split_learning.checkpoint import institution_state as _institution_state
from split_learning.checkpoint import read_backbone_checkpoint, read_checkpoint
from split_learning.compute_peer import ComputePeer
from split_learning.institution import Institution

SCHEME = b"medweave-fingerprint-v1"
INSTITUTION_KEYS = ("institution_id", "optimizer", "head", "tail", "head_optimizer", "tail_optimizer")


class _Sink(Protocol):
    def update(self, data: bytes, /) -> None: ...


def fingerprint(value: object) -> str:
    """SHA-256 hex digest of `value` in the canonical encoding."""
    digest = hashlib.sha256(SCHEME)
    _feed(digest, value)
    return digest.hexdigest()


@dataclass(frozen=True)
class TrainingFingerprint:
    digest: str
    parts: dict[str, str]

    def differing_parts(self, other: "TrainingFingerprint") -> list[str]:
        """Names whose digests differ, including parts only one side has."""
        names = self.parts.keys() | other.parts.keys()
        return sorted(name for name in names if self.parts.get(name) != other.parts.get(name))


def training_fingerprint(parts: Mapping[str, object]) -> TrainingFingerprint:
    """Fingerprint each named part, then the mapping of part names to their digests."""
    digests = {name: fingerprint(state) for name, state in parts.items()}
    return TrainingFingerprint(fingerprint(digests), digests)


def institution_state(institution: Institution) -> dict[str, Any]:
    """Head, Tail, both optimizers and the optimizer type: what the institution checkpoint holds."""
    return _institution_state(institution)


def institution_checkpoint_state(path: str | Path) -> dict[str, Any]:
    """The same structure as `institution_state`, read from a saved institution checkpoint."""
    checkpoint = read_checkpoint(path, INSTITUTION_KEYS)
    return {key: checkpoint[key] for key in INSTITUTION_KEYS}


def backbone_checkpoint_state(path: str | Path) -> dict[str, Tensor]:
    """The Backbone weights of a coordinator checkpoint; the version label is not state."""
    state_dict, _ = read_backbone_checkpoint(path)
    return state_dict


def compute_peer_state(peer: ComputePeer) -> dict[str, Any]:
    """The Backbone with its optimizer, for comparing a compute peer mid-turn."""
    return {
        "optimizer": type(peer.optimizer).__name__,
        "backbone": peer.backbone.state_dict(),
        "backbone_optimizer": peer.optimizer.state_dict(),
    }


def _feed(digest: _Sink, value: object) -> None:
    if value is None:
        digest.update(b"N")
    elif isinstance(value, bool):
        digest.update(b"T" if value else b"F")
    elif isinstance(value, int):
        _frame(digest, b"i", str(value).encode())
    elif isinstance(value, float):
        digest.update(b"f" + struct.pack("<d", value))
    elif isinstance(value, str):
        _frame(digest, b"s", value.encode())
    elif isinstance(value, bytes):
        _frame(digest, b"b", value)
    elif isinstance(value, Tensor):
        _feed_tensor(digest, value)
    elif isinstance(value, Mapping):
        items = sorted(((_key_bytes(key), item) for key, item in value.items()), key=lambda pair: pair[0])
        digest.update(b"d" + _length(len(items)))
        for key, item in items:
            digest.update(key)
            _feed(digest, item)
    elif isinstance(value, list | tuple):
        digest.update(b"l" + _length(len(value)))
        for item in value:
            _feed(digest, item)
    else:
        raise TypeError(f"cannot fingerprint {type(value).__name__}")


def _feed_tensor(digest: _Sink, tensor: Tensor) -> None:
    if tensor.layout is not torch.strided:
        raise TypeError(f"cannot fingerprint a {tensor.layout} tensor")
    data = tensor.detach().to("cpu").contiguous()
    _frame(digest, b"t", str(data.dtype).encode())
    digest.update(_length(data.dim()) + b"".join(struct.pack("<q", size) for size in data.shape))
    _frame(digest, b"", data.reshape(-1).view(torch.uint8).numpy().tobytes())


def _key_bytes(key: object) -> bytes:
    key_digest = _Collector()
    _feed(key_digest, key)
    return key_digest.data


def _frame(digest: _Sink, tag: bytes, payload: bytes) -> None:
    digest.update(tag + _length(len(payload)) + payload)


def _length(size: int) -> bytes:
    return struct.pack("<Q", size)


class _Collector:
    """Collects the encoding of a mapping key so keys can be sorted before hashing."""

    def __init__(self) -> None:
        self.data = b""

    def update(self, chunk: bytes) -> None:
        self.data += chunk
