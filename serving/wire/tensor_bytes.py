"""Tensors to and from wire bytes, in contract order. Per request only the byte sizes are checked."""

from collections.abc import Mapping, Sequence

import numpy as np

from serving.contract import DType, TensorSpec

NUMPY_DTYPES = {DType.FLOAT32: np.dtype("<f4"), DType.UINT8: np.dtype("u1"), DType.INT64: np.dtype("<i8")}


class TensorSizeError(ValueError):
    pass


def to_bytes(arrays: Mapping[str, np.ndarray], specs: Sequence[TensorSpec]) -> list[bytes]:
    return [arrays[spec.name].tobytes() for spec in specs]


def from_bytes(payloads: Sequence[bytes], specs: Sequence[TensorSpec]) -> dict[str, np.ndarray]:
    if len(payloads) != len(specs):
        raise TensorSizeError(f"expected {len(specs)} tensors, got {len(payloads)}")
    arrays = {}
    for payload, spec in zip(payloads, specs, strict=True):
        if len(payload) != spec.nbytes:
            raise TensorSizeError(f"tensor {spec.name}: expected {spec.nbytes} bytes, got {len(payload)}")
        arrays[spec.name] = np.frombuffer(payload, dtype=NUMPY_DTYPES[spec.dtype]).reshape(spec.shape)
    return arrays
