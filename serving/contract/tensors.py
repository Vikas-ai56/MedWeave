"""A tensor's name, number type and fixed shape; the first dim is the batch and is always 1.

`TensorSpecs` is a non-empty tuple of specs with unique names, used for every list of inputs or outputs.
"""

from enum import StrEnum
from math import prod
from typing import Annotated

from pydantic import AfterValidator, Field, PositiveInt, field_validator

from serving.contract.base import FrozenModel


class DType(StrEnum):
    FLOAT32 = "float32"
    UINT8 = "uint8"
    INT64 = "int64"


BYTES_PER_VALUE = {DType.FLOAT32: 4, DType.UINT8: 1, DType.INT64: 8}


class TensorSpec(FrozenModel):
    name: Annotated[str, Field(min_length=1)]
    dtype: DType
    shape: tuple[PositiveInt, ...]

    @field_validator("shape")
    @classmethod
    def validate_shape(cls, shape: tuple[int, ...]) -> tuple[int, ...]:
        if not shape or shape[0] != 1:
            raise ValueError("shape must start with a batch dim of 1")
        return shape

    @property
    def nbytes(self) -> int:
        return prod(self.shape) * BYTES_PER_VALUE[self.dtype]


def validate_specs(specs: tuple[TensorSpec, ...]) -> tuple[TensorSpec, ...]:
    if not specs:
        raise ValueError("at least one tensor is needed")
    if len({spec.name for spec in specs}) != len(specs):
        raise ValueError("tensor names must be unique")
    return specs


TensorSpecs = Annotated[tuple[TensorSpec, ...], AfterValidator(validate_specs)]
