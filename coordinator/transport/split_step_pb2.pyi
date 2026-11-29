from google.protobuf.internal import containers as _containers
from google.protobuf.internal import enum_type_wrapper as _enum_type_wrapper
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from collections.abc import Iterable as _Iterable, Mapping as _Mapping
from typing import ClassVar as _ClassVar, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class StepKind(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    STEP_KIND_UNSPECIFIED: _ClassVar[StepKind]
    FORWARD: _ClassVar[StepKind]
    BACKWARD: _ClassVar[StepKind]

class DType(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    DTYPE_UNSPECIFIED: _ClassVar[DType]
    FLOAT32: _ClassVar[DType]

class Codec(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    CODEC_UNSPECIFIED: _ClassVar[Codec]
    RAW_LE: _ClassVar[Codec]
STEP_KIND_UNSPECIFIED: StepKind
FORWARD: StepKind
BACKWARD: StepKind
DTYPE_UNSPECIFIED: DType
FLOAT32: DType
CODEC_UNSPECIFIED: Codec
RAW_LE: Codec

class AttemptRef(_message.Message):
    __slots__ = ("run_id", "task_id", "attempt", "base_version")
    RUN_ID_FIELD_NUMBER: _ClassVar[int]
    TASK_ID_FIELD_NUMBER: _ClassVar[int]
    ATTEMPT_FIELD_NUMBER: _ClassVar[int]
    BASE_VERSION_FIELD_NUMBER: _ClassVar[int]
    run_id: str
    task_id: str
    attempt: int
    base_version: str
    def __init__(self, run_id: _Optional[str] = ..., task_id: _Optional[str] = ..., attempt: _Optional[int] = ..., base_version: _Optional[str] = ...) -> None: ...

class Tensor(_message.Message):
    __slots__ = ("shape", "dtype", "codec", "data", "data_sha256")
    SHAPE_FIELD_NUMBER: _ClassVar[int]
    DTYPE_FIELD_NUMBER: _ClassVar[int]
    CODEC_FIELD_NUMBER: _ClassVar[int]
    DATA_FIELD_NUMBER: _ClassVar[int]
    DATA_SHA256_FIELD_NUMBER: _ClassVar[int]
    shape: _containers.RepeatedScalarFieldContainer[int]
    dtype: DType
    codec: Codec
    data: bytes
    data_sha256: bytes
    def __init__(self, shape: _Optional[_Iterable[int]] = ..., dtype: _Optional[_Union[DType, str]] = ..., codec: _Optional[_Union[Codec, str]] = ..., data: _Optional[bytes] = ..., data_sha256: _Optional[bytes] = ...) -> None: ...

class StepRequest(_message.Message):
    __slots__ = ("attempt", "sequence", "kind", "delivery", "tensor")
    ATTEMPT_FIELD_NUMBER: _ClassVar[int]
    SEQUENCE_FIELD_NUMBER: _ClassVar[int]
    KIND_FIELD_NUMBER: _ClassVar[int]
    DELIVERY_FIELD_NUMBER: _ClassVar[int]
    TENSOR_FIELD_NUMBER: _ClassVar[int]
    attempt: AttemptRef
    sequence: int
    kind: StepKind
    delivery: int
    tensor: Tensor
    def __init__(self, attempt: _Optional[_Union[AttemptRef, _Mapping]] = ..., sequence: _Optional[int] = ..., kind: _Optional[_Union[StepKind, str]] = ..., delivery: _Optional[int] = ..., tensor: _Optional[_Union[Tensor, _Mapping]] = ...) -> None: ...

class StepReply(_message.Message):
    __slots__ = ("attempt", "sequence", "kind", "tensor")
    ATTEMPT_FIELD_NUMBER: _ClassVar[int]
    SEQUENCE_FIELD_NUMBER: _ClassVar[int]
    KIND_FIELD_NUMBER: _ClassVar[int]
    TENSOR_FIELD_NUMBER: _ClassVar[int]
    attempt: AttemptRef
    sequence: int
    kind: StepKind
    tensor: Tensor
    def __init__(self, attempt: _Optional[_Union[AttemptRef, _Mapping]] = ..., sequence: _Optional[int] = ..., kind: _Optional[_Union[StepKind, str]] = ..., tensor: _Optional[_Union[Tensor, _Mapping]] = ...) -> None: ...
