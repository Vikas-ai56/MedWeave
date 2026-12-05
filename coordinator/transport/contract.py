"""Builds and reads split-step messages (`protos/coordinator/transport/split_step.proto`).

Identity: a step is `OperationKey(run_id, task_id, attempt, sequence, kind)`.

- A resend after a lost reply is the stored request with only `delivery` raised, so it has the
  same key and the same tensor bytes. The owner never recomputes it: the noise draw would differ.
- Forward and Backward for one batch share the sequence and differ in kind.
- A reassigned task is a new attempt, so every step of it has a new key, even for the same
  batch, base version and provider.
- `(run_id, task_id, attempt)` is the engine's contribution id: one contribution is the result of
  all `work_budget` Forward/Backward pairs of its attempt.

Tensors are FLOAT32 / RAW_LE, and `data_sha256` covers the `data` bytes only. Checks that need
the run's tensor schema or the step history (shape, size limit, order, duplicates) belong to
the peer server; `decode_tensor` checks only that the payload is self-consistent.
"""

import hashlib
import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from coordinator.engine.manifest import ID_SEPARATOR, Assignment
from coordinator.transport import split_step_pb2 as pb

PROTOCOL = pb.DESCRIPTOR.package
DEFAULT_MAX_PAYLOAD_BYTES = 4 * 1024 * 1024
MESSAGE_OVERHEAD_BYTES = 64 * 1024  # identity and framing around the payload
MAX_MESSAGE_BYTES = DEFAULT_MAX_PAYLOAD_BYTES + MESSAGE_OVERHEAD_BYTES  # gRPC limit on both ends
_WIRE_FLOAT32 = np.dtype("<f4")


class ContractError(ValueError):
    """A message or tensor does not follow the split-step contract."""


@dataclass(frozen=True)
class OperationKey:
    run_id: str
    task_id: str
    attempt: int
    sequence: int
    kind: int  # pb.StepKind value

    @property
    def contribution_id(self) -> str:
        return ID_SEPARATOR.join((self.run_id, self.task_id, str(self.attempt)))


def attempt_ref(assignment: Assignment) -> pb.AttemptRef:
    return pb.AttemptRef(
        run_id=assignment.run_id,
        task_id=assignment.task_id,
        attempt=assignment.attempt,
        base_version=assignment.base_version,
    )


def step_request(assignment: Assignment, sequence: int, kind: int, tensor: Tensor) -> pb.StepRequest:
    """The first delivery of step `sequence` (0-based batch index within the attempt)."""
    if not 0 <= sequence < assignment.work_budget:
        raise ContractError(f"sequence {sequence} is outside the work budget of {assignment.work_budget}")
    _check_kind(kind)
    return pb.StepRequest(
        attempt=attempt_ref(assignment), sequence=sequence, kind=kind, delivery=1, tensor=encode_tensor(tensor)
    )


def resend(request: pb.StepRequest) -> pb.StepRequest:
    """The same request again, for a reply that never arrived."""
    again = pb.StepRequest()
    again.CopyFrom(request)
    again.delivery += 1
    return again


def step_reply(request: pb.StepRequest, tensor: Tensor) -> pb.StepReply:
    return pb.StepReply(attempt=request.attempt, sequence=request.sequence, kind=request.kind, tensor=encode_tensor(tensor))


def operation_key(message: pb.StepRequest | pb.StepReply) -> OperationKey:
    if not message.HasField("sequence"):
        raise ContractError("step has no sequence")
    _check_kind(message.kind)
    return OperationKey(
        message.attempt.run_id, message.attempt.task_id, message.attempt.attempt, message.sequence, message.kind
    )


def encode_tensor(tensor: Tensor) -> pb.Tensor:
    if tensor.dtype != torch.float32:
        raise ContractError(f"only float32 tensors are sent, got {tensor.dtype}")
    data = tensor.detach().cpu().contiguous().numpy().astype(_WIRE_FLOAT32, copy=False).tobytes()
    return pb.Tensor(
        shape=tensor.shape,
        dtype=pb.FLOAT32,
        codec=pb.RAW_LE,
        data=data,
        data_sha256=hashlib.sha256(data).digest(),
    )


def decode_tensor(message: pb.Tensor) -> Tensor:
    if message.dtype != pb.FLOAT32 or message.codec != pb.RAW_LE:
        raise ContractError(f"unsupported tensor encoding: dtype {message.dtype}, codec {message.codec}")
    shape = tuple(message.shape)
    expected = math.prod(shape) * _WIRE_FLOAT32.itemsize
    if len(message.data) != expected:
        raise ContractError(f"tensor of shape {list(shape)} needs {expected} bytes, got {len(message.data)}")
    if hashlib.sha256(message.data).digest() != message.data_sha256:
        raise ContractError("tensor data does not match data_sha256")
    return torch.from_numpy(np.frombuffer(message.data, dtype=_WIRE_FLOAT32).astype(np.float32).reshape(shape))


def _check_kind(kind: int) -> None:
    if kind not in (pb.FORWARD, pb.BACKWARD):
        raise ContractError(f"step kind must be FORWARD or BACKWARD, got {kind}")
