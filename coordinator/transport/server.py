"""Compute-provider side of `medweave.splitstep.v1`: checks, deduplication and step order.

`SplitStepPeer` serves the one attempt opened on this provider, with a `ComputePeer` already loaded
with the attempt's base Backbone. `SplitStepService` puts it behind the generated servicer, and
`start_server` binds that to a port, with per-site mutual TLS (`tls.SiteTLS`) or, for local tests,
without TLS. The owner's retry policy is in `client.py`.

A provider created with its `site_id` only opens attempts assigned to it and only serves the attempt's
owner: the caller's site id comes from its verified client certificate (`tls.caller_site`), and any
other caller, or one without a certificate, gets PERMISSION_DENIED. Without a `site_id` (local tests
only) no caller identity is checked.

Checks, in this order, for every request, including one that will be answered from the cache:

0. Caller: an attempt is open, and the authenticated caller is its owner.
1. Request: kind matches the method (so it is FORWARD or BACKWARD), an attempt is named, sequence is
   present, delivery >= 1.
2. Attempt: it is the open attempt (run, task, attempt), the base version is the assignment's, the
   attempt has not failed, sequence < work budget.
3. Tensor, before any torch tensor exists: FLOAT32, RAW_LE, shape = the manifest's cut for this kind
   at the run's batch size, at most `max_payload_bytes`, exact byte length, then data_sha256.
4. Order and duplicates: `decide`.

Steps are numbered in the only order the owner may send them, F0 B0 F1 B1 ...:
position = 2 * sequence + (1 for Backward).

Retry equality: two requests are the same step when their `StepSignature`s are equal: operation key,
base version, tensor shape, dtype, codec and data_sha256. `delivery` may differ. Check 3 verified
each digest against its bytes, so equal digests mean equal payloads.

Frontier: `completed` steps have run; the next one to run is position `completed`. The owner sends a
step only once it holds the previous reply (one batch in flight), so accepting position p acknowledges
every step before p: `acknowledged = p`. Only acknowledged replies are evicted, oldest first, keeping
at most `cache_size` (>= 1); the newest reply is not acknowledged until the next step arrives, so it
is always there for a resend. The signature of every completed step stays for the life of the attempt,
so a delayed copy of an evicted step is still recognised and never runs again.

Concurrency: one lock covers every check and the compute step. Of several simultaneous copies, the first
runs the step; the others then find it completed and get its stored reply.

Lifetime: the guarantee lasts while the attempt is open in this process; all of it, the Backbone and
optimizer included, is in memory. After a restart nothing is open, so every step of an earlier attempt
is refused with FAILED_PRECONDITION and none runs again; the control plane continues with a new attempt
(later, from a paired mid-turn checkpoint). A process never reopens an attempt it has served. A failed
compute step leaves the attempt in an unknown state, so it is marked failed and refuses further steps.
"""

import hashlib
import math
import threading
from collections import deque
from collections.abc import Mapping
from concurrent import futures
from dataclasses import dataclass, field

import grpc

from coordinator.engine.manifest import Assignment, RunManifest
from coordinator.transport import split_step_pb2 as pb
from coordinator.transport import split_step_pb2_grpc as pb_grpc
from coordinator.transport.contract import (
    DEFAULT_MAX_PAYLOAD_BYTES,
    MAX_MESSAGE_BYTES,
    OperationKey,
    decode_tensor,
    operation_key,
    step_reply,
)
from coordinator.transport.tls import SiteTLS, caller_site
from split_learning.compute_peer import BackboneUpdate, ComputePeer

_FLOAT32_BYTES = 4


class StepRejected(Exception):
    """A request the provider refuses, with the gRPC status the owner receives."""

    def __init__(self, code: grpc.StatusCode, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class StepSchema:
    """The tensor layout each kind of request must have."""

    batch_size: int
    head_output: tuple[int, ...]  # per sample: sent on Forward
    backbone_output: tuple[int, ...]  # per sample: sent on Backward
    max_payload_bytes: int = DEFAULT_MAX_PAYLOAD_BYTES

    def __post_init__(self) -> None:
        largest = max(math.prod(self.request_shape(kind)) for kind in (pb.FORWARD, pb.BACKWARD)) * _FLOAT32_BYTES
        if largest > self.max_payload_bytes:
            raise ValueError(f"a {largest}-byte step payload exceeds the {self.max_payload_bytes}-byte limit")

    @classmethod
    def from_manifest(cls, manifest: RunManifest, max_payload_bytes: int = DEFAULT_MAX_PAYLOAD_BYTES) -> "StepSchema":
        for spec in (manifest.head_boundary, manifest.backbone_boundary):
            if spec.dtype != "torch.float32":
                raise ValueError(f"{spec.name} is {spec.dtype}; split steps carry float32 only")
        return cls(manifest.settings.batch_size, manifest.head_boundary.shape, manifest.backbone_boundary.shape, max_payload_bytes)

    def request_shape(self, kind: int) -> tuple[int, ...]:
        return (self.batch_size, *(self.head_output if kind == pb.FORWARD else self.backbone_output))


@dataclass(frozen=True)
class StepSignature:
    """What a resend must repeat exactly; `delivery` is left out."""

    key: OperationKey
    base_version: str
    shape: tuple[int, ...]
    dtype: int
    codec: int
    data_sha256: bytes


def step_signature(request: pb.StepRequest) -> StepSignature:
    tensor = request.tensor
    return StepSignature(
        operation_key(request), request.attempt.base_version, tuple(tensor.shape), tensor.dtype, tensor.codec, tensor.data_sha256
    )


@dataclass
class StepRecord:
    signature: StepSignature
    reply: bytes | None  # the serialized StepReply; None once evicted


@dataclass(frozen=True)
class Frontier:
    completed: int  # steps run; the next to run is this position
    acknowledged: int  # steps before this position are known to have reached the owner
    cached: tuple[int, ...]  # positions whose reply is still held


def step_position(sequence: int, kind: int) -> int:
    return 2 * sequence + (1 if kind == pb.BACKWARD else 0)


def decide(position: int, signature: StepSignature, completed: int, history: Mapping[int, StepRecord]) -> bytes | None:
    """The deduplication rule for a request that passed every other check.

    Positions 0 .. completed - 1 have run; `history[q]` holds step q's signature and its serialized
    reply (None once evicted). Return None to run step `position` now, or the stored reply bytes to
    send again. Otherwise raise StepRejected: FAILED_PRECONDITION for a step out of order or one that
    already ran and whose reply is gone, ALREADY_EXISTS for the same key with different content.
    """
    if position == completed:
        return None
    if position > completed:
        raise _precondition(f"expected step {completed}, received {position}")
    record = history[position]
    if record.signature != signature:
        raise StepRejected(grpc.StatusCode.ALREADY_EXISTS, f"step {position} already ran with different content")
    if record.reply is None:
        raise _precondition(f"step {position} already ran and its reply was evicted")
    return record.reply


@dataclass
class _Attempt:
    assignment: Assignment
    peer: ComputePeer
    schema: StepSchema
    cache_size: int
    completed: int = 0
    acknowledged: int = 0
    history: dict[int, StepRecord] = field(default_factory=dict)
    cached: deque[int] = field(default_factory=deque)
    failure: str | None = None

    @property
    def total_steps(self) -> int:
        return 2 * self.assignment.work_budget


class SplitStepPeer:
    """Serves Forward and Backward for the attempt opened on this provider.

    `site_id` is this provider's site; with it, only the open attempt's owner is served. None is for
    local tests without TLS, where no caller identity exists.
    """

    def __init__(self, site_id: str | None = None) -> None:
        self.site_id = site_id
        self._lock = threading.Lock()
        self._attempt: _Attempt | None = None
        self._served: set[str] = set()

    def open_attempt(self, assignment: Assignment, peer: ComputePeer, schema: StepSchema, cache_size: int = 2) -> None:
        """Serve `assignment` from now on; any attempt open before it becomes stale."""
        if cache_size < 1:
            raise ValueError("cache_size must keep at least the newest reply")
        if self.site_id is not None and assignment.provider_id != self.site_id:
            raise ValueError(f"attempt {assignment.contribution_id} is assigned to {assignment.provider_id}, not {self.site_id}")
        if peer.version != assignment.base_version:
            raise ValueError(f"peer holds Backbone {peer.version!r}, the attempt trains from {assignment.base_version!r}")
        with self._lock:
            if assignment.contribution_id in self._served:
                raise ValueError(f"attempt {assignment.contribution_id} was already served by this provider")
            self._served.add(assignment.contribution_id)
            self._attempt = _Attempt(assignment, peer.train(), schema, cache_size)

    @property
    def assignment(self) -> Assignment | None:
        """The attempt open on this provider, if any."""
        with self._lock:
            return None if self._attempt is None else self._attempt.assignment

    def frontier(self) -> Frontier:
        with self._lock:
            attempt = self._require_open()
            return Frontier(attempt.completed, attempt.acknowledged, tuple(attempt.cached))

    def backbone_update(self) -> BackboneUpdate:
        with self._lock:
            attempt = self._require_open()
            if attempt.completed != attempt.total_steps:
                raise ValueError(f"{attempt.completed} of {attempt.total_steps} steps have run")
            return attempt.peer.backbone_update()

    def handle(self, request: pb.StepRequest, method: int, caller: str | None = None) -> pb.StepReply:
        """Answer one step; `caller` is the site id from the caller's verified certificate, if any."""
        with self._lock:
            attempt = self._require_open()
            self._check_caller(attempt, caller)
            _check_request(request, method)
            self._check_attempt(attempt, request)
            _check_tensor(request.tensor, attempt.schema.request_shape(request.kind), attempt.schema.max_payload_bytes)
            position = step_position(request.sequence, request.kind)
            stored = decide(position, step_signature(request), attempt.completed, attempt.history)
            if stored is None:
                stored = self._run(attempt, request, position)
            return pb.StepReply.FromString(stored)

    def _run(self, attempt: _Attempt, request: pb.StepRequest, position: int) -> bytes:
        attempt.acknowledged = position
        batch_id = f"{attempt.assignment.contribution_id}/{request.sequence}"
        base_version = attempt.assignment.base_version
        try:
            tensor = decode_tensor(request.tensor)
            if request.kind == pb.FORWARD:
                output = attempt.peer.forward(batch_id, tensor, base_version)
            else:
                output = attempt.peer.backward(batch_id, tensor, base_version)
            reply = step_reply(request, output).SerializeToString()
        except Exception as error:
            attempt.failure = f"step {position} failed: {error}"
            raise StepRejected(grpc.StatusCode.INTERNAL, attempt.failure) from error

        attempt.history[position] = StepRecord(step_signature(request), reply)
        attempt.completed = position + 1
        attempt.cached.append(position)
        while len(attempt.cached) > attempt.cache_size:
            attempt.history[attempt.cached.popleft()].reply = None  # older than `position`: acknowledged
        return reply

    def _check_caller(self, attempt: _Attempt, caller: str | None) -> None:
        if self.site_id is None:
            return
        if caller != attempt.assignment.owner_id:
            who = f"site {caller!r}" if caller else "a caller without a site certificate"
            raise StepRejected(grpc.StatusCode.PERMISSION_DENIED, f"{who} does not own the open attempt")

    def _check_attempt(self, attempt: _Attempt, request: pb.StepRequest) -> None:
        expected, ref = attempt.assignment, request.attempt
        if (ref.run_id, ref.task_id, ref.attempt) != (expected.run_id, expected.task_id, expected.attempt):
            raise _precondition(f"{ref.run_id}/{ref.task_id}/{ref.attempt} is not the open attempt {expected.contribution_id}")
        if ref.base_version != expected.base_version:
            raise _precondition(f"attempt trains from Backbone {expected.base_version!r}, not {ref.base_version!r}")
        if attempt.failure is not None:
            raise _precondition(f"attempt {expected.contribution_id} has failed: {attempt.failure}")
        if request.sequence >= expected.work_budget:
            raise _invalid(f"sequence {request.sequence} is outside the work budget of {expected.work_budget}")

    def _require_open(self) -> _Attempt:
        if self._attempt is None:
            raise _precondition("no attempt is open on this provider")
        return self._attempt


class SplitStepService(pb_grpc.SplitStepServicer):
    def __init__(self, peer: SplitStepPeer) -> None:
        self._peer = peer

    def Forward(self, request: pb.StepRequest, context: grpc.ServicerContext) -> pb.StepReply:
        return self._serve(request, pb.FORWARD, context)

    def Backward(self, request: pb.StepRequest, context: grpc.ServicerContext) -> pb.StepReply:
        return self._serve(request, pb.BACKWARD, context)

    def _serve(self, request: pb.StepRequest, method: int, context: grpc.ServicerContext) -> pb.StepReply:
        try:
            return self._peer.handle(request, method, caller_site(context))
        except StepRejected as rejection:
            context.abort(rejection.code, str(rejection))


def start_server(
    peer: SplitStepPeer,
    address: str = "127.0.0.1:0",
    max_workers: int = 4,
    max_message_bytes: int = MAX_MESSAGE_BYTES,
    tls: SiteTLS | None = None,
    faults: grpc.ServerInterceptor | None = None,
) -> tuple[grpc.Server, int]:
    """Start serving `peer` and return the server and its port.

    With `tls`, the port requires a client certificate from the deployment CA and `peer` must be the
    same site. Without it the port is plain gRPC, for local tests. `faults` (a `faults.FaultInjector`)
    sits between the transport and the provider; it is for fault tests and is never set otherwise.
    """
    if tls is not None and peer.site_id != tls.site_id:
        raise ValueError(f"certificate is for {tls.site_id}, the provider is {peer.site_id}")
    limits = [("grpc.max_receive_message_length", max_message_bytes), ("grpc.max_send_message_length", max_message_bytes)]
    interceptors = [faults] if faults is not None else None
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=max_workers), options=limits, interceptors=interceptors)
    pb_grpc.add_SplitStepServicer_to_server(SplitStepService(peer), server)
    port = server.add_secure_port(address, tls.server_credentials()) if tls else server.add_insecure_port(address)
    server.start()
    return server, port


def _check_request(request: pb.StepRequest, method: int) -> None:
    if request.kind != method:
        raise _invalid(f"a {pb.StepKind.Name(method)} call carries kind {request.kind}")
    if not request.HasField("attempt"):
        raise _invalid("step names no attempt")
    if not request.HasField("sequence"):
        raise _invalid("step has no sequence")
    if request.delivery < 1:
        raise _invalid(f"delivery must be at least 1, got {request.delivery}")


def _check_tensor(tensor: pb.Tensor, shape: tuple[int, ...], max_payload_bytes: int) -> None:
    if tensor.dtype != pb.FLOAT32 or tensor.codec != pb.RAW_LE:
        raise _invalid(f"tensor encoding must be FLOAT32/RAW_LE, got dtype {tensor.dtype}, codec {tensor.codec}")
    if tuple(tensor.shape) != shape:
        raise _invalid(f"tensor shape must be {list(shape)}, got {list(tensor.shape)}")
    if len(tensor.data) > max_payload_bytes:
        raise _invalid(f"payload of {len(tensor.data)} bytes exceeds the {max_payload_bytes}-byte limit")
    if len(tensor.data) != math.prod(shape) * _FLOAT32_BYTES:
        raise _invalid(f"shape {list(shape)} needs {math.prod(shape) * _FLOAT32_BYTES} bytes, got {len(tensor.data)}")
    if hashlib.sha256(tensor.data).digest() != tensor.data_sha256:
        raise _invalid("tensor data does not match data_sha256")


def _invalid(message: str) -> StepRejected:
    return StepRejected(grpc.StatusCode.INVALID_ARGUMENT, message)


def _precondition(message: str) -> StepRejected:
    return StepRejected(grpc.StatusCode.FAILED_PRECONDITION, message)
