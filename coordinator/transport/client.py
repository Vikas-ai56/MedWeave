"""Data-owner side of `medweave.splitstep.v1`: one channel per provider, bounded resends of one request.

`SplitStepClient` holds one gRPC channel and one generated stub for a provider and uses them for every
Forward and Backward, across attempts, until `close`. `client.attempt(assignment)` gives an
`AttemptClient` that sends the attempt's steps in order.

A logical step is built once: the activations are perturbed (noise) and encoded once, into one
`StepRequest`. Every resend is `contract.resend` of the previous one, which raises `delivery` and
keeps the operation key, base version, tensor metadata, digest and payload bytes. The provider
answers an identical resend from its cache (T3.2), so a resend is always safe.

Retry policy for one step (`RetryPolicy`):

- Resend only after `UNAVAILABLE` or `DEADLINE_EXCEEDED`. Any other status stops at once.
- At most `max_sends` sends, all within `step_deadline` seconds of the first, measured on a
  monotonic clock. Each send's timeout is `min(rpc_timeout, remaining)`.
- Between sends, full jitter: `jitter(cap)` in [0, cap] with
  cap = min(max_backoff, initial_backoff * multiplier ** (sends - 1)), cut to the remaining budget.
- gRPC's own transparent retries are off, so every send is counted here.

When a step fails, `StepFailed` names the step (operation key), the last status, the number of sends
and whether the provider may have run it (`may_have_run`: true once any send ended without an
answer). The attempt then stops: it refuses every later step without sending, and the client never
opens a replacement attempt itself. Whether the step ran is for the control plane to settle.
"""

import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Self

import grpc
from torch import Tensor

from coordinator.engine.manifest import Assignment
from coordinator.transport import split_step_pb2 as pb
from coordinator.transport import split_step_pb2_grpc as pb_grpc
from coordinator.transport.contract import (
    MAX_MESSAGE_BYTES,
    ContractError,
    OperationKey,
    decode_tensor,
    operation_key,
    resend,
    step_request,
)
from coordinator.transport.tls import TARGET_NAME_OPTION, SiteTLS

RETRYABLE = frozenset({grpc.StatusCode.UNAVAILABLE, grpc.StatusCode.DEADLINE_EXCEEDED})
CHANNEL_OPTIONS = (
    ("grpc.max_receive_message_length", MAX_MESSAGE_BYTES),
    ("grpc.max_send_message_length", MAX_MESSAGE_BYTES),
    ("grpc.enable_retries", 0),
)

Clock = Callable[[], float]
Sleep = Callable[[float], None]
Jitter = Callable[[float], float]
Perturb = Callable[[Tensor], Tensor]


@dataclass(frozen=True)
class RetryPolicy:
    max_sends: int = 4
    step_deadline: float = 30.0  # seconds for the whole step, first send to last answer
    rpc_timeout: float = 10.0  # cap on one send
    initial_backoff: float = 0.2
    max_backoff: float = 2.0
    multiplier: float = 2.0

    def __post_init__(self) -> None:
        if self.max_sends < 1:
            raise ValueError("max_sends must be at least 1")
        for name in ("step_deadline", "rpc_timeout", "initial_backoff", "max_backoff"):
            if not getattr(self, name) > 0:
                raise ValueError(f"{name} must be positive")
        if self.multiplier < 1:
            raise ValueError("multiplier must be at least 1")

    def backoff_cap(self, sends: int) -> float:
        return min(self.max_backoff, self.initial_backoff * self.multiplier ** (sends - 1))


class StepFailed(Exception):
    """A step that did not complete; the attempt that sent it is stopped."""

    def __init__(
        self, key: OperationKey, status: grpc.StatusCode | None, sends: int, may_have_run: bool, reason: str
    ) -> None:
        super().__init__(
            f"step {key.contribution_id} sequence {key.sequence} {pb.StepKind.Name(key.kind)}: {reason} "
            f"(last status {status.name if status else 'none'}, {sends} send(s), "
            f"{'outcome unknown' if may_have_run else 'not run'})"
        )
        self.key = key
        self.status = status
        self.sends = sends
        self.may_have_run = may_have_run


class SplitStepClient:
    """One channel and stub to one provider, shared by every step until `close`.

    `owner_id` and `provider_id` are the two sites the channel was authenticated for (`connect_tls`);
    an attempt for any other pair is refused before anything is sent. Both are None on a plain local
    channel.
    """

    def __init__(
        self,
        channel: grpc.Channel,
        policy: RetryPolicy = RetryPolicy(),
        clock: Clock = time.monotonic,
        sleep: Sleep = time.sleep,
        jitter: Jitter | None = None,
        *,
        owner_id: str | None = None,
        provider_id: str | None = None,
    ) -> None:
        self._channel = channel
        self._stub = pb_grpc.SplitStepStub(channel)
        self.policy = policy
        self._clock = clock
        self._sleep = sleep
        self._jitter = jitter or _full_jitter()
        self.owner_id = owner_id
        self.provider_id = provider_id

    @classmethod
    def connect(cls, target: str, **kwargs) -> "SplitStepClient":
        """A client on a plain channel to `target`, for local tests without TLS."""
        return cls(grpc.insecure_channel(target, options=CHANNEL_OPTIONS), **kwargs)

    @classmethod
    def connect_tls(cls, target: str, provider_id: str, tls: SiteTLS, **kwargs) -> "SplitStepClient":
        """A mutual-TLS client from site `tls.site_id` to `provider_id` at `target`.

        The handshake checks the server's certificate against `provider_id`, not the address, so a step
        is only ever sent to the assigned provider.
        """
        options = (*CHANNEL_OPTIONS, (TARGET_NAME_OPTION, provider_id))
        channel = grpc.secure_channel(target, tls.channel_credentials(), options=options)
        return cls(channel, owner_id=tls.site_id, provider_id=provider_id, **kwargs)

    def attempt(self, assignment: Assignment) -> "AttemptClient":
        for role, expected, assigned in (
            ("provider", self.provider_id, assignment.provider_id),
            ("owner", self.owner_id, assignment.owner_id),
        ):
            if expected is not None and assigned != expected:
                raise ValueError(f"attempt {assignment.contribution_id} assigns {role} {assigned}; this channel is for {expected}")
        return AttemptClient(self, assignment)

    def close(self) -> None:
        self._channel.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def send(self, request: pb.StepRequest) -> Tensor:
        """Send one logical step, resending it within the retry policy; return the reply's tensor."""
        rpc = self._stub.Forward if request.kind == pb.FORWARD else self._stub.Backward
        key = operation_key(request)
        deadline = self._clock() + self.policy.step_deadline
        sends, status, may_have_run = 0, None, False
        while True:
            remaining = deadline - self._clock()
            if remaining <= 0:
                raise StepFailed(key, status, sends, may_have_run, "step deadline passed")
            if sends:
                request = resend(request)
            sends += 1
            try:
                reply = rpc(request, timeout=min(self.policy.rpc_timeout, remaining))
            except grpc.RpcError as error:
                status = error.code()
                if status not in RETRYABLE:
                    raise StepFailed(key, status, sends, may_have_run, f"refused: {error.details()}") from error
                may_have_run = True
                if sends >= self.policy.max_sends:
                    raise StepFailed(key, status, sends, may_have_run, "send limit reached") from error
                cap = self.policy.backoff_cap(sends)
                pause = min(max(self._jitter(cap), 0.0), cap)
                self._sleep(min(pause, max(deadline - self._clock(), 0.0)))
                continue
            if operation_key(reply) != key or reply.attempt.base_version != request.attempt.base_version:
                raise StepFailed(key, None, sends, True, "reply is for another step")
            try:
                return decode_tensor(reply.tensor)
            except ContractError as error:
                raise StepFailed(key, None, sends, True, f"unreadable reply: {error}") from error


class AttemptClient:
    """Sends one attempt's steps in the order F0 B0 F1 B1 ...; stops for good after a failure."""

    def __init__(self, client: SplitStepClient, assignment: Assignment) -> None:
        self._client = client
        self.assignment = assignment
        self._next_position = 0
        self.failure: StepFailed | None = None

    def forward(self, sequence: int, activations: Tensor, perturb: Perturb | None = None) -> Tensor:
        """The Backbone output for batch `sequence`; `perturb` (the noise) is applied exactly once."""
        self._expect(2 * sequence)
        sent = activations if perturb is None else perturb(activations)
        return self._step(step_request(self.assignment, sequence, pb.FORWARD, sent))

    def backward(self, sequence: int, gradient: Tensor) -> Tensor:
        """The gradient for the owner's Head output, after the provider's Backbone step."""
        self._expect(2 * sequence + 1)
        return self._step(step_request(self.assignment, sequence, pb.BACKWARD, gradient))

    def _expect(self, position: int) -> None:
        if self.failure is not None:
            raise self.failure
        if position != self._next_position:
            raise ValueError(f"step {position} requested, but step {self._next_position} is next")

    def _step(self, request: pb.StepRequest) -> Tensor:
        try:
            tensor = self._client.send(request)
        except StepFailed as failure:
            self.failure = failure
            raise
        self._next_position += 1
        return tensor


def _full_jitter() -> Jitter:
    source = random.Random()
    return lambda cap: source.uniform(0.0, cap)
