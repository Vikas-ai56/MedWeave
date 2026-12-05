"""Seeded, replayable fault injection for split-step messages. Off unless passed to `start_server`.

`FaultInjector` is a gRPC server interceptor between the transport and the provider's servicer, so it
acts on whole application messages after TLS and before `SplitStepPeer` sees anything:

- request DROP: aborted with UNAVAILABLE before the provider runs anything
- request DUPLICATE: delivered twice back to back; the owner gets the first answer
- request DELAY: delivered after `seconds`
- request HOLD: kept back until the provider has replied to step `until` (kind, sequence), then
  delivered late; the one-batch-in-flight protocol means `until` must be a later step than the held one
- reply DROP: the provider has run the step, then the reply is replaced by UNAVAILABLE
- reply DELAY: the reply leaves after `seconds`

A unary RPC carries exactly one reply, so replies are not duplicated or reordered.

Which fault a message gets depends only on the plan and the message's identity: operation key,
delivery number and direction. `SeededFaults` draws it from `derive_seed(seed, key, delivery,
direction)`, so the same seed gives the same faults whatever the thread order or timing.
`ScheduledFaults` names them explicitly. Every message is recorded as a `FaultEvent` (fault or not, in
the order the injector saw it), and `replay_schedule(events)` turns the faults that fired into a
`ScheduledFaults` that repeats them.
"""

import random
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Protocol

import grpc

from coordinator.transport import split_step_pb2 as pb
from coordinator.transport.contract import ContractError, OperationKey, operation_key
from privacy import derive_seed


class Direction(StrEnum):
    REQUEST = "request"
    REPLY = "reply"


class Action(StrEnum):
    NONE = "none"
    DROP = "drop"
    DUPLICATE = "duplicate"
    DELAY = "delay"
    HOLD = "hold"


@dataclass(frozen=True)
class Fault:
    action: Action
    seconds: float = 0.0  # DELAY
    until: tuple[int, int] | None = None  # HOLD: (kind, sequence) of the step whose reply releases it

    def __post_init__(self) -> None:
        if self.action is Action.HOLD and self.until is None:
            raise ValueError("a held message needs the step that releases it")


ScheduleKey = tuple[Direction, int, int, int]  # direction, kind, sequence, delivery


class FaultPlan(Protocol):
    seed: int | None

    def fault_for(self, key: OperationKey, delivery: int, direction: Direction) -> Fault | None: ...


@dataclass(frozen=True)
class ScheduledFaults:
    """Faults named per message: {(direction, kind, sequence, delivery): Fault}."""

    schedule: Mapping[ScheduleKey, Fault]
    seed: int | None = None  # the seed the schedule was replayed from, if any

    def __post_init__(self) -> None:
        for (direction, *_), fault in self.schedule.items():
            if direction is Direction.REPLY and fault.action in (Action.DUPLICATE, Action.HOLD):
                raise ValueError(f"a reply cannot be {fault.action}")

    def fault_for(self, key: OperationKey, delivery: int, direction: Direction) -> Fault | None:
        return self.schedule.get((direction, key.kind, key.sequence, delivery))


@dataclass(frozen=True)
class SeededFaults:
    """Each message independently: drop, duplicate (requests only) or delay with the given rates."""

    seed: int
    drop: float = 0.0
    duplicate: float = 0.0
    delay: float = 0.0
    delay_seconds: float = 0.05

    def __post_init__(self) -> None:
        if min(self.drop, self.duplicate, self.delay) < 0 or self.drop + self.duplicate + self.delay > 1:
            raise ValueError("fault rates must be non-negative and sum to at most 1")

    def fault_for(self, key: OperationKey, delivery: int, direction: Direction) -> Fault | None:
        draw = random.Random(
            derive_seed(self.seed, key.run_id, key.task_id, key.attempt, key.sequence, key.kind, delivery, direction)
        ).random()
        choices = [(Action.DROP, self.drop), (Action.DELAY, self.delay)]
        if direction is Direction.REQUEST:
            choices.append((Action.DUPLICATE, self.duplicate))
        bound = 0.0
        for action, rate in choices:
            bound += rate
            if draw < bound:
                return Fault(action, seconds=self.delay_seconds if action is Action.DELAY else 0.0)
        return None


@dataclass(frozen=True)
class FaultEvent:
    index: int  # order in which the injector saw it
    seed: int | None
    key: OperationKey
    delivery: int
    direction: Direction
    action: Action
    note: str = ""  # "held", "released", "copy got the same reply", "rejected: <status>", ...
    fault: Fault | None = field(default=None, compare=False)


def replay_schedule(events: list[FaultEvent], seed: int | None = None) -> ScheduledFaults:
    """The faults that fired in `events`, as a plan that injects exactly those again."""
    fired = {
        (event.direction, event.key.kind, event.key.sequence, event.delivery): event.fault
        for event in events
        if event.fault is not None and event.note != "released"
    }
    return ScheduledFaults(fired, seed)


class FaultInjector(grpc.ServerInterceptor):
    def __init__(self, plan: FaultPlan, hold_timeout: float = 30.0) -> None:
        self.plan = plan
        self.hold_timeout = hold_timeout
        self.events: list[FaultEvent] = []
        self._lock = threading.Condition()
        self._replied: set[tuple[int, int]] = set()
        self._holds: list[tuple[tuple[int, int], threading.Event]] = []
        self._unfinished_holds = 0

    def intercept_service(self, continuation, handler_call_details):
        handler = continuation(handler_call_details)
        if handler is None or handler.unary_unary is None:
            return handler
        behavior = handler.unary_unary

        def faulty(request, context):
            return self._deliver(request, context, behavior)

        return grpc.unary_unary_rpc_method_handler(
            faulty, request_deserializer=handler.request_deserializer, response_serializer=handler.response_serializer
        )

    def fired(self) -> list[FaultEvent]:
        """Events where a fault was applied (a hold appears twice: held, then released)."""
        with self._lock:
            return [event for event in self.events if event.action is not Action.NONE]

    def drain(self, timeout: float = 30.0) -> None:
        """Release anything still held and wait until every held message has been delivered."""
        with self._lock:
            for _, released in self._holds:
                released.set()
            if not self._lock.wait_for(lambda: self._unfinished_holds == 0, timeout):
                raise TimeoutError("held messages were not delivered")

    def _deliver(self, request: pb.StepRequest, context: grpc.ServicerContext, behavior):
        try:
            key = operation_key(request)
        except ContractError:
            return behavior(request, context)  # malformed: the provider refuses it itself
        delivery = request.delivery
        fault = self.plan.fault_for(key, delivery, Direction.REQUEST)
        action = fault.action if fault else Action.NONE
        self._record(key, delivery, Direction.REQUEST, fault, "held" if action is Action.HOLD else "")
        if action is Action.DROP:
            context.abort(grpc.StatusCode.UNAVAILABLE, "fault: request dropped before the provider")
        if action is Action.DELAY:
            time.sleep(fault.seconds)
        if action is Action.HOLD:
            return self._deliver_late(request, context, behavior, key, fault)

        reply = self._run(request, context, behavior, key, delivery)
        if action is Action.DUPLICATE:
            copy = self._run(request, context, behavior, key, delivery)
            same = copy.SerializeToString() == reply.SerializeToString()
            self._record(key, delivery, Direction.REQUEST, fault, f"copy got {'the same' if same else 'a different'} reply")
        return self._send(reply, context, key, delivery)

    def _deliver_late(self, request, context, behavior, key: OperationKey, fault: Fault):
        released = threading.Event()
        with self._lock:
            self._unfinished_holds += 1
            if fault.until in self._replied:
                released.set()
            self._holds.append((fault.until, released))
        try:
            released.wait(self.hold_timeout)
            self._record(key, request.delivery, Direction.REQUEST, fault, "released")
            reply = self._run(request, context, behavior, key, request.delivery)
            return self._send(reply, context, key, request.delivery)
        finally:
            with self._lock:
                self._unfinished_holds -= 1
                self._lock.notify_all()

    def _run(self, request, context, behavior, key: OperationKey, delivery: int):
        try:
            return behavior(request, context)
        except Exception:
            code = context.code()
            self._record(key, delivery, Direction.REPLY, None, f"rejected: {code.name if code else 'error'}")
            raise

    def _send(self, reply, context: grpc.ServicerContext, key: OperationKey, delivery: int):
        fault = self.plan.fault_for(key, delivery, Direction.REPLY)
        self._record(key, delivery, Direction.REPLY, fault)
        with self._lock:
            self._replied.add((key.kind, key.sequence))
            for until, released in self._holds:
                if until == (key.kind, key.sequence):
                    released.set()
        if fault is not None and fault.action is Action.DROP:
            context.abort(grpc.StatusCode.UNAVAILABLE, "fault: reply dropped after the provider ran the step")
        if fault is not None and fault.action is Action.DELAY:
            time.sleep(fault.seconds)
        return reply

    def _record(self, key: OperationKey, delivery: int, direction: Direction, fault: Fault | None, note: str = "") -> None:
        with self._lock:
            self.events.append(
                FaultEvent(
                    len(self.events), self.plan.seed, key, delivery, direction,
                    fault.action if fault else Action.NONE, note, fault,
                )
            )  # fmt: skip
