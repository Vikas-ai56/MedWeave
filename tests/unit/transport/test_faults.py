"""T3.6 seeded message faults, through the production client and server over loopback mutual TLS.

Each test runs the T3.5 full turn (`turn_harness`) with a `FaultInjector` in front of the provider and
compares the result with in-process `train_batches`. A fault counts as covered only when the trace shows
it fired; `run.executed` is what the provider actually computed.
"""

import random

import grpc
import pytest
from turn_harness import (
    OWNER,
    POLICY,
    PROVIDER,
    assert_parity,
    reference_turn,
    transport_turn,
)

from coordinator.engine.handlers import Site
from coordinator.transport import split_step_pb2 as pb
from coordinator.transport.client import RetryPolicy
from coordinator.transport.contract import OperationKey
from coordinator.transport.faults import (
    Action,
    Direction,
    Fault,
    FaultEvent,
    FaultInjector,
    ScheduledFaults,
    SeededFaults,
    replay_schedule,
)

RATES = {"drop": 0.1, "duplicate": 0.1, "delay": 0.1, "delay_seconds": 0.05}  # delays far below the RPC timeout
F, B = pb.FORWARD, pb.BACKWARD
REQ, REP = Direction.REQUEST, Direction.REPLY
ALL_FAULTS = {(REQ, Action.DROP), (REQ, Action.DUPLICATE), (REQ, Action.DELAY), (REP, Action.DROP), (REP, Action.DELAY)}

# What each seed injects into the 5-batch turn (worked out from the seed alone, before any run).
SEEDED = {
    0: ["B0 d1 reply drop", "B0 d2 request duplicate", "B2 d1 request drop", "F3 d1 reply delay",
        "F4 d1 request duplicate", "B4 d1 request delay"],
    9: ["F1 d1 request drop", "F1 d2 reply drop", "B1 d1 request duplicate", "B1 d1 reply drop",
        "B1 d2 request duplicate", "F2 d1 request duplicate", "F2 d1 reply drop", "F2 d2 request delay",
        "B2 d1 request delay", "B2 d1 reply delay", "B3 d1 request duplicate", "F4 d1 reply delay"],
    21: ["F0 d1 reply drop", "B1 d1 request delay", "F2 d1 request drop", "F2 d2 request duplicate",
         "F2 d2 reply drop", "F2 d3 request duplicate", "B2 d1 request delay", "B2 d1 reply delay",
         "B3 d1 request delay", "F4 d1 reply drop", "F4 d2 request drop", "B4 d1 request duplicate",
         "B4 d1 reply delay"],
}  # fmt: skip
FULL_TURN = [(kind, sequence) for sequence in range(5) for kind in ("forward", "backward")]


def label(event: FaultEvent) -> str:
    return f"{'FB'[event.key.kind - 1]}{event.key.sequence} d{event.delivery} {event.direction} {event.action}"


def injected(faults: FaultInjector) -> list[str]:
    """Faults as selected (one line each), leaving out the follow-up notes of duplicates and holds."""
    return [label(event) for event in faults.fired() if event.note in ("", "held")]


def covered(faults: FaultInjector) -> set[tuple[Direction, Action]]:
    return {(event.direction, event.action) for event in faults.fired()}


@pytest.fixture
def site(tmp_path, provisioned_data_dir) -> Site:
    return Site(OWNER, tmp_path / "owner", provisioned_data_dir)


@pytest.fixture(scope="module")
def certs(tmp_path_factory, make_certs):
    return make_certs(tmp_path_factory.mktemp("certs"), "--site", OWNER, "--site", PROVIDER)


@pytest.fixture
def reference(site):
    return reference_turn(site)


@pytest.mark.parametrize("seed", sorted(SEEDED))
def test_recoverable_seeded_schedules_end_in_the_fault_free_state(site, certs, reference, seed):
    faults = FaultInjector(SeededFaults(seed, **RATES))
    run = transport_turn(site, certs, faults=faults)

    assert run.failure is None
    assert injected(faults) == SEEDED[seed]  # the seed alone decided these
    assert covered(faults) == ALL_FAULTS  # every fault kind fired in this run
    assert all(event.seed == seed for event in faults.events)
    copies = [event.note for event in faults.fired() if event.note.startswith("copy")]
    assert copies and set(copies) == {"copy got the same reply"}  # a duplicated request never ran twice
    assert_parity(reference, run)  # exact owner and provider state; each step computed once


def test_a_recorded_schedule_replays_the_same_faults_and_outcome(site, certs, reference):
    first = FaultInjector(SeededFaults(9, **RATES))
    transport_turn(site, certs, faults=first)
    again = FaultInjector(replay_schedule(first.events, seed=9))
    run = transport_turn(site, certs, faults=again)

    assert injected(again) == injected(first) == SEEDED[9]
    assert [(e.key, e.delivery, e.direction, e.action, e.note) for e in again.events] == [
        (e.key, e.delivery, e.direction, e.action, e.note) for e in first.events
    ]
    assert_parity(reference, run)


def test_fault_selection_depends_only_on_the_message_identity():
    keys = [OperationKey("run-1", "r1-inst-1", 1, sequence, kind) for sequence in range(20) for kind in (F, B)]
    messages = [(key, delivery, direction) for key in keys for delivery in (1, 2, 3) for direction in Direction]
    plan = SeededFaults(9, **RATES)
    in_order = {message: plan.fault_for(*message) for message in messages}
    shuffled = messages[:]
    random.Random(1).shuffle(shuffled)
    assert {message: SeededFaults(9, **RATES).fault_for(*message) for message in shuffled} == in_order
    assert {message: SeededFaults(10, **RATES).fault_for(*message) for message in messages} != in_order


def test_a_dropped_request_never_runs_and_a_dropped_reply_has_run(site, certs, reference):
    faults = FaultInjector(ScheduledFaults({(REQ, F, 1, 1): Fault(Action.DROP), (REP, B, 1, 1): Fault(Action.DROP)}))
    timeline: list[str] = []
    run = transport_turn(site, certs, faults=faults, observer=lambda kind, seq: timeline.append(f"compute {kind} {seq} after event {len(faults.events) - 1}"))

    events = {(label(e), e.note): e.index for e in faults.events}
    request_drop, reply_drop = events[("F1 d1 request drop", "")], events[("B1 d1 reply drop", "")]
    assert not any(e.key.sequence == 1 and e.key.kind == F and e.delivery == 1 and e.direction is REP for e in faults.events)
    assert f"compute forward 1 after event {events[('F1 d2 request none', '')]}" in timeline  # ran on the resend
    assert f"compute backward 1 after event {events[('B1 d1 request none', '')]}" in timeline  # ran before the drop
    assert events[("B1 d1 request none", "")] < reply_drop and request_drop < events[("F1 d2 request none", "")]
    assert ("B1 d2 reply none", "") in events  # the resend got the stored reply
    assert covered(faults) == {(REQ, Action.DROP), (REP, Action.DROP)}
    assert_parity(reference, run)  # forward 1 and backward 1 computed once each


@pytest.mark.parametrize(
    ("plan", "stuck", "executed"),
    [
        (SeededFaults(10, **RATES), (2, F), FULL_TURN[:5]),  # F2: request dropped, reply dropped, request dropped
        (ScheduledFaults({(REQ, F, 2, d): Fault(Action.DROP) for d in (1, 2, 3)}), (2, F), FULL_TURN[:4]),
        (ScheduledFaults({(REP, B, 2, d): Fault(Action.DROP) for d in (1, 2, 3)}), (2, B), FULL_TURN[:6]),
    ],
    ids=["seed-10", "every-F2-request-dropped", "every-B2-reply-dropped"],
)
def test_an_exhausted_budget_reports_an_unknown_outcome_and_sends_nothing_later(site, certs, plan, stuck, executed):
    faults = FaultInjector(plan)
    run = transport_turn(site, certs, faults=faults)

    failure = run.failure
    assert failure is not None and (failure.status, failure.sends, failure.may_have_run) == (grpc.StatusCode.UNAVAILABLE, 3, True)
    assert (failure.key.sequence, failure.key.kind) == stuck
    assert run.executed == executed and run.completed == len(executed)  # what the provider actually ran
    assert all((e.key.sequence, e.key.kind) <= stuck for e in faults.events)  # no later step was sent
    assert run.summary is None and run.update is None
    if isinstance(plan, SeededFaults):
        assert injected(faults) == ["B0 d1 request drop", "F2 d1 request drop", "F2 d2 reply drop", "F2 d3 request drop"]


def test_a_held_backward_arrives_after_the_next_forward_and_steps_once(site, certs, reference):
    faults = FaultInjector(ScheduledFaults({(REQ, B, 1, 1): Fault(Action.HOLD, until=(F, 2))}))
    policy = RetryPolicy(max_sends=3, step_deadline=30.0, rpc_timeout=1.0, initial_backoff=0.01, max_backoff=0.05)
    timeline: list[tuple[str, int, int]] = []
    run = transport_turn(
        site, certs, policy=policy, faults=faults, observer=lambda kind, seq: timeline.append((kind, seq, len(faults.events)))
    )

    index = {(label(e), e.note): e.index for e in faults.events}
    held, released = index[("B1 d1 request hold", "held")], index[("B1 d1 request hold", "released")]
    resent, forward_two = index[("B1 d2 request none", "")], index[("F2 d1 reply none", "")]
    assert held < resent < forward_two < released  # the original arrived after the next Forward
    after_release = [e for e in faults.events if e.index > released and (e.key.kind, e.key.sequence, e.delivery) == (B, 1, 1)]
    assert after_release[0].direction is REP and after_release[0].note in ("", "rejected: FAILED_PRECONDITION")
    backward_one = [(kind, seq, at) for kind, seq, at in timeline if (kind, seq) == ("backward", 1)]
    assert len(backward_one) == 1 and resent < backward_one[0][2] <= forward_two  # stepped once, for the resend
    assert covered(faults) == {(REQ, Action.HOLD)}
    assert_parity(reference, run)


def test_plans_refuse_faults_a_unary_reply_cannot_have():
    with pytest.raises(ValueError, match="reply cannot be duplicate"):
        ScheduledFaults({(REP, F, 0, 1): Fault(Action.DUPLICATE)})
    with pytest.raises(ValueError, match="releases it"):
        Fault(Action.HOLD)
    with pytest.raises(ValueError, match="sum to at most 1"):
        SeededFaults(0, drop=0.6, delay=0.6)
    assert POLICY.max_sends == 3
