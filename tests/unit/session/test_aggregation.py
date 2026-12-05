"""Same-base synchronous Backbone averaging over the T5.1 ring (T5.2): aggregation correctness only.

Four hospitals train concurrently from one parent under reserved slot pairs (inst-1 -> inst-2 ->
inst-3 -> inst-4 -> inst-1, owner -> provider), and a `SyncBackboneFedAvg` window merges their updates.
Accuracy is not measured here; T2.1's result stays attached to the revision it was measured at.
"""

import itertools
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from session_world import HOSPITALS, RUN, SETTINGS, FakeClock, build_world

from coordinator.control.memory import MemoryCluster
from coordinator.control.records import AttemptRef, AttemptStatus, Publication, Verdict
from coordinator.control.slots import MemorySlotLedger
from coordinator.engine.manifest import Contribution
from coordinator.engine.randomness import ROUND_V1
from coordinator.policy.fedavg import WEIGHTING
from coordinator.policy.spec import SyncFedAvgPolicy
from coordinator.policy.window import Screen, WindowState
from coordinator.session.aggregation import SyncBackboneFedAvg
from coordinator.session.concurrent import round_assignments, run_concurrently
from coordinator.session.driver import SessionError, session_manifest
from coordinator.session.payload import read_backbone, read_update, update_bytes
from experiments.distributed.sync_backbone_avg import average_backbone_deltas

BUDGET = 4
DEADLINE = 60.0


@pytest.fixture(scope="module")
def certs(tmp_path_factory, make_certs):
    return make_certs(tmp_path_factory.mktemp("certs"), *(arg for site in HOSPITALS for arg in ("--site", site)))


@pytest.fixture
def world_of(tmp_path, provisioned_data_dir, certs):
    made = []

    def make(rounds: int = 1, floor: int = 3, policy: str | None = None):
        """The control store's clock is a `FakeClock` (`world.clock`): window deadlines run on it."""
        key = policy or SyncFedAvgPolicy(WEIGHTING, floor, DEADLINE).key
        clock = FakeClock()
        control = MemoryCluster(frozenset(HOSPITALS), clock=clock).connect()
        made.append(build_world(tmp_path / f"session{len(made)}", provisioned_data_dir, certs, control, rounds, budget=BUDGET, policy=key))
        made[-1].clock = clock
        return made[-1]

    yield make
    for world in made:
        world.close()


def train_round(world, round_number: int) -> dict:
    """Owner id -> its attempt, all four trained concurrently from the head."""
    attempts = run_concurrently(world.driver, MemorySlotLedger(), round_assignments(world.driver, round_number), ttl=120)
    assert [a.error for a in attempts] == [""] * 4 and all(a.completed for a in attempts)
    return {a.assignment.owner_id: a for a in attempts}


def window(world, attempts: dict) -> SyncBackboneFedAvg:
    return SyncBackboneFedAvg.open(world.driver, [attempts[o].assignment for o in sorted(attempts)])


def offer(aggregation: SyncBackboneFedAvg, attempt):
    return aggregation.offer(attempt.assignment, attempt.result, attempt.payload)


def backbone_at(world, version: int) -> dict:
    record = world.control.version(RUN, version)
    return read_backbone(world.artifacts.read(record.artifact.digest), RUN, version)


def update_of(attempt) -> dict:
    return read_update(attempt.payload, attempt.assignment.contribution_id).state_dict


def expected_weights(attempts: list) -> dict[str, float]:
    """The declared rule, computed independently of `contribution_weights`."""
    if WEIGHTING == "samples":
        total = sum(a.result.summary.num_samples for a in attempts)
        return {a.assignment.owner_id: a.result.summary.num_samples / total for a in attempts}
    return {a.assignment.owner_id: 1 / len(attempts) for a in attempts}


def assert_merge_of(world, version: int, outcome, parent: dict, attempts: list) -> None:
    """The published Backbone is T2.1's delta average of exactly these updates, with the declared weights."""
    weights = dict(outcome.weights)
    assert weights == pytest.approx(expected_weights(attempts), abs=1e-12)
    reference = average_backbone_deltas(parent, {a.assignment.owner_id: (update_of(a), weights[a.assignment.owner_id]) for a in attempts})
    merged = backbone_at(world, version)
    assert list(merged) == list(reference) and all(torch.equal(merged[name], reference[name]) for name in reference)


def settled_private(world) -> dict[str, dict[str, str]]:
    return {h: world.hospitals[h].reconcile(world.control) for h in HOSPITALS}


def test_four_concurrent_owners_merge_into_one_version_whatever_the_delivery_order(world_of):
    world = world_of()
    parent = backbone_at(world, 0)
    attempts = train_round(world, 1)
    windows = {order: window(world, attempts) for order in itertools.permutations(HOSPITALS)}  # all on v0's one window
    for order, aggregation in windows.items():
        for owner in order:
            assert offer(aggregation, attempts[owner]).counted
    outcomes = {order: aggregation.outcome for order, aggregation in windows.items()}

    first = outcomes[HOSPITALS]
    assert {o.state for o in outcomes.values()} == {WindowState.PUBLISHED}
    assert {o.version for o in outcomes.values()} == {first.version}  # every order: the same publication
    head = world.control.head(RUN)
    assert (head.version, head.parent, world.control.version(RUN, 2)) == (1, 0, None)  # one transition
    assert head == first.version and head.consumed == tuple(attempts[o].assignment.contribution_id for o in HOSPITALS)
    assert_merge_of(world, 1, first, parent, [attempts[o] for o in HOSPITALS])

    assert {h: world.control.cursor(RUN, h) for h in HOSPITALS} == dict.fromkeys(HOSPITALS, BUDGET)  # one advance each
    assert {world.control.attempt(RUN, AttemptRef(f"r1-{h}", 1)).status for h in HOSPITALS} == {AttemptStatus.COMMITTED}
    assert settled_private(world) == {h: {attempts[h].assignment.contribution_id: "promoted"} for h in HOSPITALS}
    promoted = {h: world.hospitals[h].committed_fingerprint() for h in HOSPITALS}
    assert promoted == {h: attempts[h].result.private_digest for h in HOSPITALS}  # each its own Head/Tail
    assert len(set(promoted.values())) == 4


def test_the_deadline_publishes_a_partial_cohort_and_leaves_the_excluded_owner_untouched(world_of):
    world = world_of(rounds=2)
    first = train_round(world, 1)
    aggregation = window(world, first)
    for owner in HOSPITALS:
        offer(aggregation, first[owner])
    settled_private(world)
    kept_private, kept_cursor = world.hospitals["inst-4"].committed_fingerprint(), world.control.cursor(RUN, "inst-4")

    parent, clock = backbone_at(world, 1), world.clock
    second = train_round(world, 2)
    aggregation = window(world, second)
    for owner in ("inst-3", "inst-1", "inst-2"):
        assert offer(aggregation, second[owner]).verdict is Screen.ACCEPTED
    assert aggregation.close_if_due() is None and aggregation.window.state is WindowState.OPEN
    clock.advance(DEADLINE)
    outcome = aggregation.close_if_due()
    assert (outcome.state, outcome.closure, outcome.excluded) == (WindowState.PUBLISHED, "deadline", ("inst-4",))
    assert (outcome.version.version, outcome.version.parent) == (2, 1)
    assert outcome.included == tuple(second[o].assignment.contribution_id for o in ("inst-1", "inst-2", "inst-3"))
    assert_merge_of(world, 2, outcome, parent, [second[o] for o in ("inst-1", "inst-2", "inst-3")])
    assert world.control.attempt(RUN, AttemptRef("r2-inst-4", 1)).status is AttemptStatus.ABORTED

    control_before, head_before = world.control.snapshot(), world.control.head(RUN)
    late = offer(aggregation, second["inst-4"])
    assert late.verdict is Screen.LATE
    assert world.control.snapshot() == control_before and world.control.head(RUN) == head_before

    cursors = {h: world.control.cursor(RUN, h) for h in HOSPITALS}
    assert cursors == {"inst-1": 2 * BUDGET, "inst-2": 2 * BUDGET, "inst-3": 2 * BUDGET, "inst-4": kept_cursor}
    settled = settled_private(world)
    assert settled["inst-4"] == {second["inst-4"].assignment.contribution_id: "discarded"}
    assert world.hospitals["inst-4"].committed_fingerprint() == kept_private
    for owner in ("inst-1", "inst-2", "inst-3"):
        assert settled[owner] == {second[owner].assignment.contribution_id: "promoted"}
        assert world.hospitals[owner].committed_fingerprint() == second[owner].result.private_digest


def test_below_the_floor_nothing_is_published_and_every_pinned_attempt_is_aborted(world_of):
    world = world_of()
    clock = world.clock
    attempts = train_round(world, 1)
    aggregation = window(world, attempts)
    offer(aggregation, attempts["inst-1"])
    offer(aggregation, attempts["inst-2"])
    clock.advance(DEADLINE)
    outcome = aggregation.close_if_due()
    assert (outcome.state, outcome.closure, outcome.version, outcome.included) == (WindowState.ABANDONED, "below_floor", None, ())
    assert world.control.head(RUN).version == 0
    assert {world.control.attempt(RUN, AttemptRef(f"r1-{h}", 1)).status for h in HOSPITALS} == {AttemptStatus.ABORTED}
    assert offer(aggregation, attempts["inst-3"]).verdict is Screen.LATE
    assert {h: world.control.cursor(RUN, h) for h in HOSPITALS} == dict.fromkeys(HOSPITALS, 0)
    assert settled_private(world) == {h: {attempts[h].assignment.contribution_id: "discarded"} for h in HOSPITALS}
    assert {world.hospitals[h].committed_fingerprint() for h in HOSPITALS} == {None}


def test_an_identical_redelivery_returns_the_recorded_outcome(world_of):
    world = world_of()
    attempts = train_round(world, 1)
    aggregation = window(world, attempts)
    assert offer(aggregation, attempts["inst-1"]).verdict is Screen.ACCEPTED
    control_before = world.control.snapshot()
    again = offer(aggregation, attempts["inst-1"])
    assert (again.verdict, again.state, again.committed_in) == (Screen.ALREADY, WindowState.OPEN, None)
    assert world.control.snapshot() == control_before

    last = [offer(aggregation, attempts[o]) for o in HOSPITALS[1:]][-1]
    assert (last.verdict, last.state, last.committed_in) == (Screen.ACCEPTED, WindowState.PUBLISHED, 1)
    control_after = world.control.snapshot()
    after = offer(aggregation, attempts["inst-1"])
    assert (after.verdict, after.state, after.committed_in) == (Screen.ALREADY, WindowState.PUBLISHED, 1)
    assert world.control.snapshot() == control_after


def test_a_conflicting_or_second_attempt_is_never_counted_twice(world_of):
    world = world_of()
    parent = backbone_at(world, 0)
    attempts = train_round(world, 1)
    aggregation = window(world, attempts)
    original = attempts["inst-1"]
    offer(aggregation, original)
    control_before, artifacts_before = world.control.snapshot(), world.artifacts.digests()[0].keys()

    conflicting = aggregation.offer(original.assignment, replace(original.result, private_digest="0" * 64), original.payload)
    second = replace(original.assignment, attempt=2)
    resent = update_bytes(second.contribution_id, read_update(original.payload, original.assignment.contribution_id))
    second_attempt = aggregation.offer(second, replace(original.result, assignment=second), resent)
    assert (conflicting.verdict, second_attempt.verdict) == (Screen.CONFLICT, Screen.NOT_ELIGIBLE)
    assert world.control.snapshot() == control_before and world.artifacts.digests()[0].keys() == artifacts_before

    for owner in HOSPITALS[1:]:
        offer(aggregation, attempts[owner])
    head = world.control.head(RUN)
    assert head.consumed == tuple(attempts[o].assignment.contribution_id for o in HOSPITALS)  # inst-1 once, attempt 1
    assert sorted(head.accepted) == [AttemptRef(f"r1-{o}", 1) for o in HOSPITALS]
    assert_merge_of(world, 1, aggregation.outcome, parent, [attempts[o] for o in HOSPITALS])


def test_a_delayed_coordinator_adopts_the_recorded_cohort_and_a_stale_parent_cannot_publish(world_of):
    """Two coordinators on v0's one durable window: the late one cannot freeze or publish another cohort."""
    world = world_of()
    clock = world.clock
    parent = backbone_at(world, 0)
    attempts = train_round(world, 1)
    delayed, current = window(world, attempts), window(world, attempts)
    assert delayed.record == current.record  # reopening is ALREADY: the same terms, the same deadline
    for owner in ("inst-1", "inst-2", "inst-3"):
        assert offer(delayed, attempts[owner]).verdict is Screen.ACCEPTED
    for owner in HOSPITALS:
        offer(current, attempts[owner])
    head = world.control.head(RUN)
    assert (head.version, current.outcome.state, current.record.closure) == (1, WindowState.PUBLISHED, "complete")

    control_before = world.control.snapshot()
    clock.advance(DEADLINE)
    outcome = delayed.close_if_due()  # it would close with three at the deadline; the store froze four
    assert (outcome.state, outcome.closure, outcome.version) == (WindowState.PUBLISHED, "complete", head)
    assert world.control.snapshot() == control_before and world.control.version(RUN, 2) is None

    three = [attempts[o] for o in ("inst-1", "inst-2", "inst-3")]
    stale = Publication(
        run_id=RUN, parent_version=0, new_version=1,
        accepted=tuple(sorted(AttemptRef(a.assignment.task_id, 1) for a in three)),
        consumed=tuple(a.assignment.contribution_id for a in three), artifact=head.artifact,
        cursors=tuple(sorted((a.assignment.owner_id, BUDGET) for a in three)),
    )  # fmt: skip
    assert world.control.publish(world.driver.fence, stale).verdict is Verdict.PARENT_MOVED
    assert world.control.snapshot() == control_before and world.control.head(RUN) == head
    assert_merge_of(world, 1, current.outcome, parent, [attempts[o] for o in HOSPITALS])


def test_a_successor_keeps_the_original_deadline_and_the_accepted_cohort(world_of):
    """The leader dies with the window open: a successor neither resets nor extends it (T5.3)."""
    world = world_of()
    clock, cluster = world.clock, world.control.cluster
    attempts = train_round(world, 1)
    first = window(world, attempts)
    for owner in ("inst-1", "inst-2", "inst-3"):
        offer(first, attempts[owner])
    clock.advance(40)  # 20 s of the 60 s window left
    cluster.expire_leader()
    successor = replace(world.driver, fence=cluster.connect().acquire_leadership("inst-1"), trace=[])

    recovered = SyncBackboneFedAvg.recover(successor, 0)
    assert recovered.remaining == 20 and recovered.window.accepted_ids == tuple(attempts[o].assignment.contribution_id for o in ("inst-1", "inst-2", "inst-3"))
    reopened = SyncBackboneFedAvg.open(successor, [attempts[o].assignment for o in HOSPITALS])
    assert reopened.record == first.record and reopened.remaining == 20  # opening again does not reset the deadline
    assert recovered.close_if_due() is None
    clock.advance(20)
    outcome = recovered.close_if_due()
    assert (outcome.state, outcome.closure, outcome.excluded, outcome.version.version) == (WindowState.PUBLISHED, "deadline", ("inst-4",), 1)
    assert outcome.version.published_by == ("inst-1", successor.fence.epoch)


def test_concurrent_training_needs_batch_v2():
    legacy = session_manifest(RUN, HOSPITALS, replace(SETTINGS, randomness=ROUND_V1))
    ledger = MemorySlotLedger()
    with pytest.raises(SessionError, match="batch-v2"):
        run_concurrently(SimpleNamespace(manifest=legacy), ledger, [], ttl=60)
    assert ledger.snapshot() == {"records": {}, "completed": {}}


def test_each_policy_keeps_its_own_publication_path(world_of):
    sequential = world_of(policy="sequential")
    assignments = round_assignments(sequential.driver, 1)
    with pytest.raises(SessionError, match="not synchronous averaging"):
        SyncBackboneFedAvg.open(sequential.driver, assignments)

    synchronous = world_of()
    contribution = Contribution(round_assignments(synchronous.driver, 1)[0], "a" * 64, "b" * 64, BUDGET, 16)
    with pytest.raises(SessionError, match="published by its window"):
        synchronous.driver.publish_admitted(contribution, None)
    assert synchronous.control.head(RUN).version == 0
