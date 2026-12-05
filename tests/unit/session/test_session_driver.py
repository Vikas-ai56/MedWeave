"""The cursor-driven session driver (T4.2) over real loopback mutual TLS, temporary hospital artifact
regions and both control backends: in memory, and the C2 five-voter etcd cluster (needs
MEDWEAVE_ETCD_BIN). Every session is compared with the same logical tasks chained in process.
"""

import os

import pytest
from session_world import (
    BASE_RATE,
    BUDGET,
    HOSPITALS,
    RUN,
    World,
    build_world,
    final_state,
    plan,
    reference_session,
)

from coordinator.control.memory import MemoryCluster
from coordinator.control.records import AttemptRef, AttemptStatus, Verdict
from coordinator.engine.staging import ABORTED, UNKNOWN, committed
from coordinator.session.driver import logical_tasks

NEEDS_ETCD = pytest.mark.skipif(not os.environ.get("MEDWEAVE_ETCD_BIN"), reason="needs MEDWEAVE_ETCD_BIN")


@pytest.fixture(scope="module")
def certs(tmp_path_factory, make_certs):
    return make_certs(tmp_path_factory.mktemp("certs"), *(arg for site in HOSPITALS for arg in ("--site", site)))


@pytest.fixture(params=["memory", pytest.param("etcd", marks=NEEDS_ETCD)])
def control(request):
    if request.param == "memory":
        return MemoryCluster(frozenset(HOSPITALS)).connect()
    assert len(request.getfixturevalue("etcd_cluster").running()) == 5
    return request.getfixturevalue("etcd_namespace")(HOSPITALS).connect()


@pytest.fixture
def session(tmp_path, provisioned_data_dir, certs, control):
    worlds: list[World] = []

    def make(rounds: int) -> World:
        worlds.append(build_world(tmp_path / "session", provisioned_data_dir, certs, control, rounds))
        return worlds[-1]

    yield make
    for world in worlds:
        world.close()


def kinds(world: World, task_id: str) -> list[tuple[str, int | None]]:
    return [(event.kind, event.attempt) for event in world.driver.trace if event.task_id == task_id]


def test_an_uninterrupted_session_matches_the_in_process_reference(session, tmp_path, provisioned_data_dir):
    world = session(rounds=2)
    world.driver.run()
    assert final_state(world) == reference_session(tmp_path / "reference", provisioned_data_dir, rounds=2)
    tasks = logical_tasks(plan(2))
    assigned = [e for e in world.driver.trace if e.kind == "assigned"]
    assert [(e.task_id, e.attempt, e.base_version, e.cursor) for e in assigned] == [
        (t.task_id, 1, str(i), BUDGET * (t.round_number - 1)) for i, t in enumerate(tasks)
    ]
    assert [e.version for e in world.driver.trace if e.kind == "published"] == list(range(1, 9))
    assert {e.kind for e in world.driver.trace} == {"assigned", "admitted", "published", "settled"}


def test_admission_alone_leaves_the_cursor_and_the_private_checkpoint_unchanged(session):
    world = session(rounds=1)
    before, at_admission = {}, []

    def remember(assignment, _):
        before[assignment.contribution_id] = world.hospitals[assignment.owner_id].committed_fingerprint()

    def check(assignment, contribution):
        owner = world.hospitals[assignment.owner_id]
        at_admission.append((
            world.control.cursor(RUN, assignment.owner_id) == assignment.sampler_cursor,
            owner.committed_fingerprint() == before[assignment.contribution_id],
            owner.checkpoints.find(assignment.contribution_id) is not None,
            world.control.outcome(assignment.contribution_id, assignment.base_version) == UNKNOWN,
            world.control.head(RUN).version == int(assignment.base_version),
        ))  # fmt: skip

    world.observer.on("assigned", remember)
    world.observer.on("admitted", check)
    world.driver.run()
    assert at_admission == [(True, True, True, True, True)] * len(HOSPITALS)
    assert all(world.hospitals[h].committed_fingerprint() is not None and not world.hospitals[h].checkpoints.pending() for h in HOSPITALS)


def test_learning_rates_come_from_the_logical_turn_index():
    tasks = logical_tasks(plan(3))
    schedule = plan(3).schedule
    assert [t.learning_rate for t in tasks] == [BASE_RATE * schedule.factor(i) for i in range(12)]
    assert len({t.learning_rate for t in tasks}) > 6  # warm-up then cosine: the rate moves turn by turn
    assert [t.task_id for t in tasks[:5]] == ["r1-inst-1", "r1-inst-2", "r1-inst-3", "r1-inst-4", "r2-inst-1"]


def test_a_provider_lost_after_the_owner_staged_is_retried_from_committed_state(session, tmp_path, provisioned_data_dir):
    """The decisive regression: provider loss between private staging and publication."""
    world = session(rounds=2)
    control, owner, task = world.control, world.hospitals["inst-4"], "r1-inst-4"
    held = {}

    def lose_provider_after_staging(assignment, result):
        if (assignment.task_id, assignment.attempt) == (task, 1):  # the update exists but never reaches the leader
            provider = world.hospitals[assignment.provider_id]
            held.update(assignment=assignment, result=result, payload=provider.deliver_update(assignment))
            held["staged"] = [p.contribution_id for p in owner.checkpoints.pending()]
            provider.lose()

    def deliver_the_old_reply_late(assignment, _):
        if (assignment.task_id, assignment.attempt) == (task, 2):  # both attempts are staged now
            before = control.snapshot()
            held["late"] = world.driver.offer(held["assignment"], held["result"], held["payload"])
            held["late_changed_nothing"] = control.snapshot() == before
            held["both_staged"] = sorted(p.contribution_id for p in owner.checkpoints.pending())

    def provider_returns(assignment, _):
        if assignment.task_id == task:
            world.hospitals["inst-1"].restore()

    world.observer.on("staged", lose_provider_after_staging)
    world.observer.on("staged", deliver_the_old_reply_late)
    world.observer.on("published", provider_returns)
    world.driver.run()

    first, second = (control.attempt(RUN, AttemptRef(task, n)) for n in (1, 2))
    a1, a2 = first.assignment, second.assignment
    assert held["staged"] == [a1.contribution_id]
    assert (a1.provider_id, a2.provider_id) == ("inst-1", "inst-2")  # reassign_peer: next reachable after inst-1
    same = ("round_number", "owner_id", "base_version", "sampler_cursor", "learning_rate", "work_budget", "lease_epoch")
    assert all(getattr(a1, name) == getattr(a2, name) for name in same) and (a1.base_version, a1.sampler_cursor) == ("3", 0)
    loaded = world.observer.seen("owner-loaded", task)
    assert loaded[1] == loaded[2] and loaded[1] != held["result"].private_digest  # committed state, not the staged one
    backbone = world.observer.seen("provider-loaded", task)
    assert backbone[1] == backbone[2]

    assert held["late"].verdict is Verdict.SUPERSEDED and held["late_changed_nothing"]
    assert held["both_staged"] == sorted([a1.contribution_id, a2.contribution_id])
    assert (first.status, second.status, second.committed_in) == (AttemptStatus.SUPERSEDED, AttemptStatus.COMMITTED, 4)
    assert control.outcome(a1.contribution_id, "3") == ABORTED and control.outcome(a2.contribution_id, "3") == committed(4)
    assert kinds(world, task) == [
        ("assigned", 1), ("provider-lost", 1), ("assigned", 2), ("refused", 1), ("admitted", 2), ("published", 2), ("settled", 2),
    ]  # fmt: skip
    settled = next(e for e in world.driver.trace if e.kind == "settled" and e.task_id == task)
    assert settled.detail == f"{a1.contribution_id}: discarded, {a2.contribution_id}: promoted"

    after = control.snapshot()
    assert world.driver.offer(a1, held["result"], held["payload"]).verdict is Verdict.SUPERSEDED  # later still
    assert control.snapshot() == after
    inst4 = [dict(control.version(RUN, v).cursors).get("inst-4") for v in range(1, 9)]
    assert [c for c in inst4 if c is not None] == [BUDGET, 2 * BUDGET]  # exactly one advance per committed task
    assert [e.owner_id for e in world.driver.trace if e.kind == "rejoined"] == ["inst-1"]
    assert final_state(world) == reference_session(tmp_path / "reference", provisioned_data_dir, rounds=2)


def test_a_provider_lost_mid_turn_leaves_nothing_staged_and_the_task_is_reassigned(session, tmp_path, provisioned_data_dir):
    world = session(rounds=1)
    task = "r1-inst-4"

    def lose_before_the_first_step(assignment, _):
        if (assignment.task_id, assignment.attempt) == (task, 1):
            world.hospitals[assignment.provider_id].lose()

    def provider_returns(assignment, _):
        if assignment.task_id == task:
            world.hospitals["inst-1"].restore()

    world.observer.on("provided", lose_before_the_first_step)
    world.observer.on("published", provider_returns)
    world.driver.run()

    lost = next(e for e in world.driver.trace if e.kind == "provider-lost")
    assert (lost.task_id, lost.attempt, lost.provider_id) == (task, 1, "inst-1") and "UNAVAILABLE" in lost.detail
    assert world.observer.seen("owner-staged", task).keys() == {2}  # the failed attempt staged nothing
    assert kinds(world, task) == [("assigned", 1), ("provider-lost", 1), ("assigned", 2), ("admitted", 2), ("published", 2), ("settled", 2)]
    assert final_state(world) == reference_session(tmp_path / "reference", provisioned_data_dir, rounds=1)


def test_an_owner_lost_after_staging_is_deferred_and_rejoins_at_the_next_round(session, tmp_path, provisioned_data_dir):
    world = session(rounds=3)
    control, owner, task = world.control, world.hospitals["inst-2"], "r2-inst-2"
    seen = {}

    def lose_owner_before_it_reports(assignment, pending):
        if assignment.task_id == task:
            seen["committed_before"] = owner.committed_fingerprint()
            owner.lose()

    def back_mid_round(assignment, _):
        if assignment.task_id == "r2-inst-3":
            owner.restore()  # reachable again, but it rejoins only at the round boundary

    def end_of_round_two(assignment, _):
        if assignment.task_id == "r2-inst-4":
            seen.update(
                up=owner.up, away="inst-2" in world.driver.away, staged=[p.contribution_id for p in owner.checkpoints.pending()],
                committed=owner.committed_fingerprint(), cursor=control.cursor(RUN, "inst-2"),
            )  # fmt: skip

    world.observer.on("owner-staged", lose_owner_before_it_reports)
    world.observer.on("assigned", back_mid_round)
    world.observer.on("published", end_of_round_two)
    world.driver.run()

    lost = f"{RUN}/{task}/1"
    assert kinds(world, task) == [("assigned", 1), ("owner-lost", 1), ("deferred", None)]
    assert control.attempt(RUN, AttemptRef(task, 1)).status is AttemptStatus.ABORTED and control.outcome(lost, "5") == ABORTED
    committed_before = seen.pop("committed_before")
    assert committed_before is not None
    assert seen == {"up": True, "away": True, "staged": [lost], "committed": committed_before, "cursor": BUDGET}
    rejoined = next(e for e in world.driver.trace if e.kind == "rejoined")
    assert (rejoined.owner_id, rejoined.cursor, rejoined.detail) == ("inst-2", BUDGET, f"{lost}: discarded")
    order = [(e.kind, e.task_id or e.owner_id) for e in world.driver.trace if e.kind in ("rejoined", "assigned")]
    assert order.index(("rejoined", "inst-2")) == order.index(("assigned", "r3-inst-1")) - 1  # at the boundary

    rejoin = control.attempt(RUN, AttemptRef("r3-inst-2", 1)).assignment
    index = [t.task_id for t in logical_tasks(plan(3))].index("r3-inst-2")
    assert (rejoin.sampler_cursor, rejoin.learning_rate) == (BUDGET, BASE_RATE * plan(3).schedule.factor(index))  # not round-based
    assert final_state(world)["cursors"] == {"inst-1": 6, "inst-2": 4, "inst-3": 6, "inst-4": 6}
    assert final_state(world) == reference_session(tmp_path / "reference", provisioned_data_dir, rounds=3, skipped=frozenset({task}))


def test_an_owner_lost_after_reporting_is_published_and_promotes_when_it_returns(session, tmp_path, provisioned_data_dir):
    world = session(rounds=3)
    control, owner, task = world.control, world.hospitals["inst-2"], "r1-inst-2"
    seen = {}

    def lose_owner_after_admission(assignment, _):
        if assignment.task_id == task:
            owner.lose()

    def while_away(assignment, _):
        if assignment.task_id == "r2-inst-1":
            seen.update(provider=assignment.provider_id, committed=owner.committed_fingerprint(), cursor=control.cursor(RUN, "inst-2"))
            owner.restore()

    world.observer.on("admitted", lose_owner_after_admission)
    world.observer.on("published", while_away)
    world.driver.run()

    contribution = f"{RUN}/{task}/1"
    assert kinds(world, task) == [("assigned", 1), ("admitted", 1), ("published", 1), ("owner-lost", 1)]
    assert seen == {"provider": "inst-3", "committed": None, "cursor": BUDGET}  # behind the store while away, never ahead
    assert kinds(world, "r2-inst-2") == [("deferred", None)]
    rejoined = next(e for e in world.driver.trace if e.kind == "rejoined")
    assert (rejoined.owner_id, rejoined.cursor, rejoined.detail) == ("inst-2", BUDGET, f"{contribution}: promoted")
    assert control.outcome(contribution, "1") == committed(2)
    assert control.attempt(RUN, AttemptRef("r3-inst-2", 1)).assignment.sampler_cursor == BUDGET
    expected = reference_session(tmp_path / "reference", provisioned_data_dir, rounds=3, skipped=frozenset({"r2-inst-2"}))
    assert final_state(world) == expected
