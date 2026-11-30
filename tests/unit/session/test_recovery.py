"""Successor recovery from records (C5), with the predecessor's driver object lost in process.

The predecessor stops at an exact point (an observer raises `CoordinatorStopped` there, so nothing after
it runs) and its leadership ends without resignation (`expire_leader`: the lease lapses). A successor
with a fresh fence and a new `SessionDriver` recovers from the control store, the C4 artifacts and the
hospitals' local checkpoints. Both control backends; the process-kill variant on etcd is
`test_coordinator_death.py`.
"""

import os

import pytest
from session_world import (
    BUDGET,
    HOSPITALS,
    RUN,
    World,
    build_world,
    final_state,
    reference_session,
    successor,
)

from coordinator.control.memory import MemoryCluster
from coordinator.control.records import AttemptRef, AttemptStatus, StaleLeader
from coordinator.engine.staging import UNKNOWN, committed
from coordinator.session.driver import SessionDriver
from coordinator.session.recovery import Resolution, recover

NEEDS_ETCD = pytest.mark.skipif(not os.environ.get("MEDWEAVE_ETCD_BIN"), reason="needs MEDWEAVE_ETCD_BIN")
TASK = "r2-inst-2"  # inst-2 has a committed checkpoint from round 1, base 5, cursor 2
OWNER = "inst-2"


class CoordinatorStopped(Exception):
    pass


@pytest.fixture(scope="module")
def certs(tmp_path_factory, make_certs):
    return make_certs(tmp_path_factory.mktemp("certs"), *(arg for site in HOSPITALS for arg in ("--site", site)))


@pytest.fixture(params=["memory", pytest.param("etcd", marks=NEEDS_ETCD)])
def backend(request):
    if request.param == "memory":
        return MemoryCluster(frozenset(HOSPITALS))
    return request.getfixturevalue("etcd_namespace")(HOSPITALS)


@pytest.fixture
def stopped(tmp_path, provisioned_data_dir, certs, backend):
    """`stopped(point, task)`: a 2-round session whose coordinator stops at `point` of `task`'s first attempt."""
    worlds: list[World] = []

    def make(point: str, task: str = TASK) -> World:
        world = build_world(tmp_path / "session", provisioned_data_dir, certs, backend.connect(), rounds=2)
        worlds.append(world)

        def stop(assignment, _):
            if (assignment.task_id, assignment.attempt) == (task, 1) and world.driver.fence == world.driver.control.leader():
                raise CoordinatorStopped(point)

        def remember(assignment, _):
            if assignment.task_id == task:
                world.committed_at_assignment = world.hospitals[assignment.owner_id].committed_fingerprint()

        world.observer.on("assigned", remember)
        world.observer.on(point, stop)
        with pytest.raises(CoordinatorStopped):
            world.driver.run()
        backend.expire_leader()  # no resignation: the lease lapses
        return world

    yield make
    for world in worlds:
        world.close()


def takeover(world: World, backend) -> SessionDriver:
    driver = successor(world, backend.connect(), "inst-1")
    assert driver.fence.generation == world.driver.fence.generation and driver.fence.epoch == world.driver.fence.epoch + 1
    return driver


def recover_twice(world: World, backend, driver: SessionDriver):
    first = recover(driver)
    after = driver.control.snapshot()
    again = SessionDriver(driver.plan, driver.manifest, backend.connect(), driver.fence, driver.artifacts, driver.hospitals, driver.events)
    second = recover(again)
    assert again.control.snapshot() == after  # the second recovery writes nothing
    assert (second.resolution, second.resume_index, second.settled) == (Resolution.COMMITTED, first.resume_index, {h: {} for h in HOSPITALS})
    return first, again


def staged_and_trained(world: World, task: str) -> tuple[int, int]:
    log = world.observer.log
    return (sum(1 for p, a, _ in log if p == "owner-staged" and a.task_id == task), sum(1 for p, a, _ in log if p == "published" and a.task_id == task))


def test_before_commit_the_successor_adopts_the_admitted_contribution(stopped, backend, tmp_path, provisioned_data_dir):
    world = stopped("admitted")
    old = world.driver.fence
    owner, contribution_id = world.hospitals[OWNER], f"{RUN}/{TASK}/1"
    committed_before = world.committed_at_assignment
    driver = takeover(world, backend)
    control = driver.control

    assert control.attempt(RUN, AttemptRef(TASK, 1)).status is AttemptStatus.ADMITTED and control.head(RUN).version == 5
    assert (control.cursor(RUN, OWNER), owner.committed_fingerprint(), control.outcome(contribution_id, "5")) == (BUDGET, committed_before, UNKNOWN)
    assert owner.checkpoints.find(contribution_id) is not None  # staged, not promoted

    admitted = control.admitted(RUN, contribution_id)
    late = backend.connect()
    before = control.snapshot()
    with pytest.raises(StaleLeader):  # the old leader's publish, delayed until after the takeover
        from coordinator.session.driver import sequential_publication

        late.publish(old, sequential_publication(admitted.contribution, admitted.evidence))
    assert control.snapshot() == before

    first, again = recover_twice(world, backend, driver)
    assert (first.resolution, first.published, first.resume_index) == (Resolution.ADOPTED, 6, 6)
    assert first.settled[OWNER] == {contribution_id: "promoted"}
    version = control.version(RUN, 6)
    assert (version.parent, version.consumed, version.cursors, version.published_by) == (5, (contribution_id,), ((OWNER, 2 * BUDGET),), ("inst-1", driver.fence.epoch))
    assert control.outcome(contribution_id, "5") == committed(6) and owner.checkpoints.committed_from().version == 6

    again.run(first.resume_index)
    assert staged_and_trained(world, TASK) == (1, 1)  # trained once (by the predecessor), published once (by the successor)
    assert final_state(world) == reference_session(tmp_path / "reference", provisioned_data_dir, rounds=2)


def test_after_commit_the_successor_promotes_and_continues_with_the_next_task(stopped, backend, tmp_path, provisioned_data_dir):
    world = stopped("published")
    owner, contribution_id = world.hospitals[OWNER], f"{RUN}/{TASK}/1"
    committed_before = world.committed_at_assignment
    driver = takeover(world, backend)
    control = driver.control
    assert control.head(RUN).version == 6 and control.outcome(contribution_id, "5") == committed(6)
    assert owner.committed_fingerprint() == committed_before  # behind the store, never ahead
    replay = control.version(RUN, 6)

    first, again = recover_twice(world, backend, driver)
    assert (first.resolution, first.published, first.resume_index) == (Resolution.COMMITTED, None, 6)
    assert first.settled[OWNER] == {contribution_id: "promoted"} and owner.checkpoints.committed_from().version == 6
    assert control.version(RUN, 6) == replay

    again.run(first.resume_index)
    assert staged_and_trained(world, TASK) == (1, 1)  # never trained or published a second time
    assert control.attempt(RUN, AttemptRef(TASK, 2)) is None
    assert final_state(world) == reference_session(tmp_path / "reference", provisioned_data_dir, rounds=2)


def test_an_admitted_contribution_whose_owner_lost_its_staged_state_is_run_again(stopped, backend, tmp_path, provisioned_data_dir):
    world = stopped("admitted")
    world.hospitals[OWNER].checkpoints.find(f"{RUN}/{TASK}/1").path.unlink()  # private state lost with the old attempt
    driver = takeover(world, backend)
    report = recover(driver)
    assert (report.resolution, report.resume_index, report.detail) == (Resolution.RERUN, 5, "owner cannot show its staged state")
    driver.run(report.resume_index)
    control = driver.control
    first, second = (control.attempt(RUN, AttemptRef(TASK, n)) for n in (1, 2))
    assert (first.status, second.status, second.committed_in, second.assignment.lease_epoch) == (
        AttemptStatus.SUPERSEDED, AttemptStatus.COMMITTED, 6, driver.fence.epoch,
    )  # fmt: skip
    assert (first.assignment.sampler_cursor, first.assignment.learning_rate) == (second.assignment.sampler_cursor, second.assignment.learning_rate)
    assert final_state(world) == reference_session(tmp_path / "reference", provisioned_data_dir, rounds=2)


def test_an_open_attempt_is_ambiguous_and_runs_again_under_the_new_epoch(stopped, backend, tmp_path, provisioned_data_dir):
    world = stopped("provided")
    driver = takeover(world, backend)
    report = recover(driver)
    assert (report.resolution, report.resume_index, report.frontier.status) == (Resolution.RERUN, 5, AttemptStatus.OPEN)
    driver.run(report.resume_index)
    control = driver.control
    assert control.attempt(RUN, AttemptRef(TASK, 1)).status is AttemptStatus.SUPERSEDED
    assert control.attempt(RUN, AttemptRef(TASK, 2)).committed_in == 6
    assert final_state(world) == reference_session(tmp_path / "reference", provisioned_data_dir, rounds=2)
