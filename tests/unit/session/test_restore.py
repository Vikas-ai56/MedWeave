"""Disaster restore into a fresh generation, and hospitals reconciled with the restored history (C6).

Scenario: a 2-round session commits round 1 (v1..v4); the control history is snapshotted at v4; one
more task commits after the snapshot (r2-inst-1, as attempt 2 after a provider loss, v5); then the
control cluster is lost. Hospitals keep their state directories and the artifact regions survive, so
inst-1's private checkpoint and the v5 artifacts are ahead of the restored history.

The in-memory tests restore `MemoryCluster.backup()` and cover every reconciliation branch. The live
test takes a real etcd snapshot, stops the original five-voter cluster and restores the snapshot into a
new one (needs MEDWEAVE_ETCD_BIN).
"""

import os
from dataclasses import dataclass

import pytest
from session_world import (
    BUDGET,
    HOSPITALS,
    LEADER,
    RUN,
    World,
    build_world,
    final_state,
    plan,
    reference_session,
)

from coordinator.control.etcd_store import EtcdControlStore
from coordinator.control.fence import Fence, FenceCheck, check_fence
from coordinator.control.memory import MemoryCluster
from coordinator.control.records import (
    AttemptRef,
    Publication,
    StaleLeader,
    VersionRecord,
    WrongGeneration,
)
from coordinator.session.driver import SessionDriver, logical_tasks
from coordinator.session.hospital import Hospital
from coordinator.session.recovery import Resolution, recover
from coordinator.session.restore import (
    PrivateState,
    Reconcile,
    belongs,
    reconcile_restored,
)

NEEDS_ETCD = pytest.mark.skipif(not os.environ.get("MEDWEAVE_ETCD_BIN"), reason="needs MEDWEAVE_ETCD_BIN")
AHEAD_TASK, AHEAD_OWNER = "r2-inst-1", "inst-1"
POST_SNAPSHOT = f"{RUN}/{AHEAD_TASK}/2"
THREE_REGIONS = HOSPITALS[:3]  # exactly the durability threshold: losing one copy falls below it  # the post-snapshot commit, attempt 2 after a provider loss


@pytest.fixture(scope="module")
def certs(tmp_path_factory, make_certs):
    return make_certs(tmp_path_factory.mktemp("certs"), *(arg for site in HOSPITALS for arg in ("--site", site)))


@dataclass
class Lost:
    world: World
    old_fence: Fence
    v5: VersionRecord  # the post-snapshot version, as the lost cluster recorded it


def commit_round_one(world: World) -> None:
    world.driver.boundary()
    for task in logical_tasks(plan(2))[:4]:
        world.driver.run_task(task)


def commit_after_snapshot(world: World) -> VersionRecord:
    """r2-inst-1: the provider is lost after the owner staged, so attempt 2 commits v5."""

    armed = {"on": True}  # only in the lost history

    def lose_provider(assignment, _):
        if armed["on"] and (assignment.task_id, assignment.attempt) == (AHEAD_TASK, 1):
            world.hospitals[assignment.provider_id].lose()

    def provider_returns(assignment, _):
        if armed["on"] and assignment.task_id == AHEAD_TASK:
            world.hospitals["inst-2"].restore()

    world.observer.on("staged", lose_provider)
    world.observer.on("published", provider_returns)
    world.driver.run_task(logical_tasks(plan(2))[4])
    armed["on"] = False
    world.driver.away.clear()
    v5 = world.control.version(RUN, 5)
    assert v5.consumed == (POST_SNAPSHOT,) and world.hospitals[AHEAD_OWNER].checkpoints.committed_from().version == 5
    return v5


def restored_driver(world: World, control, fence: Fence) -> SessionDriver:
    """The restored generation's coordinator. Hospitals rejoin it with fresh serving state (new
    split-step providers and ports); their state directories, checkpoints and archives are kept."""
    for site_id, hospital in list(world.hospitals.items()):
        hospital.lose()
        world.hospitals[site_id] = Hospital(hospital.site, hospital.tls, hospital.settings, hospital.artifacts, hospital.policy, world.observer)
    old = world.driver
    driver = SessionDriver(old.plan, old.manifest, control, fence, world.artifacts, world.hospitals, world.observer)
    world.driver, world.control = driver, control
    return driver


def lose_memory_cluster(tmp_path, data_dir, certs) -> tuple[Lost, MemoryCluster]:
    cluster = MemoryCluster(frozenset(HOSPITALS))
    world = build_world(tmp_path / "session", data_dir, certs, cluster.connect(), rounds=2)
    commit_round_one(world)
    backup = cluster.backup()  # the snapshot, at v4
    v5 = commit_after_snapshot(world)
    return Lost(world, world.driver.fence, v5), MemoryCluster.restore(backup, "g2")


def old_publication(v5: VersionRecord) -> Publication:
    return Publication(RUN, v5.parent, v5.version, v5.accepted, v5.consumed, v5.artifact, v5.cursors)


def check_reconciliation_before_training(lost: Lost, driver: SessionDriver, expect_backup: bool):
    """Reconciliation reads only, detects inst-1 ahead before anything trains or promotes."""
    world, control = lost.world, driver.control
    events_before, before = len(world.observer.log), control.snapshot()
    report = reconcile_restored(driver)
    assert control.snapshot() == before and len(world.observer.log) == events_before  # no write, no training

    assert report.history.head == 4 and sorted(report.history.versions) == [0, 1, 2, 3, 4]
    assert all(len(regions) >= 3 for regions in (*report.history.versions.values(), *report.history.contributions.values()))
    assert lost.v5.artifact.digest in report.history.unreferenced  # the surviving v5 Backbone is not part of the history

    ahead = report.sites[AHEAD_OWNER].finding
    assert (ahead.state, ahead.committed.contribution_id, ahead.committed.version) == (PrivateState.AHEAD, POST_SNAPSHOT, 5)
    assert (ahead.latest.contribution_id, ahead.latest.version, ahead.restored_cursor) == (f"{RUN}/r1-inst-1/1", 1, BUDGET)
    assert (ahead.backup is not None) is expect_backup
    assert {s: o.action for s, o in report.sites.items() if s != AHEAD_OWNER} == dict.fromkeys(HOSPITALS[1:], Reconcile.KEEP)
    return report


def finish(driver: SessionDriver):
    first = recover(driver)
    assert (first.resolution, first.resume_index) == (Resolution.COMMITTED, 4)
    driver.run(first.resume_index)
    return first


def test_a_restored_history_rolls_a_site_back_to_its_verified_backup(tmp_path, provisioned_data_dir, certs):
    lost, restored = lose_memory_cluster(tmp_path, provisioned_data_dir, certs)
    control = restored.connect()
    fence = control.acquire_leadership(LEADER)  # the same hospital that led before the restore
    assert (fence.holder_id, fence.generation, lost.old_fence.generation) == (LEADER, "g2", "g1")
    before = control.snapshot()
    with pytest.raises(StaleLeader) as refused:
        control.publish(lost.old_fence, old_publication(lost.v5))
    assert refused.value.check is FenceCheck.WRONG_GENERATION and control.snapshot() == before

    driver = restored_driver(lost.world, control, fence)
    report = check_reconciliation_before_training(lost, driver, expect_backup=True)
    outcome = report.sites[AHEAD_OWNER]
    assert outcome.action is Reconcile.ROLL_BACK and outcome.reinstated is not None and len(outcome.quarantined) == 1
    assert [p.name for p in report.quarantined_archive[AHEAD_OWNER]] == ["2.pt"]  # the lost history's r2-inst-1/2 backup
    owner = lost.world.hospitals[AHEAD_OWNER]
    assert owner.checkpoints.committed_from().contribution_id == f"{RUN}/r1-inst-1/1"

    finish(driver)
    v5 = control.version(RUN, 5)
    assert v5.consumed == (f"{RUN}/{AHEAD_TASK}/1",) and v5.artifact.digest == lost.v5.artifact.digest  # same number, same bytes
    assert not belongs(control, RUN, outcome.quarantined[0])  # still not this history's commit
    assert final_state(lost.world) == reference_session(tmp_path / "reference", provisioned_data_dir, rounds=2)


def test_without_a_backup_the_site_is_blocked_and_its_cursor_stays(tmp_path, provisioned_data_dir, certs):
    lost, restored = lose_memory_cluster(tmp_path, provisioned_data_dir, certs)
    owner = lost.world.hospitals[AHEAD_OWNER]
    for path in owner.checkpoints.archived():
        path.unlink()  # the site kept no backup
    control = restored.connect()
    driver = restored_driver(lost.world, control, control.acquire_leadership(LEADER))
    report = check_reconciliation_before_training(lost, driver, expect_backup=False)
    outcome = report.sites[AHEAD_OWNER]
    assert (outcome.action, outcome.reinstated, report.blocked) == (Reconcile.BLOCK, None, (AHEAD_OWNER,))
    assert len(outcome.quarantined) == 1 and owner.committed_fingerprint() is None  # the ahead state is set aside
    assert control.cursor(RUN, AHEAD_OWNER) == BUDGET  # the restored cursor: round 1 only

    finish(driver)
    deferred = [e for e in driver.trace if e.kind == "deferred"]
    assert [(e.task_id, e.detail) for e in deferred] == [(AHEAD_TASK, "owner blocked: private state not reconciled")]
    assert control.attempt(RUN, AttemptRef(AHEAD_TASK, 1)) is None and control.cursor(RUN, AHEAD_OWNER) == BUDGET
    expected = reference_session(tmp_path / "reference", provisioned_data_dir, rounds=2, skipped=frozenset({AHEAD_TASK}))
    expected["private"][AHEAD_OWNER] = None  # quarantined, not trained from
    assert final_state(lost.world) == expected


def test_staged_work_the_restored_history_never_admitted_is_quarantined(tmp_path, provisioned_data_dir, certs):
    cluster = MemoryCluster(frozenset(HOSPITALS))
    world = build_world(tmp_path / "session", provisioned_data_dir, certs, cluster.connect(), rounds=2)
    commit_round_one(world)
    backup = cluster.backup()

    class Stop(Exception):
        pass

    armed = {"on": True}

    def stop(assignment, _):
        if armed["on"]:
            raise Stop

    world.observer.on("admitted", stop)  # admitted in the lost cluster only
    with pytest.raises(Stop):
        world.driver.run_task(logical_tasks(plan(2))[4])
    armed["on"] = False
    owner = world.hospitals[AHEAD_OWNER]
    assert [p.contribution_id for p in owner.checkpoints.pending()] == [f"{RUN}/{AHEAD_TASK}/1"]

    control = MemoryCluster.restore(backup, "g2").connect()
    driver = restored_driver(world, control, control.acquire_leadership(LEADER))
    report = reconcile_restored(driver)
    assert [p.name for p in report.quarantined_pending[AHEAD_OWNER]] == ["1.pt"] and not owner.checkpoints.pending()
    assert report.sites[AHEAD_OWNER].action is Reconcile.KEEP  # its committed state is round 1's: in the history
    finish(driver)
    assert final_state(world) == reference_session(tmp_path / "reference", provisioned_data_dir, rounds=2)


class CoordinatorStopped(Exception):
    pass


def snapshot_at_admission(world: World, take_snapshot) -> tuple[object, VersionRecord]:
    """Snapshot while r2-inst-1/1 is admitted but unpublished; the old coordinator then publishes v5
    (after the snapshot) and dies before the owner is settled."""
    armed, taken = {"on": True}, {}

    def snap(assignment, _):
        if armed["on"] and assignment.task_id == AHEAD_TASK:
            taken["snapshot"] = take_snapshot()

    def die(assignment, _):
        if armed["on"] and assignment.task_id == AHEAD_TASK:
            armed["on"] = False
            raise CoordinatorStopped

    world.observer.on("admitted", snap)
    world.observer.on("published", die)
    with pytest.raises(CoordinatorStopped):
        world.driver.run_task(logical_tasks(plan(2))[4])
    return taken["snapshot"], world.control.version(RUN, 5)


def resume_from_admitted_snapshot(world: World, driver: SessionDriver, v5: VersionRecord, lose_copy: bool):
    control, contribution_id = driver.control, f"{RUN}/{AHEAD_TASK}/1"
    update = control.admitted(RUN, contribution_id).evidence.digest
    if lose_copy:  # one region lost its copy of the admitted update
        world.artifacts.destinations[0].delete(world.artifacts.object_key(update))
    report = reconcile_restored(driver)
    copies = report.history.pending[contribution_id]
    assert len(copies) == (2 if lose_copy else 3) and report.history.head == 4
    assert update not in report.history.unreferenced and v5.artifact.digest in report.history.unreferenced
    assert {s: o.action for s, o in report.sites.items()} == dict.fromkeys(HOSPITALS, Reconcile.KEEP)
    assert not report.quarantined_pending and world.hospitals[AHEAD_OWNER].checkpoints.find(contribution_id) is not None

    recovered = recover(driver)
    if lose_copy:
        assert (recovered.resolution, recovered.resume_index, recovered.detail) == (Resolution.RERUN, 4, "shared update verified in 2 regions")
    else:
        assert (recovered.resolution, recovered.published, recovered.resume_index) == (Resolution.ADOPTED, 5, 5)
    driver.run(recovered.resume_index)
    winner = control.version(RUN, 5).consumed
    assert winner == ((f"{RUN}/{AHEAD_TASK}/2",) if lose_copy else (contribution_id,))
    return report, recovered


@pytest.mark.parametrize("lose_copy", [False, True], ids=["three-copies", "one-copy-missing"])
def test_an_update_admitted_at_the_snapshot_is_referenced_and_its_copies_decide_adoption(tmp_path, provisioned_data_dir, certs, lose_copy):
    cluster = MemoryCluster(frozenset(HOSPITALS))
    world = build_world(tmp_path / "session", provisioned_data_dir, certs, cluster.connect(), rounds=2, regions=THREE_REGIONS)
    commit_round_one(world)
    backup, v5 = snapshot_at_admission(world, cluster.backup)
    control = MemoryCluster.restore(backup, "g2").connect()
    driver = restored_driver(world, control, control.acquire_leadership(LEADER))
    resume_from_admitted_snapshot(world, driver, v5, lose_copy)
    assert final_state(world) == reference_session(tmp_path / "reference", provisioned_data_dir, rounds=2)


@NEEDS_ETCD
@pytest.mark.parametrize("lose_copy", [False, True], ids=["three-copies", "one-copy-missing"])
def test_live_etcd_snapshot_at_the_admitted_boundary(tmp_path, provisioned_data_dir, certs, lose_copy):
    from experiments.distributed.etcd_cluster import snapshot
    from experiments.distributed.etcd_cluster.cluster import five_voter_cluster

    etcd = os.environ["MEDWEAVE_ETCD_BIN"]
    etcdctl, etcdutl = snapshot.tool(etcd, "etcdctl"), snapshot.tool(etcd, "etcdutl")
    snapshot_file, namespace = tmp_path / "control.db", "restore-c6-admitted"
    with five_voter_cluster([etcd], tmp_path) as original:
        endpoints = [v.endpoint for v in original.voters.values()]
        store = EtcdControlStore(endpoints[0], namespace, HOSPITALS, generation="g1")
        world = build_world(tmp_path / "session", provisioned_data_dir, certs, store, rounds=2, regions=THREE_REGIONS)
        commit_round_one(world)
        _, v5 = snapshot_at_admission(world, lambda: snapshot.save(etcdctl, endpoints[1], snapshot_file))
        taken = snapshot.status(etcdutl, snapshot_file)
        store.close()
    with five_voter_cluster([etcd], tmp_path, restore_from=(etcdutl, snapshot_file)) as rebuilt:
        control = EtcdControlStore(rebuilt.voters["hospital-a"].endpoint, namespace, HOSPITALS, generation="g2")
        control.establish_generation("g1", "g2")
        driver = restored_driver(world, control, control.acquire_leadership(LEADER))
        report, recovered = resume_from_admitted_snapshot(world, driver, v5, lose_copy)
        assert final_state(world) == reference_session(tmp_path / "reference", provisioned_data_dir, rounds=2)
        case = "one copy missing" if lose_copy else "three copies"
        print(f"C6 admitted boundary ({case}): snapshot revision {taken.revision}, pending copies {report.history.pending}, "
              f"recovery {recovered.resolution} {recovered.detail!r}")
        control.close()
        world.close()


@NEEDS_ETCD
def test_live_etcd_snapshot_restored_into_a_fresh_generation(tmp_path, provisioned_data_dir, certs):
    from experiments.distributed.etcd_cluster import snapshot
    from experiments.distributed.etcd_cluster.cluster import five_voter_cluster

    etcd = os.environ["MEDWEAVE_ETCD_BIN"]
    etcdctl, etcdutl = snapshot.tool(etcd, "etcdctl"), snapshot.tool(etcd, "etcdutl")
    snapshot_file, namespace, record = tmp_path / "control.db", "restore-c6", {}

    with five_voter_cluster([etcd], tmp_path) as original:
        endpoints = [v.endpoint for v in original.voters.values()]
        store = EtcdControlStore(endpoints[0], namespace, HOSPITALS, generation="g1")
        world = build_world(tmp_path / "session", provisioned_data_dir, certs, store, rounds=2)
        commit_round_one(world)
        snapshot.save(etcdctl, endpoints[2], snapshot_file)
        taken = snapshot.status(etcdutl, snapshot_file)
        v5 = commit_after_snapshot(world)
        old_ids = {s["cluster_id"] for s in snapshot.endpoint_status(etcdctl, endpoints)}
        record.update(snapshot_revision=taken.revision, snapshot_keys=taken.total_keys, old_head_after=store.head(RUN).version)
        store.close()
    assert original.cleanup["root_removed"] and not original.cleanup["still_running"]  # the original cluster is gone
    lost = Lost(world, world.driver.fence, v5)

    with five_voter_cluster([etcd], tmp_path, restore_from=(etcdutl, snapshot_file)) as rebuilt:
        endpoints = [v.endpoint for v in rebuilt.voters.values()]
        statuses = snapshot.endpoint_status(etcdctl, endpoints)
        assert len(rebuilt.running()) == 5 and {s["cluster_id"] for s in statuses}.isdisjoint(old_ids)
        assert min(s["revision"] for s in statuses) > snapshot.BUMP_REVISION
        control = EtcdControlStore(endpoints[0], namespace, HOSPITALS, generation="g2")
        carried = control.leader()
        assert carried == lost.old_fence and check_fence(lost.old_fence, carried) is FenceCheck.HOLDS  # the hazard
        assert control.cluster_generation() == "g1" and control.head(RUN).version == 4

        control.establish_generation("g1", "g2")  # before any assignment or publication
        control.establish_generation("g1", "g2")  # repeating it changes nothing
        assert (control.leader(), control.cluster_generation()) == (None, "g2")
        old_client = EtcdControlStore(endpoints[1], namespace, HOSPITALS, generation="g1")
        with pytest.raises(WrongGeneration):
            old_client.acquire_leadership(LEADER)
        fence = control.acquire_leadership(LEADER)  # the same hospital that led the lost history
        before = control.snapshot()
        forged = Fence(LEADER, "g1", fence.epoch, fence.election_revision)  # plausible: live epoch and revision
        for stale in (lost.old_fence, forged):
            with pytest.raises(StaleLeader) as refused:
                old_client.publish(stale, old_publication(v5))
            assert refused.value.check is FenceCheck.WRONG_GENERATION
        assert control.snapshot() == before

        driver = restored_driver(world, control, fence)
        report = check_reconciliation_before_training(lost, driver, expect_backup=True)
        assert report.sites[AHEAD_OWNER].action is Reconcile.ROLL_BACK
        finish(driver)
        assert control.version(RUN, 5).consumed == (f"{RUN}/{AHEAD_TASK}/1",)
        assert not belongs(control, RUN, report.sites[AHEAD_OWNER].quarantined[0])
        assert final_state(world) == reference_session(tmp_path / "reference", provisioned_data_dir, rounds=2)
        record.update(
            old_fence=lost.old_fence, new_fence=fence, forged=forged, restored_revision=min(s["revision"] for s in statuses),
            ahead=report.sites[AHEAD_OWNER].finding.state, action=report.sites[AHEAD_OWNER].action,
            unreferenced=len(report.history.unreferenced),
        )  # fmt: skip
        old_client.close()
        control.close()
        world.close()
    print("\nC6 live restore:", record)

