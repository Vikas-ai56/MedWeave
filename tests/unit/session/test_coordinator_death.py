"""Coordinator death on both sides of one publication transaction (C5).

The coordinator runs in its own OS process (`coordinator_process.py`) and holds leadership with an
etcd lease renewed only there. The hospitals, their staged and committed checkpoints, their artifact
regions and the five-voter etcd cluster stay up in this process. At an exact barrier the coordinator
reports and blocks; the test kills it (`Popen.kill`: TerminateProcess on Windows, SIGKILL elsewhere),
so it never resigns and its leader record lapses with its lease. A successor at another hospital waits
for the lapse, takes a fresh fence in the same cluster generation and resumes from records with a new
`SessionDriver`. Needs MEDWEAVE_ETCD_BIN.
"""

import json
import os
import queue
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import pytest
from hospital_bridge import HospitalHost
from session_world import (
    BUDGET,
    HOSPITALS,
    POLICY,
    RUN,
    SETTINGS,
    Observer,
    World,
    final_state,
    plan,
    reference_session,
)

from coordinator.artifacts.regions import LocalRegionStore
from coordinator.artifacts.store import ArtifactStore
from coordinator.control.fence import Fence
from coordinator.control.records import (
    AttemptRef,
    AttemptStatus,
    LeadershipHeld,
    Publication,
    StaleLeader,
)
from coordinator.engine.handlers import Site
from coordinator.engine.staging import UNKNOWN, committed
from coordinator.session.driver import (
    SessionDriver,
    sequential_publication,
    session_manifest,
)
from coordinator.session.hospital import Hospital
from coordinator.session.recovery import Resolution, recover
from coordinator.transport.tls import SiteTLS

pytestmark = pytest.mark.skipif(not os.environ.get("MEDWEAVE_ETCD_BIN"), reason="needs MEDWEAVE_ETCD_BIN (an etcd 3.6 server binary)")

HERE = Path(__file__).parent
REPO = HERE.parents[2]
LEASE_TTL = 3  # seconds; the coordinator renews every second until it is killed
OLD, NEW = "inst-3", "inst-1"
TASK, OWNER = "r2-inst-2", "inst-2"  # inst-2 committed in round 1: base 5, cursor 2
CID = f"{RUN}/{TASK}/1"


@dataclass
class Death:
    world: World  # filled with the successor's driver after the takeover
    old: Fence
    barrier: dict
    committed_at_load: str
    killed_at: float
    record: dict = field(default_factory=dict)


@pytest.fixture(scope="module")
def certs(tmp_path_factory, make_certs):
    return make_certs(tmp_path_factory.mktemp("certs"), *(arg for site in HOSPITALS for arg in ("--site", site)))


@pytest.fixture
def death(tmp_path, provisioned_data_dir, certs, etcd_cluster, etcd_namespace):
    cleanup = []

    def make(point: str) -> tuple[Death, object]:
        assert len(etcd_cluster.running()) == 5
        backend = etcd_namespace(HOSPITALS)
        root = tmp_path / "session"
        artifacts = ArtifactStore(RUN, [LocalRegionStore(root / "regions" / h, h) for h in HOSPITALS], HOSPITALS)
        observer = Observer()
        hospitals = {
            h: Hospital(Site(h, root / "sites" / h, provisioned_data_dir), SiteTLS.from_dir(certs, h), SETTINGS, artifacts, POLICY, observer)
            for h in HOSPITALS
        }
        host = HospitalHost(hospitals, backend.connect())  # hospitals read outcomes on their own connection
        cleanup.append(lambda: [h.lose() for h in hospitals.values()] and None)
        cleanup.append(host.close)
        loaded = {}
        observer.on("owner-loaded", lambda a, _: a.task_id == TASK and loaded.setdefault("committed", hospitals[OWNER].committed_fingerprint()))

        endpoints = [voter.endpoint for voter in etcd_cluster.voters.values()]
        config = {
            "endpoint": endpoints[-1], "namespace": backend.namespace, "lease_ttl": LEASE_TTL, "leader": OLD,
            "bridge": list(host.address), "authkey": host.authkey.hex(), "root": str(root), "rounds": 2,
            "point": point, "task": TASK,
        }  # fmt: skip
        config_path = tmp_path / "coordinator.json"
        config_path.write_text(json.dumps(config))
        log = (tmp_path / "coordinator.log").open("w")
        process = subprocess.Popen(
            [sys.executable, str(HERE / "coordinator_process.py"), str(config_path)],
            cwd=REPO, env={**os.environ, "PYTHONPATH": str(REPO)}, stdout=log, stderr=subprocess.STDOUT,
        )  # fmt: skip
        cleanup.append(lambda: process.poll() is None and process.kill())
        try:
            old = host.report("leader", timeout=180)
            barrier = host.report("barrier", timeout=600)
        except (queue.Empty, AssertionError):  # timed out, or the coordinator reported something else
            process.kill()
            log.close()
            raise AssertionError((tmp_path / "coordinator.log").read_text()) from None
        process.kill()  # no resignation, no cleanup in the coordinator
        process.wait(timeout=30)
        killed_at = time.monotonic()
        log.close()
        assert host.report("disconnected", timeout=30) is None
        world = World(None, None, artifacts, hospitals, observer)
        return Death(world, old, barrier, loaded["committed"], killed_at), backend

    yield make
    for step in reversed(cleanup):
        step()


def take_over(death: Death, backend) -> SessionDriver:
    store = backend.connect()
    with pytest.raises(LeadershipHeld) as held:  # the killed coordinator's record outlives it until its lease lapses
        store.acquire_leadership(NEW)
    assert held.value.current == death.old
    deadline = time.monotonic() + 30
    while True:
        try:
            fence = store.acquire_leadership(NEW)
            break
        except LeadershipHeld:
            assert time.monotonic() < deadline, "the old lease never lapsed"
            time.sleep(0.1)
    waited = time.monotonic() - death.killed_at
    assert (fence.generation, fence.epoch) == (death.old.generation, death.old.epoch + 1)  # same cluster generation
    world = death.world
    driver = SessionDriver(plan(2), session_manifest(RUN, HOSPITALS, SETTINGS), store, fence, world.artifacts, world.hospitals, world.observer)
    world.driver, world.control = driver, store
    death.record.update(old_fence=_fence(death.old), new_fence=_fence(fence), takeover_s=round(waited, 2))
    return driver


def recover_twice(death: Death, backend, driver: SessionDriver):
    first = recover(driver)
    after = driver.control.snapshot()
    fresh = SessionDriver(driver.plan, driver.manifest, backend.connect(), driver.fence, driver.artifacts, driver.hospitals, driver.events)
    second = recover(fresh)
    assert fresh.control.snapshot() == after
    assert (second.resolution, second.resume_index, second.settled) == (Resolution.COMMITTED, first.resume_index, {h: {} for h in HOSPITALS})
    death.record.update(first_recovery=_summary(first), second_recovery=_summary(second))
    return first, fresh


def test_coordinator_killed_after_admission_before_publication(death, tmp_path, provisioned_data_dir):
    dead, backend = death("admitted")
    assert dead.barrier["assignment"].contribution_id == CID and [e.kind for e in dead.barrier["trace"]][-1] == "admitted"
    owner = dead.world.hospitals[OWNER]
    driver = take_over(dead, backend)
    control = driver.control

    # admission alone advanced nothing
    assert control.attempt(RUN, AttemptRef(TASK, 1)).status is AttemptStatus.ADMITTED and control.head(RUN).version == 5
    assert (control.cursor(RUN, OWNER), owner.committed_fingerprint(), control.outcome(CID, "5")) == (BUDGET, dead.committed_at_load, UNKNOWN)
    assert owner.checkpoints.find(CID) is not None

    admitted = control.admitted(RUN, CID)
    before = control.snapshot()
    with pytest.raises(StaleLeader):  # the old leader's publication arrives late
        backend.connect().publish(dead.old, sequential_publication(admitted.contribution, admitted.evidence))
    assert control.snapshot() == before

    first, fresh = recover_twice(dead, backend, driver)
    assert (first.resolution, first.published, first.resume_index) == (Resolution.ADOPTED, 6, 6)
    assert first.settled[OWNER] == {CID: "promoted"} and set(first.head_regions) >= set(HOSPITALS[:3])
    version = control.version(RUN, 6)
    assert (version.parent, version.consumed, version.cursors, version.published_by) == (5, (CID,), ((OWNER, 2 * BUDGET),), (NEW, driver.fence.epoch))
    assert control.version(RUN, 7) is None  # exactly one model transition for the task
    assert owner.checkpoints.committed_from().version == 6 and control.outcome(CID, "5") == committed(6)
    dead.record.update(task=TASK, attempt=1, parent=5, published=6, owner_cursor=(BUDGET, 2 * BUDGET), private=first.settled[OWNER][CID])

    fresh.run(first.resume_index)
    assert sum(1 for p, a, _ in dead.world.observer.log if p == "owner-staged" and a.task_id == TASK) == 1
    assert final_state(dead.world) == reference_session(tmp_path / "reference", provisioned_data_dir, rounds=2)
    print("\nC5 before commit:", json.dumps(dead.record, default=str))


def test_coordinator_killed_after_publication_before_settlement(death, tmp_path, provisioned_data_dir):
    dead, backend = death("published")
    published = dead.barrier["value"]
    assert (published.version, published.consumed) == (6, (CID,)) and published.published_by == (OLD, dead.old.epoch)
    owner = dead.world.hospitals[OWNER]
    assert owner.checkpoints.find(CID) is not None and owner.committed_fingerprint() == dead.committed_at_load  # not settled
    driver = take_over(dead, backend)
    control = driver.control
    assert control.head(RUN) == published and control.cursor(RUN, OWNER) == 2 * BUDGET

    replay = Publication(RUN, published.parent, published.version, published.accepted, published.consumed, published.artifact, published.cursors)
    before = control.snapshot()
    late = backend.connect()
    with pytest.raises(StaleLeader):  # the old leader's publish, retried late
        late.publish(dead.old, replay)
    with pytest.raises(StaleLeader):  # and a write for the next task under the old fence
        late.abort(dead.old, RUN, AttemptRef(TASK, 1))
    assert control.snapshot() == before

    first, fresh = recover_twice(dead, backend, driver)
    assert (first.resolution, first.published, first.resume_index) == (Resolution.COMMITTED, None, 6)
    assert first.settled[OWNER] == {CID: "promoted"} and owner.checkpoints.committed_from().version == 6
    dead.record.update(task=TASK, attempt=1, parent=5, published=6, owner_cursor=(BUDGET, 2 * BUDGET), private=first.settled[OWNER][CID])

    fresh.run(first.resume_index)
    assert control.attempt(RUN, AttemptRef(TASK, 2)) is None and control.version(RUN, 6) == published
    assert sum(1 for p, a, _ in dead.world.observer.log if p == "owner-staged" and a.task_id == TASK) == 1
    assert [e.task_id for e in fresh.trace if e.kind == "assigned"] == ["r2-inst-3", "r2-inst-4"]  # resumed at the next task
    assert final_state(dead.world) == reference_session(tmp_path / "reference", provisioned_data_dir, rounds=2)
    print("\nC5 after commit:", json.dumps(dead.record, default=str))


def _fence(fence: Fence) -> str:
    return f"{fence.holder_id} {fence.generation} epoch {fence.epoch} rev {fence.election_revision}"


def _summary(report) -> str:
    settled = {site: {cid: str(how) for cid, how in by.items()} for site, by in report.settled.items() if by}
    return f"{report.resolution} resume={report.resume_index} published={report.published} settled={settled}"
