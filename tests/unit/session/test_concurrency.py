"""Four owners training at once under reserved slot pairs, and the expiry race (T5.1).

Local, in-process concurrency evidence over real loopback mutual TLS: one process, four hospitals,
the ring inst-1 -> inst-2 -> inst-3 -> inst-4 -> inst-1 (owner -> provider). Speedup and AWS overlap
need their own measurements (T5.3, T5.5).
"""

import pytest
from session_world import HOSPITALS, RUN, FakeClock, build_world, isolated_attempt, plan

from coordinator.control.memory import MemoryCluster
from coordinator.control.records import AttemptRef, AttemptStatus, Verdict
from coordinator.control.slots import (
    LeaseCheck,
    MemorySlotLedger,
    Role,
    Slot,
    SlotVerdict,
)
from coordinator.engine.fingerprint import fingerprint
from coordinator.session.concurrent import round_assignments, run_concurrently
from coordinator.session.driver import logical_tasks
from coordinator.session.payload import read_backbone, read_update

RING = {"inst-1": "inst-2", "inst-2": "inst-3", "inst-3": "inst-4", "inst-4": "inst-1"}
OVERLAP_BUDGET = 4  # batches per owner


@pytest.fixture(scope="module")
def certs(tmp_path_factory, make_certs):
    return make_certs(tmp_path_factory.mktemp("certs"), *(arg for site in HOSPITALS for arg in ("--site", site)))


@pytest.fixture
def world_of(tmp_path, provisioned_data_dir, certs):
    made = []

    def make(**options):
        made.append(build_world(tmp_path / "session", provisioned_data_dir, certs, MemoryCluster(frozenset(HOSPITALS)).connect(), **options))
        return made[-1]

    yield make
    for world in made:
        world.close()


def genesis(world) -> dict:
    head = world.control.head(RUN)
    return read_backbone(world.artifacts.read(head.artifact.digest), RUN, head.version)


def test_four_owners_overlap_in_the_ring_within_capacity(world_of, tmp_path, provisioned_data_dir):
    world = world_of(rounds=1, budget=OVERLAP_BUDGET)
    ledger, samples, fifth = MemorySlotLedger(), [], {}
    assignments = round_assignments(world.driver, 1)
    assert {a.owner_id: a.provider_id for a in assignments} == RING and {a.base_version for a in assignments} == {"0"}

    def sample(assignment, _):
        samples.append(ledger.live())

    def try_a_fifth(assignment, _):  # while every slot is held: no extra owner or provider fits anywhere
        if not fifth:
            fifth["result"] = ledger.reserve(f"{RUN}/extra/1", "inst-1", "inst-3", ttl=60)

    for point in ("batches-started", "batches-finished", "provider-step"):
        world.observer.on(point, sample)
    world.observer.on("batches-started", try_a_fifth)
    attempts = run_concurrently(world.driver, ledger, assignments, ttl=120)

    assert [a.error for a in attempts] == [""] * 4 and all(a.completed for a in attempts)  # every owner completed
    log = world.observer.log
    started = {a.task_id: t for p, a, t in log if p == "batches-started"}
    finished = {a.task_id: t for p, a, t in log if p == "batches-finished"}
    assert sorted(started) == sorted(finished) == sorted(a.task_id for a in assignments)
    assert max(started.values()) < min(finished.values())  # all four owners were in batch work at the same time

    steps: dict[str, list[tuple[float, str]]] = {}
    for p, a, t in log:
        if p == "provider-step":
            steps.setdefault(a.provider_id, []).append((t, a.contribution_id))
    for site in HOSPITALS:
        served = {cid for _, cid in steps[site]}
        assert len(served) == 1 and len(steps[site]) == 2 * OVERLAP_BUDGET  # one provider attempt per site, every step
        first_step, last_step = min(t for t, _ in steps[site]), max(t for t, _ in steps[site])
        own = f"r1-{site}"
        assert started[own] < last_step and first_step < finished[own]  # it trained its own layers while serving

    assert fifth["result"].verdict is SlotVerdict.BUSY
    held = [s for s in samples if len(s) == 8]
    assert held and all(len({lease.lease_id for lease in s.values()}) == 4 for s in held)
    assert all(len(s) <= 8 and len({lease.lease_id for lease in s.values()}) * 2 == len(s) for s in samples)
    assert ledger.live() == {} and sorted(ledger.completed.values()) == sorted(a.contribution_id for a in assignments)

    base, compared = genesis(world), {}
    for attempt in attempts:
        private, update = isolated_attempt(tmp_path / "isolated", provisioned_data_dir, attempt.assignment, base)
        staged = world.hospitals[attempt.assignment.owner_id].staged_digest(attempt.assignment.contribution_id)
        assert (attempt.result.private_digest, staged) == (private, private)
        assert fingerprint(read_update(attempt.payload, attempt.assignment.contribution_id).state_dict) == update
        compared[attempt.assignment.task_id] = (private[:12], update[:12])

    origin = min(started.values())  # measurements relative to the first owner's first batch, in ms

    def ms(moment: float) -> float:
        return round((moment - origin) * 1000, 1)

    print("T5.1 overlap:", {
        "owner_batch_work_ms": {task: (ms(started[task]), ms(finished[task])) for task in sorted(started)},
        "latest_start_ms": ms(max(started.values())), "earliest_finish_ms": ms(min(finished.values())),
        "all_four_overlap_ms": round((min(finished.values()) - max(started.values())) * 1000, 1),
        "provider_steps_ms": {site: (ms(min(t for t, _ in steps[site])), ms(max(t for t, _ in steps[site])), len(steps[site])) for site in HOSPITALS},
        "live_lease_samples": len(samples), "samples_with_all_8_slots_held": len(held), "max_leases_per_slot": 1,
        "fifth_reservation": str(fifth["result"].verdict),
        "isolated_reference_fingerprints_private_update": compared,
    })  # fmt: skip
    statuses = {world.control.attempt(RUN, AttemptRef(a.task_id, 1)).status for a in assignments}
    assert statuses == {AttemptStatus.OPEN} and world.control.head(RUN).version == 0  # nothing published: T5.2


def test_an_expired_attempt_cannot_touch_the_attempt_that_reclaimed_its_slots(world_of, tmp_path, provisioned_data_dir):
    """The decisive race: A reserves, works, and lapses; B reclaims; A's delayed messages change nothing."""
    world = world_of(rounds=1)
    clock = FakeClock()
    ledger, driver, control = MemorySlotLedger(clock), world.driver, world.control
    owner, provider = world.hospitals["inst-1"], world.hospitals["inst-2"]
    task = logical_tasks(plan(1))[0]
    parent = control.version(RUN, 0).artifact

    a = driver.assign(task, "inst-2")
    lease_a = ledger.reserve(a.contribution_id, "inst-1", "inst-2", ttl=10).lease
    provider.provide(a, parent)
    result_a = owner.own(a, provider.address)
    payload_a = provider.deliver_update(a)  # A finished its work; its report and renewal are delayed
    clock.advance(10)  # A's lease lapses

    assert ledger.holder(Slot("inst-1", Role.OWNER)) is None and ledger.holder(Slot("inst-2", Role.PROVIDER)) is None
    b = driver.assign(task, "inst-2")  # attempt 2 supersedes A in the store
    lease_b = ledger.reserve(b.contribution_id, "inst-1", "inst-2", ttl=10).lease
    provider.provide(b, parent)
    result_b = owner.own(b, provider.address)
    staged_b = owner.staged_digest(b.contribution_id)

    ledger_before, control_before = ledger.snapshot(), control.snapshot()
    for late in (ledger.renew(lease_a, 10), ledger.release(lease_a), ledger.complete(lease_a)):
        assert (late.verdict, late.checks) == (SlotVerdict.REFUSED, (LeaseCheck.SUPERSEDED, LeaseCheck.SUPERSEDED))
    with pytest.raises(ValueError, match="not the attempt open"):
        provider.deliver_update(a)  # A cannot collect B's provider state
    offered = driver.offer(a, result_a, payload_a)  # even if A's report reached the admission path
    assert offered.verdict is Verdict.SUPERSEDED
    assert ledger.snapshot() == ledger_before and control.snapshot() == control_before
    assert all(ledger.holder(slot) == lease_b for slot in lease_b.slots)
    assert provider.provider.assignment == b and owner.staged_digest(b.contribution_id) == staged_b
    assert a.contribution_id not in ledger.completed.values()

    payload_b = provider.deliver_update(b)
    assert ledger.complete(lease_b).verdict is SlotVerdict.COMPLETED
    assert driver.offer(b, result_b, payload_b).verdict is Verdict.RECORDED
    settled = owner.reconcile(control)
    assert settled == {a.contribution_id: "discarded", b.contribution_id: "promoted"}
    private, update = isolated_attempt(tmp_path / "isolated", provisioned_data_dir, b, genesis_of(world, 0))
    assert owner.committed_fingerprint() == private
    assert fingerprint(read_backbone(world.artifacts.read(control.head(RUN).artifact.digest), RUN, 1)) == update


def genesis_of(world, version: int) -> dict:
    record = world.control.version(RUN, version)
    return read_backbone(world.artifacts.read(record.artifact.digest), RUN, version)
