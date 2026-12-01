"""The cross-process slot ledger on etcd (T5.3): T5.1's reservation and expiry rules, against a live cluster.

Expiry is etcd's own: these tests wait for a short lease to end instead of moving a fake clock. etcd
rounds a TTL up to its minimum (2 s with the harness's 1 s election timeout).
"""

import os
import threading
import time

import pytest

from coordinator.control.etcd_slots import EtcdSlotLedger
from coordinator.control.slots import LeaseCheck, Role, Slot, SlotVerdict

pytestmark = pytest.mark.skipif(not os.environ.get("MEDWEAVE_ETCD_BIN"), reason="needs MEDWEAVE_ETCD_BIN (an etcd 3.6 server binary)")

RING = {"inst-1": "inst-2", "inst-2": "inst-3", "inst-3": "inst-4", "inst-4": "inst-1"}
SHORT = 2  # seconds: etcd's minimum lease TTL here


@pytest.fixture
def ledgers(etcd_cluster, etcd_namespace):
    """`make()`: another client of one namespace's ledger, on the next cluster member."""
    backend = etcd_namespace()
    endpoints = [voter.endpoint for voter in etcd_cluster.voters.values()]
    made = []

    def make() -> EtcdSlotLedger:
        made.append(EtcdSlotLedger(endpoints[len(made) % len(endpoints)], backend.namespace))
        return made[-1]

    yield make
    for ledger in made:
        ledger.close()


def wait_until_free(ledger: EtcdSlotLedger, slot: Slot, limit: float = 15.0) -> None:
    started = time.monotonic()
    while ledger.holder(slot) is not None:
        assert time.monotonic() - started < limit, f"{slot} still held"
        time.sleep(0.1)


def test_both_slots_or_neither(ledgers):
    ledger = ledgers()
    first = ledger.reserve("run/r1-inst-1/1", "inst-1", "inst-2", ttl=30)
    assert first.verdict is SlotVerdict.GRANTED and first.lease.lease_id > 0
    other = ledgers()  # another client: another process in the session
    before = other.snapshot()
    refused = other.reserve("run/r1-inst-1/2", "inst-1", "inst-3", ttl=30)  # owner slot taken, provider slot free
    assert refused.verdict is SlotVerdict.BUSY and other.snapshot() == before
    assert other.holder(Slot("inst-3", Role.PROVIDER)) is None


def test_owner_and_provider_capacity_are_separate_and_the_ring_fills_them(ledgers):
    ledger = ledgers()
    leases = [ledger.reserve(f"run/r1-{owner}/1", owner, provider, ttl=30) for owner, provider in RING.items()]
    assert [r.verdict for r in leases] == [SlotVerdict.GRANTED] * 4
    assert len({r.lease.lease_id for r in leases}) == 4 and len(ledger.live()) == 8
    assert ledger.reserve("run/extra/1", "inst-1", "inst-3", ttl=30).verdict is SlotVerdict.BUSY


def test_release_and_complete_work_once_and_free_both_slots(ledgers):
    ledger = ledgers()
    released = ledger.reserve("run/r1-inst-1/1", "inst-1", "inst-2", ttl=30).lease
    completed = ledger.reserve("run/r1-inst-3/1", "inst-3", "inst-4", ttl=30).lease
    assert ledger.release(released).verdict is SlotVerdict.RELEASED
    assert ledger.complete(completed).verdict is SlotVerdict.COMPLETED
    assert ledger.live() == {} and ledger.completed == {completed.lease_id: "run/r1-inst-3/1"}
    for again in (ledger.release(released), ledger.complete(completed), ledger.renew(completed, 30)):
        assert (again.verdict, again.checks) == (SlotVerdict.REFUSED, (LeaseCheck.RELEASED, LeaseCheck.RELEASED))


def test_renewal_keeps_both_slots_past_the_first_ttl(ledgers):
    ledger = ledgers()
    lease = ledger.reserve("run/r1-inst-1/1", "inst-1", "inst-2", ttl=SHORT).lease
    for _ in range(4):  # 3 s in all, longer than the granted TTL
        time.sleep(0.75)
        assert ledger.renew(lease, SHORT).verdict is SlotVerdict.RENEWED
    assert all(ledger.holder(slot) == lease for slot in lease.slots)


def test_an_expired_reservation_cannot_touch_the_one_that_reclaimed_its_slots(ledgers):
    """T5.1's decisive race across clients: A lapses on etcd's clock, B reclaims, A's late calls change nothing."""
    a_side, b_side = ledgers(), ledgers()
    lease_a = a_side.reserve("run/r1-inst-1/1", "inst-1", "inst-2", ttl=SHORT).lease
    wait_until_free(b_side, Slot("inst-1", Role.OWNER))  # A's lease ended on etcd's clock
    assert b_side.holder(Slot("inst-2", Role.PROVIDER)) is None  # both slots ended together
    assert a_side.renew(lease_a, SHORT).verdict is SlotVerdict.REFUSED  # an ended lease is not revived

    lease_b = b_side.reserve("run/r1-inst-1/2", "inst-1", "inst-2", ttl=30).lease
    assert lease_b.lease_id != lease_a.lease_id
    before = b_side.snapshot()
    for late in (a_side.renew(lease_a, 30), a_side.release(lease_a), a_side.complete(lease_a)):
        assert (late.verdict, late.checks) == (SlotVerdict.REFUSED, (LeaseCheck.SUPERSEDED, LeaseCheck.SUPERSEDED))
    assert b_side.snapshot() == before and all(b_side.holder(s) == lease_b for s in lease_b.slots)


def test_concurrent_clients_never_share_a_slot(ledgers):
    clients = [ledgers() for _ in range(4)]
    pairs = [(owner, provider) for owner in RING for provider in RING if owner != provider]
    granted, errors, start = [], [], threading.Barrier(len(pairs))

    def contend(index: int, owner: str, provider: str) -> None:
        try:
            start.wait()
            result = clients[index % len(clients)].reserve(f"run/c-{owner}-{provider}/1", owner, provider, ttl=30)
            if result.verdict is SlotVerdict.GRANTED:
                granted.append(result.lease)
        except Exception as error:  # noqa: BLE001 - collected and asserted below
            errors.append(error)

    threads = [threading.Thread(target=contend, args=(i, o, p)) for i, (o, p) in enumerate(pairs)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert errors == []
    held = clients[0].live()
    taken = [slot for lease in granted for slot in lease.slots]
    assert len(taken) == len(set(taken)) == len(held)  # every granted slot is held by exactly its lease
    assert all(held[slot] in granted for slot in held) and 2 <= len(granted) <= 4
