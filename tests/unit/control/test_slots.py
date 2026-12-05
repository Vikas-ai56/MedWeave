"""Owner and provider slots under one lease (T5.1): `check_lease` cases and the ledger built on it.

Time comes from a `FakeClock`, so expiry and late messages are placed exactly.
"""

import threading

import pytest

from coordinator.control.slots import (
    Lease,
    LeaseCheck,
    MemorySlotLedger,
    Role,
    Slot,
    SlotVerdict,
    check_lease,
)

A_SLOTS = (Slot("inst-1", Role.OWNER), Slot("inst-2", Role.PROVIDER))
TTL = 10.0


class FakeClock:
    def __init__(self, now: float = 100.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def lease(lease_id: int, expires_at: float, contribution: str = "run/r1-inst-1/1") -> Lease:
    return Lease(lease_id, contribution, A_SLOTS, expires_at)


# the decision itself

CASES = [
    pytest.param(lease(1, 110), None, 105, LeaseCheck.RELEASED, id="no-record"),
    pytest.param(lease(1, 110), lease(1, 110), 105, LeaseCheck.HOLDS, id="own-live"),
    pytest.param(lease(1, 110), lease(1, 110), 110, LeaseCheck.EXPIRED, id="own-at-expiry-instant"),
    pytest.param(lease(1, 110), lease(1, 110), 111, LeaseCheck.EXPIRED, id="own-after-expiry"),
    pytest.param(lease(1, 110), lease(1, 130), 120, LeaseCheck.HOLDS, id="stale-copy-of-a-renewed-lease"),
    pytest.param(lease(1, 130), lease(1, 110), 120, LeaseCheck.EXPIRED, id="copy-claims-a-later-expiry"),
    pytest.param(lease(1, 110), lease(2, 140), 120, LeaseCheck.SUPERSEDED, id="taken-by-another-live"),
    pytest.param(lease(1, 110), lease(2, 115), 120, LeaseCheck.SUPERSEDED, id="taken-by-another-now-expired"),
    pytest.param(lease(2, 140), lease(1, 110), 105, LeaseCheck.SUPERSEDED, id="different-id-even-if-newer"),
]


@pytest.mark.parametrize(("presented", "current", "now", "expected"), CASES)
def test_check_lease(presented, current, now, expected):
    assert check_lease(presented, current, now) is expected


# the ledger


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def ledger(clock) -> MemorySlotLedger:
    return MemorySlotLedger(clock)


def test_reserve_takes_both_slots_or_neither(ledger):
    first = ledger.reserve("run/r1-inst-1/1", "inst-1", "inst-2", TTL)
    assert first.verdict is SlotVerdict.GRANTED and first.lease.slots == A_SLOTS
    before = ledger.snapshot()
    for owner, provider in (("inst-3", "inst-2"), ("inst-1", "inst-3")):  # one slot free, the other held
        refused = ledger.reserve("run/other/1", owner, provider, TTL)
        assert refused.verdict is SlotVerdict.BUSY and refused.lease is None
        assert ledger.snapshot() == before  # the free slot was not taken either
    assert ledger.holder(Slot("inst-3", Role.OWNER)) is None and ledger.holder(Slot("inst-3", Role.PROVIDER)) is None


def test_a_hospital_owns_and_provides_at_once_with_one_lease_per_role(ledger):
    ring = [("inst-1", "inst-2"), ("inst-2", "inst-3"), ("inst-3", "inst-4"), ("inst-4", "inst-1")]
    granted = [ledger.reserve(f"run/r1-{owner}/1", owner, provider, TTL) for owner, provider in ring]
    assert [g.verdict for g in granted] == [SlotVerdict.GRANTED] * 4
    live = ledger.live()
    assert sorted(live) == sorted(Slot(site, role) for site in ("inst-1", "inst-2", "inst-3", "inst-4") for role in Role)
    assert len({lease.lease_id for lease in live.values()}) == 4
    assert ledger.reserve("run/r2-inst-1/1", "inst-1", "inst-3", TTL).verdict is SlotVerdict.BUSY  # capacity is one per role


def test_renewal_extends_and_an_expired_lease_cannot_come_back(ledger, clock):
    granted = ledger.reserve("run/r1-inst-1/1", "inst-1", "inst-2", TTL).lease
    clock.advance(TTL - 1)
    renewed = ledger.renew(granted, TTL)
    assert renewed.verdict is SlotVerdict.RENEWED and renewed.lease.expires_at == clock.now + TTL
    clock.advance(TTL - 1)
    assert ledger.holder(A_SLOTS[0]) == renewed.lease  # alive only because of the renewal
    clock.advance(1)
    before = ledger.snapshot()
    late = ledger.renew(renewed.lease, TTL)
    assert (late.verdict, late.checks) == (SlotVerdict.REFUSED, (LeaseCheck.EXPIRED, LeaseCheck.EXPIRED))
    assert ledger.snapshot() == before and ledger.holder(A_SLOTS[0]) is None


def test_after_expiry_and_reclaim_the_old_lease_can_neither_renew_release_nor_complete(ledger, clock):
    a = ledger.reserve("run/r1-inst-1/1", "inst-1", "inst-2", TTL).lease
    clock.advance(TTL)
    b = ledger.reserve("run/r1-inst-1/2", "inst-1", "inst-2", TTL)
    assert b.verdict is SlotVerdict.GRANTED and b.lease.lease_id != a.lease_id
    before = ledger.snapshot()
    for operation in (lambda: ledger.renew(a, TTL), lambda: ledger.release(a), lambda: ledger.complete(a)):
        late = operation()
        assert (late.verdict, late.checks) == (SlotVerdict.REFUSED, (LeaseCheck.SUPERSEDED, LeaseCheck.SUPERSEDED))
    assert ledger.snapshot() == before and all(ledger.holder(slot) == b.lease for slot in A_SLOTS)
    assert ledger.complete(b.lease).verdict is SlotVerdict.COMPLETED and ledger.completed == {b.lease.lease_id: "run/r1-inst-1/2"}


def test_release_and_completion_free_both_slots_once(ledger, clock):
    a = ledger.reserve("run/r1-inst-1/1", "inst-1", "inst-2", TTL).lease
    assert ledger.release(a).verdict is SlotVerdict.RELEASED and ledger.live() == {}
    again = ledger.release(a)
    assert (again.verdict, again.checks) == (SlotVerdict.REFUSED, (LeaseCheck.RELEASED, LeaseCheck.RELEASED))
    b = ledger.reserve("run/r1-inst-1/2", "inst-1", "inst-2", TTL).lease
    assert ledger.complete(b).verdict is SlotVerdict.COMPLETED and ledger.live() == {}
    assert ledger.complete(b).verdict is SlotVerdict.REFUSED and list(ledger.completed) == [b.lease_id]
    c = ledger.reserve("run/r1-inst-1/3", "inst-1", "inst-2", TTL).lease
    clock.advance(TTL)
    assert ledger.complete(c).checks == (LeaseCheck.EXPIRED, LeaseCheck.EXPIRED) and c.lease_id not in ledger.completed


def test_concurrent_reservations_never_share_a_slot(ledger):
    sites = ["inst-1", "inst-2", "inst-3", "inst-4"]
    start, granted, errors, lock = threading.Barrier(16), [], [], threading.Lock()

    def contend(index: int) -> None:
        owner, provider = sites[index % 4], sites[(index + 1) % 4]
        start.wait()
        try:
            result = ledger.reserve(f"run/t{index}/1", owner, provider, TTL)
        except Exception as error:  # noqa: BLE001 - collected: a raising contender must fail the test
            with lock:
                errors.append(error)
            return
        if result.verdict is SlotVerdict.GRANTED:
            with lock:
                granted.append(result.lease)

    threads = [threading.Thread(target=contend, args=(i,)) for i in range(16)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    taken = [slot for lease in granted for slot in lease.slots]
    assert len(taken) == len(set(taken)) == 8 and len(granted) == 4  # every slot once; four ring pairs fit
