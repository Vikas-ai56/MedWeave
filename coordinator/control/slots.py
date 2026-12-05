"""Owner and provider slots, reserved together under one lease per assignment (T5.1).

Every hospital has one owner slot (training its own private layers on its own data) and one provider
slot (serving another owner's Backbone), so a four-site ring can run four owners at once. An
assignment needs its owner's owner slot and its provider's provider slot. `reserve` takes both under
one new `Lease`, or neither. Renew, release and complete act on both slots together.

A lease is identified by `lease_id`, issued once and never reused. A slot records the lease that last
took it. Whether a presented lease still holds a slot is decided by `check_lease`, written once and
used for every operation, including whether a slot is free to reserve. A lease that expired, was
released, or whose slots another lease took can never renew, release, or complete again, so a delayed
message from an expired attempt cannot free or overwrite its successor's slots.

`complete` is the gate to admission: only a lease that still holds both slots completes (and its
slots are freed). An attempt whose completion is refused must not be offered for publication; the
session also aborts it in the control store.

The ledger reads time from an injected clock, so expiry is tested without waiting. This in-process
ledger is the reference for T5.1; `etcd_slots.EtcdSlotLedger` is the cross-process ledger (T5.3) with
the same rules: both slot keys in one transaction, bound to one etcd lease, created only if absent;
expiry deletes them.
"""

import itertools
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Protocol

Clock = Callable[[], float]


class Role(StrEnum):
    OWNER = "owner"
    PROVIDER = "provider"


@dataclass(frozen=True, order=True)
class Slot:
    site_id: str
    role: Role


@dataclass(frozen=True)
class Lease:
    lease_id: int  # issued once by the ledger, never reused
    contribution_id: str  # the attempt the slots are reserved for
    slots: tuple[Slot, Slot]  # (owner slot, provider slot)
    expires_at: float  # ledger clock time; renewal moves it


class LeaseCheck(StrEnum):
    HOLDS = "holds"  # the presented lease holds the slot now
    EXPIRED = "expired"  # it held the slot, but its time ran out
    RELEASED = "released"  # the slot records no lease (released, completed, or never taken)
    SUPERSEDED = "superseded"  # another lease took the slot


def check_lease(presented: Lease, current: Lease | None, now: float) -> LeaseCheck:
    """Whether `presented` holds a slot whose record is `current`, at ledger time `now`.

    Called for every slot an operation touches, under the ledger's lock, so the answer cannot go stale
    before the operation applies. A slot is free to reserve when its `current` lease does not hold it:
    `current is None or check_lease(current, current, now) is not LeaseCheck.HOLDS`.
    """
    if current is None:
        return LeaseCheck.RELEASED
    if presented.lease_id != current.lease_id:
        return LeaseCheck.SUPERSEDED
    if now >= current.expires_at:
        return LeaseCheck.EXPIRED
    return LeaseCheck.HOLDS


class SlotVerdict(StrEnum):
    GRANTED = "granted"
    BUSY = "busy"  # reserve: a slot is held by a live lease; nothing changed
    RENEWED = "renewed"
    RELEASED = "released"
    COMPLETED = "completed"
    REFUSED = "refused"  # renew / release / complete by a lease that no longer holds both slots; nothing changed


@dataclass(frozen=True)
class SlotResult:
    verdict: SlotVerdict
    lease: Lease | None = None
    checks: tuple[LeaseCheck, ...] = ()  # per slot, for refused operations
    reason: str = ""


class SlotLedger(Protocol):
    """What a session needs from a slot ledger: in process (`MemorySlotLedger`) or on etcd (`etcd_slots`)."""

    def reserve(self, contribution_id: str, owner_id: str, provider_id: str, ttl: float) -> SlotResult: ...

    def renew(self, lease: Lease, ttl: float) -> SlotResult: ...

    def release(self, lease: Lease) -> SlotResult: ...

    def complete(self, lease: Lease) -> SlotResult: ...

    def holder(self, slot: Slot) -> Lease | None: ...

    def live(self) -> dict[Slot, Lease]: ...


class MemorySlotLedger:
    def __init__(self, clock: Clock = time.monotonic) -> None:
        self.clock = clock
        self._lock = threading.Lock()
        self._ids = itertools.count(1)
        self._records: dict[Slot, Lease] = {}
        self.completed: dict[int, str] = {}  # lease id -> contribution id, for leases that completed

    def reserve(self, contribution_id: str, owner_id: str, provider_id: str, ttl: float) -> SlotResult:
        slots = (Slot(owner_id, Role.OWNER), Slot(provider_id, Role.PROVIDER))
        with self._lock:
            now = self.clock()
            busy = [slot for slot in slots if self._held(slot, now)]
            if busy:
                holders = ", ".join(f"{s.site_id}/{s.role} by lease {self._records[s].lease_id}" for s in busy)
                return SlotResult(SlotVerdict.BUSY, reason=f"held: {holders}")
            lease = Lease(next(self._ids), contribution_id, slots, now + ttl)
            for slot in slots:
                self._records[slot] = lease
            return SlotResult(SlotVerdict.GRANTED, lease)

    def renew(self, lease: Lease, ttl: float) -> SlotResult:
        with self._lock:
            now = self.clock()
            if refused := self._refusal(lease, now):
                return refused
            renewed = replace(lease, expires_at=now + ttl)
            for slot in lease.slots:
                self._records[slot] = renewed
            return SlotResult(SlotVerdict.RENEWED, renewed)

    def release(self, lease: Lease) -> SlotResult:
        with self._lock:
            if refused := self._refusal(lease, self.clock()):
                return refused
            for slot in lease.slots:
                del self._records[slot]
            return SlotResult(SlotVerdict.RELEASED, lease)

    def complete(self, lease: Lease) -> SlotResult:
        """The attempt finished while its lease held both slots: it may be offered; its slots are freed."""
        with self._lock:
            if refused := self._refusal(lease, self.clock()):
                return refused
            for slot in lease.slots:
                del self._records[slot]
            self.completed[lease.lease_id] = lease.contribution_id
            return SlotResult(SlotVerdict.COMPLETED, lease)

    def holder(self, slot: Slot) -> Lease | None:
        """The live lease holding `slot`, or None."""
        with self._lock:
            return self._records[slot] if self._held(slot, self.clock()) else None

    def live(self) -> dict[Slot, Lease]:
        with self._lock:
            now = self.clock()
            return {slot: lease for slot, lease in self._records.items() if self._held(slot, now)}

    def snapshot(self) -> dict[str, object]:
        """Every slot record and completion, for "nothing changed" comparisons."""
        with self._lock:
            return {"records": dict(sorted(self._records.items())), "completed": dict(self.completed)}

    def _held(self, slot: Slot, now: float) -> bool:
        current = self._records.get(slot)
        return current is not None and check_lease(current, current, now) is LeaseCheck.HOLDS

    def _refusal(self, lease: Lease, now: float) -> SlotResult | None:
        checks = tuple(check_lease(lease, self._records.get(slot), now) for slot in lease.slots)
        if all(check is LeaseCheck.HOLDS for check in checks):
            return None
        return SlotResult(SlotVerdict.REFUSED, checks=checks, reason=f"lease {lease.lease_id}: {', '.join(checks)}")
