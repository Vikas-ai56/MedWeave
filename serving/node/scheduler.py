"""The node's scheduler: who runs next, who waits, who is told "busy".

A request that passed the node's checks asks for a slot with its effective class, its hospital, its release
and a deadline. `slot()` either grants one (the caller runs, then the slot is released) or refuses:
`Busy` with a retry-after when the request cannot make its deadline or is displaced, `Expired` when its
deadline passes while it waits.

- **Classes.** Urgent runs before routine and routine before batch. Urgent is volume-capped: while the
  urgent tier already holds `urgent_limit` requests (running or waiting) another urgent request is served
  as routine, keeping its own deadline. Batch may use at most `capacity - reserve_slots` slots, so a free
  slot is always left for the other classes.
- **Order within a class.** A hospital below its weighted share of the slots goes before one above it;
  after that, the smallest slack (deadline minus the expected service time of its release) goes first.
  Unused share is lent out because a slot never idles while work waits, and is taken back as running
  requests finish.
- **Refuse early.** The wait is estimated from the work that ranks ahead (each by its own release's measured
  service time) and the time until a running request finishes.
  If wait plus service exceeds the time left, the request is refused at once with that wait as retry-after.
- **Bounded queue.** When the queue is full the worst-ranked waiting request is displaced (batch first,
  then the hospital furthest over its share); if that is the newcomer it is refused.
Design: docs/inference/04-gateway-protection.md.
"""

import contextlib
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field

from serving.contract import RANK, RequestClass

WAITING, GRANTED, EXPIRED, EVICTED = "waiting", "granted", "expired", "evicted"
CANCEL_POLL = 0.05  # how often a waiting request checks whether its caller is still there


class Busy(Exception):
    def __init__(self, retry_after: float, reason: str) -> None:
        super().__init__(reason)
        self.retry_after = retry_after
        self.reason = reason


class Expired(Exception):
    pass


class Cancelled(Exception):
    """The caller gave up before the request ran; it leaves the queue (or its slot) without doing the work."""


def default_deadline_caps() -> dict[RequestClass, float]:
    return {RequestClass.URGENT: 1.0, RequestClass.ROUTINE: 5.0, RequestClass.BATCH: 30.0}


@dataclass(frozen=True)
class Policy:
    capacity: int = 4
    max_queue: int = 32
    urgent_cap: int | None = None
    reserve_slots: int = 1
    reserve_critical_slots: int = 0
    min_slots: int = 1
    initial_service: float = 0.05
    smoothing: float = 0.3
    deadline_caps: Mapping[RequestClass, float] = field(default_factory=default_deadline_caps)
    site_caps: Mapping[RequestClass, int] = field(default_factory=dict)
    deadline_floor: Mapping[str, float] = field(default_factory=dict)
    deadline_margin: float = 0.2

    def __post_init__(self) -> None:
        if (
            self.capacity < 1
            or self.max_queue < 0
            or self.reserve_slots < 0
            or self.reserve_critical_slots < 0
            or self.min_slots < 1
        ):
            raise ValueError("capacity and min_slots must be at least 1; max_queue and reserve_slots cannot be negative")
        if self.reserve_critical_slots >= self.capacity:
            raise ValueError("critical reserve must be smaller than capacity")
        if not 0 < self.smoothing <= 1 or self.initial_service <= 0:
            raise ValueError("smoothing must be in (0, 1] and initial_service positive")
        if any(cap < 1 for cap in self.site_caps.values()):
            raise ValueError("per-site class caps must be positive")
        if any(seconds < 0 for seconds in self.deadline_floor.values()) or self.deadline_margin < 0:
            raise ValueError("deadline floors and margin cannot be negative")

    @property
    def urgent_limit(self) -> int:
        return self.urgent_cap if self.urgent_cap is not None else max(1, self.capacity // 4)

    @property
    def batch_limit(self) -> int:
        return max(1, self.capacity - self.reserve_slots)


@dataclass(eq=False)
class Ticket:
    site: str
    key: str
    tier: RequestClass
    deadline_at: float
    sequence: int
    arrived: float
    state: str = WAITING
    granted_at: float = 0.0


@dataclass(frozen=True)
class Granted:
    tier: RequestClass
    demoted: bool
    waited: float


@dataclass(frozen=True)
class Load:
    running: int
    capacity: int
    queued: Mapping[RequestClass, int]
    service: float


class Scheduler:
    def __init__(
        self,
        policy: Policy | None = None,
        weight: Callable[[str], int] = lambda site: 1,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.policy = policy or Policy()
        self.weight = weight
        self.clock = clock
        self.condition = threading.Condition()
        self.waiting: list[Ticket] = []
        self.running = 0
        self.running_batch = 0
        self.running_urgent = 0
        self.running_by_site: Counter[str] = Counter()
        self.running_by_site_class: Counter[tuple[str, RequestClass]] = Counter()
        self.urgent_open = 0
        self.service: dict[str, float] = {}
        self.overall = self.policy.initial_service
        self.sequence = 0

    @contextlib.contextmanager
    def slot(
        self,
        *,
        site: str,
        key: str,
        effective: RequestClass,
        deadline_at: float,
        cancelled: Callable[[], bool] = lambda: False,
    ) -> Iterator[Granted]:
        ticket, demoted = self.enter(site, key, effective, deadline_at, cancelled)
        started = self.clock()
        measured = True
        try:
            if cancelled():
                raise Cancelled
            yield Granted(tier=ticket.tier, demoted=demoted, waited=ticket.granted_at - ticket.arrived)
        except Cancelled:
            measured = False  # nothing ran, so it says nothing about how long this release takes
            raise
        finally:
            self.leave(ticket, self.clock() - started, measured)

    def load(self) -> Load:
        with self.condition:
            queued = Counter(ticket.tier for ticket in self.waiting)
            return Load(
                running=self.running,
                capacity=self.policy.capacity,
                queued={tier: queued[tier] for tier in RequestClass},
                service=self.overall,
            )

    def quote(self, effective: RequestClass, key: str) -> float:
        """How long a request of this class would wait for a slot right now, without taking one."""
        with self.condition:
            now = self.clock()
            tier = effective
            if tier is RequestClass.URGENT and self.urgent_open >= self.policy.urgent_limit:
                tier = RequestClass.ROUTINE
            return self.estimate_wait(Ticket("", key, tier, now, 0, now))

    def enter(
        self, site: str, key: str, effective: RequestClass, deadline_at: float, cancelled: Callable[[], bool] = lambda: False
    ) -> tuple[Ticket, bool]:
        with self.condition:
            now = self.clock()
            tier, demoted = effective, False
            if tier is RequestClass.URGENT and self.urgent_open >= self.policy.urgent_limit:
                tier, demoted = RequestClass.ROUTINE, True
            self.sequence += 1
            ticket = Ticket(site, key, tier, deadline_at, self.sequence, now)
            cap = self.policy.site_caps.get(tier)
            site_class_open = self.running_by_site_class[(site, tier)] + sum(
                queued.site == site and queued.tier is tier for queued in self.waiting
            )
            if cap is not None and site_class_open >= cap:
                raise Busy(0.0, "the site's class limit is full")
            floor = self.policy.deadline_floor.get(key, 0.0) + (self.policy.deadline_margin if key in self.policy.deadline_floor else 0.0)
            if deadline_at - now < floor:
                raise Busy(0.0, "the remaining deadline is below the measured forward-time floor")
            wait = self.estimate_wait(ticket)
            if wait + self.service_of(key) > deadline_at - now:
                raise Busy(wait, "the expected wait exceeds the deadline")
            self.waiting.append(ticket)
            if tier is RequestClass.URGENT:
                self.urgent_open += 1
            self.dispatch(now)
            if ticket.state == WAITING and len(self.waiting) > self.policy.max_queue:
                victim = self.worst(now)
                self.drop(victim, EVICTED)
                if victim is ticket:
                    raise Busy(wait, "the queue is full")
            while ticket.state == WAITING:
                remaining = deadline_at - self.clock()
                if remaining <= 0:
                    self.drop(ticket, EXPIRED)
                    raise Expired
                self.condition.wait(timeout=min(remaining, CANCEL_POLL))
                if ticket.state == WAITING and cancelled():
                    self.drop(ticket, EXPIRED)
                    raise Cancelled
            if ticket.state == EVICTED:
                raise Busy(self.service_of(key), "displaced by higher-ranked work")
            return ticket, demoted

    def leave(self, ticket: Ticket, elapsed: float, measured: bool = True) -> None:
        with self.condition:
            self.running -= 1
            self.running_by_site[ticket.site] -= 1
            self.running_by_site_class[(ticket.site, ticket.tier)] -= 1
            if ticket.tier is RequestClass.BATCH:
                self.running_batch -= 1
            if ticket.tier is RequestClass.URGENT:
                self.running_urgent -= 1
                self.urgent_open -= 1
            if measured:
                smoothing = self.policy.smoothing
                self.service[ticket.key] = (1 - smoothing) * self.service_of(ticket.key) + smoothing * elapsed
                self.overall = (1 - smoothing) * self.overall + smoothing * elapsed
            self.dispatch(self.clock())
            self.condition.notify_all()

    def service_of(self, key: str) -> float:
        return self.service.get(key, self.policy.initial_service)

    def drop(self, ticket: Ticket, state: str) -> None:
        self.waiting.remove(ticket)
        ticket.state = state
        if ticket.tier is RequestClass.URGENT:
            self.urgent_open -= 1
        self.condition.notify_all()

    def dispatch(self, now: float) -> None:
        granted = False
        while (ticket := self.pick(now)) is not None:
            self.waiting.remove(ticket)
            ticket.state, ticket.granted_at = GRANTED, now
            self.running += 1
            self.running_by_site[ticket.site] += 1
            self.running_by_site_class[(ticket.site, ticket.tier)] += 1
            if ticket.tier is RequestClass.BATCH:
                self.running_batch += 1
            if ticket.tier is RequestClass.URGENT:
                self.running_urgent += 1
            granted = True
        if granted:
            self.condition.notify_all()

    def pick(self, now: float) -> Ticket | None:
        if self.running >= self.policy.capacity:
            return None
        batch_open = self.running_batch < self.policy.batch_limit
        noncritical_open = (
            self.running - self.running_urgent < self.policy.capacity - self.policy.reserve_critical_slots
        )
        candidates = [
            ticket
            for ticket in self.waiting
            if (batch_open or ticket.tier is not RequestClass.BATCH)
            and (noncritical_open or ticket.tier is RequestClass.URGENT)
        ]
        if not candidates:
            return None
        shares = self.shares()
        return min(candidates, key=lambda ticket: self.order(ticket, shares, now))

    def order(self, ticket: Ticket, shares: Mapping[str, float], now: float) -> tuple[int, int, float, int]:
        urgent = ticket.tier is RequestClass.URGENT
        over = 0 if urgent or self.running_by_site[ticket.site] < shares[ticket.site] else 1
        slack = ticket.deadline_at - now - self.service_of(ticket.key)
        return RANK[ticket.tier], over, slack, ticket.sequence

    def shares(self) -> dict[str, float]:
        sites = {ticket.site for ticket in self.waiting} | {site for site, count in self.running_by_site.items() if count}
        total = sum(self.weight(site) for site in sites) or 1
        return {site: max(self.policy.min_slots, self.policy.capacity * self.weight(site) / total) for site in sites}

    def estimate_wait(self, ticket: Ticket) -> float:
        ahead = [other for other in self.waiting if RANK[other.tier] <= RANK[ticket.tier]]
        full = self.running >= self.policy.capacity or (
            ticket.tier is not RequestClass.URGENT
            and self.running - self.running_urgent >= self.policy.capacity - self.policy.reserve_critical_slots
        )
        if not full and not ahead:
            return 0.0
        queued = sum(self.service_of(other.key) for other in ahead) / self.policy.capacity
        return queued + (self.overall / self.policy.capacity if full else 0.0)

    def worst(self, now: float) -> Ticket:
        shares = self.shares()

        def badness(ticket: Ticket) -> tuple[int, float, float]:
            held = self.running_by_site[ticket.site] + sum(1 for other in self.waiting if other.site == ticket.site)
            slack = ticket.deadline_at - now - self.service_of(ticket.key)
            return RANK[ticket.tier], held - shares[ticket.site], slack

        return max(self.waiting, key=badness)
