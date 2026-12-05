"""One synchronous aggregation window: which contributions one parent's merge may use (T5.2).

Opening pins the terms: the parent version, the eligible owners with the one attempt each may
contribute, the fixed work budget, the contribution floor and the deadline (opening time plus the
policy's length, on the window's clock). They never change afterwards.

While open, an arrival is screened in this order:

1. its contribution id was already accepted: the identical contribution is `ALREADY` (with its
   recorded outcome), different content under that id is a `CONFLICT`;
2. the window has closed: `LATE`;
3. it is not the pinned attempt of an eligible owner (another owner, or a second attempt of a pinned
   task): `NOT_ELIGIBLE`;
4. it was not trained from the parent, or not for exactly the fixed budget: `REJECTED`.

Otherwise it may be accepted. The window closes:

- `COMPLETE`: as soon as every eligible owner has a contribution accepted;
- `DEADLINE`: at the deadline (inclusive) with at least `floor` accepted;
- `BELOW_FLOOR`: at the deadline with fewer. Nothing is published; the window is abandoned.

Closing freezes the accepted contribution ids, in sorted owner order. The merge uses exactly those;
anything arriving later is `LATE` and changes nothing. A frozen window publishes at most once: it ends
`PUBLISHED` with the version, or `ABANDONED` (below the floor, or the parent was no longer the head).
The window does no I/O; `coordinator.session.aggregation` admits, merges and publishes around it.
"""

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum

from coordinator.engine.manifest import Assignment, Contribution
from coordinator.policy.spec import PolicyError, SyncFedAvgPolicy

Clock = Callable[[], float]


class WindowState(StrEnum):
    OPEN = "open"
    CLOSED = "closed"  # accepted ids frozen; the merge is being published
    PUBLISHED = "published"
    ABANDONED = "abandoned"


class Closure(StrEnum):
    COMPLETE = "complete"  # every eligible owner contributed
    DEADLINE = "deadline"  # deadline reached with at least `floor` owners
    BELOW_FLOOR = "below_floor"  # deadline reached with fewer than `floor`


class Screen(StrEnum):
    ACCEPTED = "accepted"
    ALREADY = "already"  # identical redelivery: the recorded outcome, nothing changed
    CONFLICT = "conflict"
    NOT_ELIGIBLE = "not_eligible"
    REJECTED = "rejected"
    LATE = "late"


@dataclass(frozen=True)
class WindowTerms:
    run_id: str
    parent_version: int
    eligible: tuple[tuple[str, str], ...]  # (owner id, contribution id of its pinned attempt), by owner
    work_budget: int
    floor: int
    opened_at: float
    deadline: float  # clock time; the window is closed at and after it

    @property
    def owners(self) -> tuple[str, ...]:
        return tuple(owner for owner, _ in self.eligible)


@dataclass(frozen=True)
class Offered:
    verdict: Screen
    reason: str = ""
    state: WindowState = WindowState.OPEN
    committed_in: int | None = None  # the version that consumed it, once published

    @property
    def counted(self) -> bool:
        return self.verdict in (Screen.ACCEPTED, Screen.ALREADY)


class AggregationWindow:
    def __init__(self, terms: WindowTerms, clock: Clock = time.monotonic) -> None:
        self.terms = terms
        self.clock = clock
        self.state = WindowState.OPEN
        self.closure: Closure | None = None
        self.frozen: tuple[Contribution, ...] = ()  # set once, at closing, in sorted owner order
        self.version: int | None = None
        self.reason = ""
        self._accepted: dict[str, Contribution] = {}  # owner -> contribution

    @classmethod
    def open(cls, assignments: Sequence[Assignment], policy: SyncFedAvgPolicy, clock: Clock = time.monotonic) -> "AggregationWindow":
        """Pin the window's terms from the round's assignments, at the clock's current time."""
        if not assignments:
            raise PolicyError("a window needs at least one assignment")
        first = assignments[0]
        owners = [a.owner_id for a in assignments]
        for name in ("run_id", "base_version", "work_budget"):
            if len({getattr(a, name) for a in assignments}) != 1:
                raise PolicyError(f"a window's assignments must share one {name}")
        if len(set(owners)) != len(owners):
            raise PolicyError(f"one pinned attempt per owner, got owners {owners}")
        if policy.floor > len(owners):
            raise PolicyError(f"floor {policy.floor} exceeds the {len(owners)} eligible owners")
        opened = clock()
        eligible = tuple(sorted((a.owner_id, a.contribution_id) for a in assignments))
        terms = WindowTerms(first.run_id, int(first.base_version), eligible, first.work_budget, policy.floor, opened, opened + policy.deadline)
        return cls(terms, clock)

    @property
    def accepted_ids(self) -> tuple[str, ...]:
        return tuple(self._accepted[owner].contribution_id for owner in sorted(self._accepted))

    @property
    def excluded(self) -> tuple[str, ...]:
        """Eligible owners the frozen merge does not include (all of them if nothing was published)."""
        included = {c.assignment.owner_id for c in self.frozen} if self.state is not WindowState.ABANDONED else set()
        return tuple(owner for owner in self.terms.owners if owner not in included)

    def screen(self, contribution: Contribution) -> Offered | None:
        """Why `contribution` cannot be accepted now, or None if it can."""
        self.close_if_due()
        owner = contribution.assignment.owner_id
        recorded = next((c for c in self._accepted.values() if c.contribution_id == contribution.contribution_id), None)
        if recorded is not None:
            if recorded.content_digest == contribution.content_digest:
                return self._offered(Screen.ALREADY, "already accepted", committed_in=self._committed_in(recorded))
            return self._offered(Screen.CONFLICT, "this contribution id was accepted with different content")
        if self.state is not WindowState.OPEN:
            return self._offered(Screen.LATE, f"window {self.state} ({self.closure})")
        pinned = dict(self.terms.eligible).get(owner)
        if pinned != contribution.contribution_id:
            why = "not an eligible owner" if pinned is None else f"the pinned attempt is {pinned}"
            return self._offered(Screen.NOT_ELIGIBLE, why)
        assignment = contribution.assignment
        if assignment.run_id != self.terms.run_id or assignment.base_version != str(self.terms.parent_version):
            return self._offered(Screen.REJECTED, f"trained from {assignment.base_version}, the parent is {self.terms.parent_version}")
        if assignment.work_budget != self.terms.work_budget or contribution.steps != self.terms.work_budget:
            return self._offered(Screen.REJECTED, f"{contribution.steps} steps of budget {assignment.work_budget}, the window fixes {self.terms.work_budget}")
        return None

    def accept(self, contribution: Contribution) -> Offered:
        """Count `contribution` if the screen allows it; close the window once every owner is in."""
        if (refused := self.screen(contribution)) is not None:
            return refused
        self._accepted[contribution.assignment.owner_id] = contribution
        if len(self._accepted) == len(self.terms.eligible):
            self._close(Closure.COMPLETE)
        return self._offered(Screen.ACCEPTED)

    def close_if_due(self) -> Closure | None:
        """At or after the deadline, close an open window: with the accepted owners, or below the floor."""
        if self.state is WindowState.OPEN and self.clock() >= self.terms.deadline:
            self.close_at_deadline()
        return self.closure

    def close_at_deadline(self) -> Closure | None:
        """The deadline has passed by an authority other than this window's clock (the control store's)."""
        if self.state is WindowState.OPEN:
            self._close(Closure.DEADLINE if len(self._accepted) >= self.terms.floor else Closure.BELOW_FLOOR)
        return self.closure

    def restore(self, contribution: Contribution) -> None:
        """Count a contribution the authoritative records already accepted (a recovering leader)."""
        if self.state is not WindowState.OPEN:
            raise PolicyError(f"only an open window takes recovered contributions; this one is {self.state}")
        if dict(self.terms.eligible).get(contribution.assignment.owner_id) != contribution.contribution_id:
            raise PolicyError(f"{contribution.contribution_id} is not a pinned attempt of this window")
        self._accepted[contribution.assignment.owner_id] = contribution
        if len(self._accepted) == len(self.terms.eligible):
            self._close(Closure.COMPLETE)

    def adopt(self, closure: Closure, frozen: Sequence[Contribution]) -> None:
        """Take the cohort the authoritative records froze, whatever this window had accepted locally."""
        if self.state is not WindowState.OPEN and (self.closure, self.frozen) == (closure, tuple(frozen)):
            return
        if self.state is WindowState.PUBLISHED:
            raise PolicyError("the window already published")
        self._accepted = {c.assignment.owner_id: c for c in frozen}
        self.state, self.reason = WindowState.OPEN, ""
        self._close(closure)

    def published(self, version: int) -> None:
        if self.state is not WindowState.CLOSED:
            raise PolicyError(f"only a closed window publishes; this one is {self.state}")
        self.state, self.version = WindowState.PUBLISHED, version

    def abandon(self, reason: str) -> None:
        if self.state not in (WindowState.OPEN, WindowState.CLOSED):
            raise PolicyError(f"the window is already {self.state}")
        self.state, self.reason = WindowState.ABANDONED, reason

    def _close(self, closure: Closure) -> None:
        self.closure = closure
        self.frozen = tuple(self._accepted[owner] for owner in sorted(self._accepted))
        self.state = WindowState.CLOSED
        if closure is Closure.BELOW_FLOOR:
            self.abandon(f"{len(self._accepted)} of {len(self.terms.eligible)} owners, floor {self.terms.floor}")

    def _committed_in(self, contribution: Contribution) -> int | None:
        return self.version if self.state is WindowState.PUBLISHED and contribution in self.frozen else None

    def _offered(self, verdict: Screen, reason: str = "", committed_in: int | None = None) -> Offered:
        return Offered(verdict, reason, self.state, committed_in)
