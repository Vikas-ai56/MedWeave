"""`SyncBackboneFedAvg`: one window of same-base synchronous Backbone averaging (T5.2), durable (T5.3).

The run's manifest must pin the `sync-backbone-fedavg` policy (`policy.spec`), which requires
batch-v2. `open` pins a window on the round's assignments, all from the current head (the parent), in
the control store (`ControlStore.open_window`): parent, one attempt per eligible owner, fixed budget,
floor and deadline length. Opening it again is `ALREADY`; it never resets the window or its deadline.

Each owner's reply (`offer`) goes through, in order:

1. an assignment of another manifest (another run or preset) is refused; then the update payload is
   read and checked against the manifest's shared-tensor schema (T5.4: an update of another preset's
   Backbone is refused here, even when its cut shapes match) and the parent;
2. the window screens it (`policy.window`). A refused arrival writes nothing anywhere: no artifact
   copy, no control record;
3. the assignment must be exactly the one the store authorized for that attempt; then the update is
   replicated through C4 and admitted under the leader's fence;
4. the window accepts it.

**The deadline is the store's.** It runs on the control store's clock (in etcd, a lease granted for the
deadline at opening), and this coordinator asks the store whether it has passed (`window_remaining`).
It never compares its own clock with a time another process recorded. A replacement coordinator learns
the original deadline the same way, so a takeover neither resets nor extends the window.

**Closing.** When every eligible owner is in, or once the store says the deadline passed, the window
closes. The cohort is frozen durably first (`ControlStore.freeze_window`), and the store accepts exactly
the pinned attempts admitted at that moment. Only then is anything merged: the frozen updates, with the
policy's weights (`policy.fedavg`). The merge is replicated, and one `Publication` on the parent
consumes exactly the frozen cohort, which the store enforces, and records each included owner's cursor
after its budget. Excluded owners' attempts are aborted. Below the floor nothing is published and every
pinned attempt is aborted. If the parent is no longer the head (`PARENT_MOVED`), the window is
abandoned and nothing is aborted: the newer head decided those attempts.

**Recovery.** `recover` rebuilds the window from records alone:

- terms from the window record;
- accepted contributions from the pinned attempts the store admitted, their updates read back from
  their C4 artifacts by digest;
- the frozen cohort, if one was recorded.

A frozen window publishes its recorded cohort. Publishing it again is `ALREADY` with the same version:
the merge is deterministic, so the publication is identical.

Owners settle afterwards from the store's outcomes (`Hospital.reconcile`): an included owner promotes its
own staged Head/Tail, an excluded owner discards its staged state and keeps its committed checkpoint and
cursor.
"""

import math
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from torch import Tensor

from coordinator.artifacts.store import sha256
from coordinator.control.records import (
    AttemptRef,
    AttemptStatus,
    Publication,
    Verdict,
    VersionRecord,
    WindowRecord,
)
from coordinator.engine.manifest import Assignment, Contribution
from coordinator.policy.fedavg import (
    WEIGHTING,
    AggregationError,
    check_schema,
    contribution_weights,
    reduce_backbone,
)
from coordinator.policy.spec import PolicyError, SyncFedAvgPolicy, run_policy
from coordinator.policy.window import (
    AggregationWindow,
    Closure,
    Offered,
    Screen,
    WindowState,
    WindowTerms,
)
from coordinator.session.driver import SessionDriver, SessionError
from coordinator.session.hospital import OwnerResult
from coordinator.session.payload import (
    PayloadError,
    backbone_bytes,
    read_backbone,
    read_update,
)

Frozen = Callable[[WindowRecord], None]


@dataclass(frozen=True)
class WindowOutcome:
    state: WindowState
    closure: str
    included: tuple[str, ...]  # contribution ids the merge consumed, in owner order
    excluded: tuple[str, ...]  # eligible owners left out
    version: VersionRecord | None = None
    weights: tuple[tuple[str, float], ...] = ()
    detail: str = ""


def sync_policy(driver: SessionDriver) -> SyncFedAvgPolicy:
    try:
        policy = run_policy(driver.manifest, WEIGHTING)
    except PolicyError as error:
        raise SessionError(str(error)) from error
    if not isinstance(policy, SyncFedAvgPolicy):
        raise SessionError(f"the run's policy is {driver.manifest.aggregation_policy!r}, not synchronous averaging")
    return policy


class SyncBackboneFedAvg:
    def __init__(self, driver: SessionDriver, record: WindowRecord, on_frozen: Frozen | None = None) -> None:
        """A window from its durable record; use `open` or `recover`."""
        policy = sync_policy(driver)
        if (record.floor, record.deadline_seconds) != (policy.floor, policy.deadline):
            raise SessionError(f"window {record.parent_version} does not carry the run's floor and deadline")
        self.driver, self.record, self.on_frozen = driver, record, on_frozen
        self.parent = driver.control.version(driver.run_id, record.parent_version)
        self.parent_state = read_backbone(driver.artifacts.read(self.parent.artifact.digest), driver.run_id, record.parent_version)
        terms = WindowTerms(record.run_id, record.parent_version, record.eligible, record.work_budget, record.floor, time.monotonic(), math.inf)
        self.window = AggregationWindow(terms)  # its own clock never closes it: the store decides the deadline
        self.outcome: WindowOutcome | None = None
        self._updates: dict[str, dict[str, Tensor]] = {}
        self._lock = threading.Lock()
        self._restore()

    @classmethod
    def open(cls, driver: SessionDriver, assignments: Sequence[Assignment], on_frozen: Frozen | None = None) -> "SyncBackboneFedAvg":
        """Pin a window on the head for `assignments` in the store, or rejoin the identical one."""
        policy = sync_policy(driver)
        head = driver.control.head(driver.run_id)
        if {a.base_version for a in assignments} != {str(head.version)}:
            raise SessionError(f"a window opens on the head {head.version}; assignments are from {sorted({a.base_version for a in assignments})}")
        try:
            terms = AggregationWindow.open(assignments, policy).terms
        except PolicyError as error:
            raise SessionError(str(error)) from error
        record = WindowRecord(terms.run_id, terms.parent_version, terms.eligible, terms.work_budget, terms.floor, policy.deadline)
        opened = driver.control.open_window(driver.fence, record)
        if opened.verdict not in (Verdict.RECORDED, Verdict.ALREADY):
            raise SessionError(f"open_window: {opened.verdict} {opened.reason}")
        return cls(driver, opened.window, on_frozen)

    @classmethod
    def recover(cls, driver: SessionDriver, parent: int, on_frozen: Frozen | None = None) -> "SyncBackboneFedAvg":
        """The window on `parent` exactly as the store records it: terms, accepted updates, frozen cohort."""
        record = driver.control.window(driver.run_id, parent)
        if record is None:
            raise SessionError(f"no window on {parent}")
        return cls(driver, record, on_frozen)

    @property
    def remaining(self) -> float | None:
        """Seconds to the deadline as the store reports it (etcd: whole seconds of its lease)."""
        return self.driver.control.window_remaining(self.driver.run_id, self.record.parent_version)

    def offer(self, assignment: Assignment, result: OwnerResult, payload: bytes) -> Offered:
        """One owner's reply: screened, then admitted and accepted. Publishes if this closes the window."""
        with self._lock:
            self._check_deadline()
            if assignment.manifest_id != self.driver.manifest.manifest_id:
                return Offered(Screen.REJECTED, f"assignment is for manifest {assignment.manifest_id[:12]}, the run's is {self.driver.manifest.manifest_id[:12]}", self.window.state)
            try:
                update = read_update(payload, assignment.contribution_id)
                check_schema(self.driver.manifest.shared_tensors, update.state_dict, assignment.contribution_id)
            except (PayloadError, AggregationError) as error:
                return Offered(Screen.REJECTED, str(error), self.window.state)
            contribution = Contribution(assignment, sha256(payload), result.private_digest, result.summary.num_batches, result.summary.num_samples)
            if update.base_version != str(self.window.terms.parent_version):
                return Offered(Screen.REJECTED, f"update is from {update.base_version}", self.window.state)
            if (refused := self.window.screen(contribution)) is not None:
                self._finish_if_closed()
                return self._refreshed(refused)
            recorded = self.driver.control.attempt(self.driver.run_id, AttemptRef(assignment.task_id, assignment.attempt))
            if recorded is None or recorded.assignment != assignment:
                return Offered(Screen.REJECTED, "not the assignment the store authorized for this attempt", self.window.state)
            evidence = self.driver.artifacts.replicate("contribution", payload).evidence()
            admitted = self.driver.control.admit(self.driver.fence, contribution, evidence)
            if admitted.verdict not in (Verdict.RECORDED, Verdict.ALREADY):
                return Offered(Screen.REJECTED, f"admit {admitted.verdict}: {admitted.reason}", self.window.state)
            offered = self.window.accept(contribution)
            if offered.verdict is Screen.ACCEPTED:
                self._updates[assignment.owner_id] = dict(update.state_dict)
            self._finish_if_closed()
            return self._refreshed(offered)

    def close_if_due(self) -> WindowOutcome | None:
        """Close once the store says the deadline passed, then publish (or abandon); the outcome once ended."""
        with self._lock:
            self._check_deadline()
            self._finish_if_closed()
            return self.outcome

    def _check_deadline(self) -> None:
        if self.window.state is WindowState.OPEN and self.remaining == 0:
            self.window.close_at_deadline()

    def _restore(self) -> None:
        """Accepted contributions and any frozen cohort, from the store and the C4 artifacts."""
        control, run_id = self.driver.control, self.driver.run_id
        recovered: dict[str, Contribution] = {}
        for owner, contribution_id in self.record.eligible:
            _, task_id, attempt = contribution_id.rsplit("/", 2)
            state = control.attempt(run_id, AttemptRef(task_id, int(attempt)))
            if state is None or state.status not in (AttemptStatus.ADMITTED, AttemptStatus.COMMITTED):
                continue
            admitted = control.admitted(run_id, contribution_id)
            update = read_update(self.driver.artifacts.read(admitted.evidence.digest), contribution_id)
            check_schema(self.driver.manifest.shared_tensors, update.state_dict, contribution_id)
            self._updates[owner] = dict(update.state_dict)
            recovered[contribution_id] = admitted.contribution
        if self.record.is_frozen:
            missing = [cid for cid in self.record.frozen if cid not in recovered]
            if missing:
                raise SessionError(f"frozen contributions without admitted records: {missing}")
            self.window.adopt(Closure(self.record.closure), [recovered[cid] for cid in self.record.frozen])
            return
        for contribution in recovered.values():
            self.window.restore(contribution)

    def _finish_if_closed(self) -> None:
        if self.outcome is not None or self.window.state is WindowState.OPEN:
            return
        if not self._freeze():
            return
        if self.window.closure is Closure.BELOW_FLOOR:
            if self.window.state is not WindowState.ABANDONED:
                self.window.abandon(f"{len(self.window.frozen)} of {len(self.record.eligible)} owners, floor {self.record.floor}")
            self._abort(self.window.terms.owners)
            self.outcome = self._outcome(detail=self.window.reason)
            return
        frozen = self.window.frozen
        weights = contribution_weights({c.assignment.owner_id: c for c in frozen})
        merged = reduce_backbone(self.driver.manifest.shared_tensors, self.parent_state, {c.assignment.owner_id: self._updates[c.assignment.owner_id] for c in frozen}, weights)
        parent = self.window.terms.parent_version
        artifact = self.driver.artifacts.replicate("backbone", backbone_bytes(self.driver.run_id, parent + 1, merged)).evidence()
        publication = Publication(
            run_id=self.driver.run_id,
            parent_version=parent,
            new_version=parent + 1,
            accepted=tuple(sorted(AttemptRef(c.assignment.task_id, c.assignment.attempt) for c in frozen)),
            consumed=tuple(c.contribution_id for c in frozen),
            artifact=artifact,
            cursors=tuple(sorted((c.assignment.owner_id, c.next_cursor) for c in frozen)),
        )
        result = self.driver.control.publish(self.driver.fence, publication)
        ordered = tuple(sorted(weights.items()))
        if result.verdict in (Verdict.RECORDED, Verdict.ALREADY):
            self.window.published(result.version.version)
            self._abort(self.window.excluded)
            self.outcome = self._outcome(result.version, ordered)
        else:
            self._abandon(f"publish {result.verdict}: {result.reason}", ordered)

    def _freeze(self) -> bool:
        """Record the locally closed cohort, or adopt the one already recorded. False if the window ended."""
        frozen_ids = tuple(c.contribution_id for c in self.window.frozen)
        result = self.driver.control.freeze_window(self.driver.fence, self.driver.run_id, self.record.parent_version, str(self.window.closure), frozen_ids)
        if result.verdict is Verdict.CONFLICT:  # another leader froze it first: its cohort is the one that counts
            stored = result.window
            by_id = {c.contribution_id: c for c in self.window.frozen} | self._admitted(stored.frozen)
            self.window.adopt(Closure(stored.closure), [by_id[cid] for cid in stored.frozen])
        elif result.verdict is Verdict.PARENT_MOVED:
            self._abandon(f"freeze {result.verdict}: {result.reason}")
            return False
        elif result.verdict not in (Verdict.RECORDED, Verdict.ALREADY):
            raise SessionError(f"freeze_window: {result.verdict} {result.reason}")
        self.record = result.window
        if self.on_frozen is not None:
            self.on_frozen(self.record)
        return True

    def _admitted(self, contribution_ids: Sequence[str]) -> dict[str, Contribution]:
        found = {}
        for contribution_id in contribution_ids:
            admitted = self.driver.control.admitted(self.driver.run_id, contribution_id)
            update = read_update(self.driver.artifacts.read(admitted.evidence.digest), contribution_id)
            self._updates[admitted.contribution.assignment.owner_id] = dict(update.state_dict)
            found[contribution_id] = admitted.contribution
        return found

    def _abandon(self, reason: str, weights: tuple[tuple[str, float], ...] = ()) -> None:
        if self.window.state is not WindowState.ABANDONED:
            self.window.abandon(reason)
        self.outcome = self._outcome(weights=weights, detail=reason)

    def _abort(self, owners: Sequence[str]) -> None:
        pinned = dict(self.window.terms.eligible)
        for owner in owners:
            _, task_id, attempt = pinned[owner].rsplit("/", 2)
            self.driver.control.abort(self.driver.fence, self.driver.run_id, AttemptRef(task_id, int(attempt)))

    def _outcome(self, version: VersionRecord | None = None, weights: tuple[tuple[str, float], ...] = (), detail: str = "") -> WindowOutcome:
        included = tuple(c.contribution_id for c in self.window.frozen) if self.window.state is WindowState.PUBLISHED else ()
        return WindowOutcome(self.window.state, str(self.window.closure), included, self.window.excluded, version, weights, detail)

    def _refreshed(self, offered: Offered) -> Offered:
        """The verdict with the window's state and the contribution's version after any publication."""
        if offered.verdict is Screen.ACCEPTED and self.window.state is WindowState.PUBLISHED:
            return Offered(offered.verdict, offered.reason, self.window.state, self.window.version)
        return Offered(offered.verdict, offered.reason, self.window.state, offered.committed_in)
