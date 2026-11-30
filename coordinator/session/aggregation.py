"""`SyncBackboneFedAvg`: one window of same-base synchronous Backbone averaging in a session (T5.2).

The run's manifest must pin the `sync-backbone-fedavg` policy (`policy.spec`), which requires
batch-v2. A window is opened on the round's assignments, all from the current head (the parent). Each
owner's reply (`offer`) goes through, in order:

1. the update payload is read and checked against the manifest's tensor schema and the parent;
2. the window screens it (`policy.window`). A refused arrival writes nothing anywhere: no artifact
   copy, no control record;
3. the update is replicated through C4 and admitted under the leader's fence;
4. the window accepts it.

When the window closes (every owner in, or at the deadline: `close_if_due`) its accepted contribution
ids are frozen. With at least the floor, the frozen updates are merged (`policy.fedavg`) with the
policy's weights, the merge is replicated, and one `Publication` on the parent records the new version,
the frozen attempts and contributions, and each included owner's cursor after its budget. The eligible
owners left out are aborted in the store. Below the floor nothing is published and every pinned attempt
is aborted. If the parent is no longer the head (`PARENT_MOVED`), the window is abandoned and nothing
is aborted: the newer head decided those attempts.

Owners settle afterwards from the store's outcomes (`Hospital.reconcile`): an included owner promotes its
own staged Head/Tail, an excluded owner discards its staged state and keeps its committed checkpoint and
cursor.
"""

import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass

from torch import Tensor

from coordinator.artifacts.store import sha256
from coordinator.control.records import AttemptRef, Publication, Verdict, VersionRecord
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
    Clock,
    Offered,
    Screen,
    WindowState,
)
from coordinator.session.driver import SessionDriver, SessionError
from coordinator.session.hospital import OwnerResult
from coordinator.session.payload import (
    PayloadError,
    backbone_bytes,
    read_backbone,
    read_update,
)


@dataclass(frozen=True)
class WindowOutcome:
    state: WindowState
    closure: str
    included: tuple[str, ...]  # contribution ids the merge consumed, in owner order
    excluded: tuple[str, ...]  # eligible owners left out
    version: VersionRecord | None = None
    weights: tuple[tuple[str, float], ...] = ()
    detail: str = ""


class SyncBackboneFedAvg:
    def __init__(self, driver: SessionDriver, assignments: Sequence[Assignment], clock: Clock = time.monotonic) -> None:
        try:
            policy = run_policy(driver.manifest, WEIGHTING)
        except PolicyError as error:
            raise SessionError(str(error)) from error
        if not isinstance(policy, SyncFedAvgPolicy):
            raise SessionError(f"the run's policy is {driver.manifest.aggregation_policy!r}, not synchronous averaging")
        head = driver.control.head(driver.run_id)
        if {a.base_version for a in assignments} != {str(head.version)}:
            raise SessionError(f"a window opens on the head {head.version}; assignments are from {sorted({a.base_version for a in assignments})}")
        self.driver = driver
        self.window = AggregationWindow.open(assignments, policy, clock)
        self.parent = head
        self.parent_state = read_backbone(driver.artifacts.read(head.artifact.digest), driver.run_id, head.version)
        self.outcome: WindowOutcome | None = None
        self._updates: dict[str, dict[str, Tensor]] = {}
        self._lock = threading.Lock()

    def offer(self, assignment: Assignment, result: OwnerResult, payload: bytes) -> Offered:
        """One owner's reply: screened, then admitted and accepted. Publishes if this closes the window."""
        with self._lock:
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
        """Close at the deadline and publish (or abandon); the outcome once the window has ended."""
        with self._lock:
            self.window.close_if_due()
            self._finish_if_closed()
            return self.outcome

    def _finish_if_closed(self) -> None:
        if self.outcome is not None or self.window.state is WindowState.OPEN:
            return
        if self.window.state is WindowState.ABANDONED:  # below the floor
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
            self.window.abandon(f"publish {result.verdict}: {result.reason}")
            self.outcome = self._outcome(weights=ordered, detail=self.window.reason)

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
