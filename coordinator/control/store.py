"""The control-store contract both backends implement: in memory (T4.1) and etcd (C3).

Writes take the caller's `Fence` and check it against the live leader record in the same atomic step
as the change; a stale fence raises `StaleLeader` and writes nothing. Domain outcomes come back as a
`Result`: only `Verdict.RECORDED` changed anything. Every other verdict, including an identical
retry (`ALREADY`, which returns the recorded outcome), leaves the store exactly as it was.

Reads are authoritative (linearizable in etcd) and unfenced, so a former leader can still learn what
happened to its last request. `outcome` has the `staging.OutcomeSource` signature, so an owner settles
its staged private checkpoint directly from the store.

Aggregation windows (T5.3) are fenced writes like the others. A window's deadline is kept by the store
(in etcd as a lease), so a client learns the time left and never compares its clock with another's.

Leases are a backend concern: the etcd store keeps its leader lease alive; the contract only sees a
leader record that exists or does not.
"""

from typing import Any, Protocol

from coordinator.control.fence import Fence
from coordinator.control.records import (
    AdmittedContribution,
    ArtifactManifest,
    AttemptRef,
    AttemptState,
    Collection,
    Publication,
    Result,
    VersionRecord,
    WindowRecord,
)
from coordinator.engine.manifest import Assignment, Contribution, RunManifest
from coordinator.engine.staging import Outcome


class ControlStore(Protocol):
    # leadership
    def acquire_leadership(self, candidate_id: str) -> Fence: ...  # NotEligible, LeadershipHeld

    def resign(self, fence: Fence) -> None: ...  # StaleLeader

    def leader(self) -> Fence | None: ...

    # fenced writes
    def open_run(self, fence: Fence, manifest: RunManifest, artifact: ArtifactManifest) -> Result: ...

    def assign(self, fence: Fence, assignment: Assignment) -> Result: ...

    def abort(self, fence: Fence, run_id: str, attempt: AttemptRef) -> Result: ...

    def admit(self, fence: Fence, contribution: Contribution, evidence: ArtifactManifest) -> Result: ...

    def publish(self, fence: Fence, publication: Publication) -> Result: ...

    # artifact garbage collection (C4): condemn while unreferenced, delete copies, mark collected;
    # a publisher replicates again and rearms with the collection count it observed
    def condemn(self, fence: Fence, run_id: str, digest: str) -> Result: ...

    def collected(self, fence: Fence, run_id: str, digest: str) -> Result: ...

    def rearm(self, fence: Fence, run_id: str, digest: str, collections: int) -> Result: ...

    # aggregation windows (T5.3): opened on the head with pinned terms, frozen once with the cohort the
    # publication must consume; the deadline runs on the store's own clock
    def open_window(self, fence: Fence, window: WindowRecord) -> Result: ...

    def freeze_window(self, fence: Fence, run_id: str, parent: int, closure: str, frozen: tuple[str, ...]) -> Result: ...

    # authoritative reads
    def run(self, run_id: str) -> RunManifest | None: ...

    def head(self, run_id: str) -> VersionRecord | None: ...

    def version(self, run_id: str, version: int) -> VersionRecord | None: ...

    def cursor(self, run_id: str, owner_id: str) -> int | None: ...

    def attempt(self, run_id: str, attempt: AttemptRef) -> AttemptState | None: ...

    def admitted(self, run_id: str, contribution_id: str) -> AdmittedContribution | None:
        """An admitted contribution with its artifact evidence: what a successor needs to adopt it (C5)."""
        ...

    def outcome(self, contribution_id: str, base_version: str) -> Outcome: ...

    def collections(self, run_id: str) -> dict[str, Collection]: ...

    def window(self, run_id: str, parent: int) -> WindowRecord | None: ...

    def window_remaining(self, run_id: str, parent: int) -> float | None:
        """Seconds until the window's deadline on the store's clock (0 once passed); None without a window."""
        ...

    def snapshot(self) -> dict[str, Any]:
        """Every authoritative record and the store revision, for "nothing changed" comparisons."""
        ...
