"""Records of the authoritative training history, and the results control operations return.

One run has one history: version 0 (the initial Backbone, recorded by `open_run`) and then one
`VersionRecord` per publication, each naming its parent. A publication records, together, its expected
parent, the new version, the accepted attempts, the consumed contribution ids, the artifact manifest
of the new checkpoint and the affected owners' cursors after it.

Contributions reuse `coordinator.engine.manifest` (`Assignment`, `Contribution`, contribution id
`run/task/attempt`); outcomes reuse `coordinator.engine.staging.Outcome`, so an owner settles its staged
private checkpoint straight from the store (`ControlStore.outcome` is an `OutcomeSource`).
"""

from dataclasses import asdict, dataclass
from enum import StrEnum

from coordinator.control.fence import Fence, FenceCheck
from coordinator.engine.fingerprint import fingerprint
from coordinator.engine.manifest import Assignment, Contribution
from coordinator.engine.staging import Outcome

MIN_ARTIFACT_REGIONS = 3  # distinct hospital regions holding a verified copy (plan §3.2)


class ControlError(Exception):
    """A control operation could not be attempted."""


class StaleLeader(ControlError):
    """The presented fence is not the live leader record; nothing was written."""

    def __init__(self, check: FenceCheck, presented: Fence) -> None:
        super().__init__(f"{presented.holder_id} epoch {presented.epoch}: {check}")
        self.check, self.presented = check, presented


class NotEligible(ControlError):
    """Only hospitals may lead MedWeave."""


class WrongGeneration(ControlError):
    """The control cluster belongs to another generation than the client expects (C6)."""

    def __init__(self, cluster: str | None, client: str) -> None:
        super().__init__(f"the cluster is generation {cluster!r}, this client expects {client!r}")
        self.cluster, self.client = cluster, client


class LeadershipHeld(ControlError):
    """A live leader record exists; acquisition waits until it ends."""

    def __init__(self, current: Fence) -> None:
        super().__init__(f"{current.holder_id} leads (epoch {current.epoch})")
        self.current = current


@dataclass(frozen=True)
class ArtifactManifest:
    """Evidence for a content-addressed artifact: its digest, its manifest name and verified copies.

    `regions` lists the hospitals whose regional store holds a copy whose SHA-256 was checked against
    the actual object. C4 produces this evidence; T4.1's contract tests use fixtures.
    """

    digest: str
    uri: str
    regions: tuple[str, ...]


@dataclass(frozen=True, order=True)
class AttemptRef:
    task_id: str
    attempt: int


@dataclass(frozen=True)
class Publication:
    """A request to publish `new_version` on top of `parent_version`. Its content is its identity."""

    run_id: str
    parent_version: int
    new_version: int
    accepted: tuple[AttemptRef, ...]
    consumed: tuple[str, ...]  # contribution ids
    artifact: ArtifactManifest
    cursors: tuple[tuple[str, int], ...]  # (owner, cursor after this version), for affected owners only

    @property
    def publication_id(self) -> str:
        return fingerprint(asdict(self))


@dataclass(frozen=True)
class VersionRecord:
    run_id: str
    version: int
    parent: int | None  # None for version 0
    artifact: ArtifactManifest
    publication_id: str | None  # None for version 0
    accepted: tuple[AttemptRef, ...] = ()
    consumed: tuple[str, ...] = ()
    cursors: tuple[tuple[str, int], ...] = ()
    published_by: tuple[str, int] | None = None  # (holder, epoch) of the leader that published it


class AttemptStatus(StrEnum):
    OPEN = "open"  # assigned, nothing admitted yet
    ADMITTED = "admitted"  # its contribution is admitted and waits for a publication
    COMMITTED = "committed"  # consumed by a published version
    ABORTED = "aborted"
    SUPERSEDED = "superseded"  # a newer attempt of the same task was assigned


SETTLED = frozenset({AttemptStatus.COMMITTED, AttemptStatus.ABORTED, AttemptStatus.SUPERSEDED})


@dataclass(frozen=True)
class AttemptState:
    assignment: Assignment
    status: AttemptStatus
    contribution_digest: str | None = None  # `Contribution.content_digest` once admitted
    committed_in: int | None = None


@dataclass(frozen=True)
class AdmittedContribution:
    contribution: Contribution
    evidence: ArtifactManifest


class CollectionStatus(StrEnum):
    """Garbage collection of one artifact digest in one run (C4). A digest with no record is live."""

    CONDEMNED = "condemned"  # unreferenced when condemned; its copies are being deleted
    COLLECTED = "collected"  # its copies are deleted; it must be replicated again and rearmed before use
    LIVE = "live"  # rearmed after a collection: usable again


@dataclass(frozen=True)
class Collection:
    digest: str
    status: CollectionStatus
    collections: int  # completed collections of this digest; a rearm names the count it observed


USABLE = frozenset({CollectionStatus.LIVE})


CLOSURES = ("complete", "deadline", "below_floor")  # how an aggregation window closed (policy.window.Closure)


@dataclass(frozen=True)
class WindowRecord:
    """One aggregation window's durable record (T5.3): its pinned terms and, once closed, its frozen cohort.

    The terms never change after opening. The deadline is `deadline_seconds` after opening on the
    control store's own clock (in etcd: a lease); no client clock value is stored. `frozen` lists the
    contribution ids the merge must consume, in owner order; `closure` says how the window closed.
    """

    run_id: str
    parent_version: int
    eligible: tuple[tuple[str, str], ...]  # (owner id, contribution id of its pinned attempt), by owner
    work_budget: int
    floor: int
    deadline_seconds: float
    closure: str | None = None
    frozen: tuple[str, ...] = ()

    @property
    def terms(self) -> "WindowRecord":
        return WindowRecord(self.run_id, self.parent_version, self.eligible, self.work_budget, self.floor, self.deadline_seconds)

    @property
    def is_frozen(self) -> bool:
        return self.closure is not None


class Verdict(StrEnum):
    RECORDED = "recorded"  # this call changed the history
    ALREADY = "already"  # an identical request was applied before: its recorded outcome, nothing changed
    CONFLICT = "conflict"  # same identity, different content
    SUPERSEDED = "superseded"  # the attempt is no longer the authorized one
    UNKNOWN = "unknown"  # names a run, task or attempt the history does not have
    REJECTED = "rejected"  # breaks a rule (base, cursor, budget, evidence, ...)
    PARENT_MOVED = "parent_moved"  # publish: the expected parent is no longer the head


CHANGED = frozenset({Verdict.RECORDED})


@dataclass(frozen=True)
class Result:
    verdict: Verdict
    reason: str = ""
    version: VersionRecord | None = None  # publish and open_run
    attempt: AttemptState | None = None  # assign, abort, admit
    outcome: Outcome | None = None  # admit: the contribution's outcome as recorded
    collection: Collection | None = None  # condemn, collected, rearm
    window: WindowRecord | None = None  # open_window, freeze_window

    @property
    def changed(self) -> bool:
        return self.verdict in CHANGED
