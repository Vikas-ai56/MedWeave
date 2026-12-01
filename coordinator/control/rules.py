"""The decisions behind every control write, as pure functions of one run's state.

Each `check_*` returns a `Result` when the request must not change anything (a rejection, or the
recorded outcome of an identical earlier request) and None when it may proceed. A backend reads the
state, calls the check and applies the change in one atomic step together with the fence check: the
in-memory store under its lock, the etcd store (C3) as one transaction comparing what it read.

Policy assumed here (same-base publication, as in sequential and synchronous averaging): work is
assigned from the head version, and a publication consumes only contributions trained from its
parent. Bounded staleness (FedBuff) will relax `base == parent` in its own policy.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace

from coordinator.control.fence import Fence
from coordinator.control.records import (
    CLOSURES,
    MIN_ARTIFACT_REGIONS,
    SETTLED,
    USABLE,
    AdmittedContribution,
    ArtifactManifest,
    AttemptRef,
    AttemptState,
    AttemptStatus,
    Collection,
    CollectionStatus,
    Publication,
    Result,
    Verdict,
    VersionRecord,
    WindowRecord,
)
from coordinator.engine.manifest import Assignment, Contribution, RunManifest
from coordinator.engine.staging import ABORTED, UNKNOWN, Outcome, committed


@dataclass(frozen=True)
class RunState:
    manifest: RunManifest
    versions: Mapping[int, VersionRecord]
    attempts: Mapping[str, Mapping[int, AttemptState]]  # task id -> attempt -> state
    contributions: Mapping[str, AdmittedContribution]  # contribution id -> admitted contribution
    cursors: Mapping[str, int]  # owner -> committed sampler cursor
    collections: Mapping[str, Collection] = field(default_factory=dict)  # digest -> garbage-collection record
    windows: Mapping[int, WindowRecord] = field(default_factory=dict)  # parent version -> aggregation window (T5.3)

    @property
    def head(self) -> VersionRecord:
        return self.versions[max(self.versions)]

    def latest(self, task_id: str) -> AttemptState | None:
        attempts = self.attempts.get(task_id, {})
        return attempts[max(attempts)] if attempts else None


def _no(verdict: Verdict, reason: str, **fields) -> Result:
    return Result(verdict, reason, **fields)


def durability_problem(artifact: ArtifactManifest, hospitals: Iterable[str]) -> str | None:
    """Why `artifact` is not durable evidence: too few distinct hospital regions, or missing names."""
    if not artifact.digest or not artifact.uri:
        return "artifact needs a digest and a manifest name"
    regions = set(artifact.regions)
    if not regions <= set(hospitals):
        return f"copies outside hospital regions: {sorted(regions - set(hospitals))}"
    if len(regions) < MIN_ARTIFACT_REGIONS or len(regions) != len(artifact.regions):
        return f"needs {MIN_ARTIFACT_REGIONS} distinct hospital regions, got {list(artifact.regions)}"
    return None


def check_open_run(existing: RunState | None, manifest: RunManifest, artifact: ArtifactManifest, hospitals: Iterable[str]) -> Result | None:
    if existing is not None:
        genesis = existing.versions[0]
        if existing.manifest == manifest and genesis.artifact == artifact:
            return _no(Verdict.ALREADY, "run already open", version=genesis)
        return _no(Verdict.CONFLICT, "run id already open with a different manifest or initial artifact")
    if not set(manifest.participants) <= set(hospitals):
        return _no(Verdict.REJECTED, f"participants must be hospitals: {sorted(set(manifest.participants) - set(hospitals))}")
    if problem := durability_problem(artifact, hospitals):
        return _no(Verdict.REJECTED, problem)
    return None


def check_assign(state: RunState | None, fence: Fence, assignment: Assignment) -> Result | None:
    if state is None:
        return _no(Verdict.UNKNOWN, f"run {assignment.run_id} is not open")
    recorded = state.attempts.get(assignment.task_id, {}).get(assignment.attempt)
    if recorded is not None:
        if recorded.assignment == assignment:
            return _no(Verdict.ALREADY, "attempt already assigned", attempt=recorded)
        return _no(Verdict.CONFLICT, "attempt already assigned with different content", attempt=recorded)
    latest = state.latest(assignment.task_id)
    if latest is not None and assignment.attempt < latest.assignment.attempt:
        return _no(Verdict.SUPERSEDED, f"attempt {latest.assignment.attempt} is newer", attempt=latest)
    if latest is not None and latest.status is AttemptStatus.COMMITTED:
        return _no(Verdict.REJECTED, "task already committed", attempt=latest)
    expected_attempt = 1 if latest is None else latest.assignment.attempt + 1
    problems = [
        (assignment.attempt != expected_attempt, f"attempt must be {expected_attempt}"),
        (assignment.manifest_id != state.manifest.manifest_id, "manifest id does not match the run"),
        (assignment.owner_id not in state.manifest.participants, "owner is not a participant"),
        (assignment.provider_id not in state.manifest.participants, "provider is not a participant"),
        (assignment.lease_epoch != fence.epoch, f"lease epoch must be the leader's epoch {fence.epoch}"),
        (assignment.base_version != str(state.head.version), f"base must be the head version {state.head.version}"),
        (assignment.sampler_cursor != state.cursors[assignment.owner_id], f"cursor must be the owner's committed {state.cursors[assignment.owner_id]}"),
    ]  # fmt: skip
    for failed, reason in problems:
        if failed:
            return _no(Verdict.REJECTED, reason)
    return None


def check_abort(state: RunState | None, ref: AttemptRef) -> Result | None:
    recorded = None if state is None else state.attempts.get(ref.task_id, {}).get(ref.attempt)
    if recorded is None:
        return _no(Verdict.UNKNOWN, f"no attempt {ref}")
    if recorded.status is AttemptStatus.ABORTED:
        return _no(Verdict.ALREADY, "attempt already aborted", attempt=recorded)
    if recorded.status is AttemptStatus.SUPERSEDED:
        return _no(Verdict.SUPERSEDED, "a newer attempt was assigned", attempt=recorded)
    if recorded.status is AttemptStatus.COMMITTED:
        return _no(Verdict.REJECTED, "attempt already committed", attempt=recorded)
    return None


def check_admit(state: RunState | None, contribution: Contribution, evidence: ArtifactManifest, hospitals: Iterable[str]) -> Result | None:
    assignment = contribution.assignment
    if state is None:
        return _no(Verdict.UNKNOWN, f"run {assignment.run_id} is not open")
    admitted = state.contributions.get(contribution.contribution_id)
    if admitted is not None:
        recorded = state.attempts[assignment.task_id][assignment.attempt]
        if admitted.contribution == contribution and admitted.evidence == evidence:
            return _no(Verdict.ALREADY, "contribution already admitted", attempt=recorded, outcome=outcome_of(state, contribution.contribution_id))
        return _no(Verdict.CONFLICT, "contribution id already admitted with different content", attempt=recorded)
    recorded = state.attempts.get(assignment.task_id, {}).get(assignment.attempt)
    latest = state.latest(assignment.task_id)
    if recorded is None:
        if latest is not None and assignment.attempt < latest.assignment.attempt:
            return _no(Verdict.SUPERSEDED, f"attempt {latest.assignment.attempt} is newer", attempt=latest)
        return _no(Verdict.UNKNOWN, f"no authorized attempt {assignment.task_id}/{assignment.attempt}")
    if recorded.assignment != assignment:
        return _no(Verdict.CONFLICT, "contribution is not bound to the authorized assignment", attempt=recorded)
    if recorded.status in SETTLED:
        return _no(Verdict.SUPERSEDED, f"attempt is {recorded.status}", attempt=recorded)
    if assignment.base_version != str(state.head.version):
        return _no(Verdict.SUPERSEDED, f"trained from {assignment.base_version}, head is {state.head.version}", attempt=recorded)
    window = state.windows.get(state.head.version)
    if window is not None and window.is_frozen:
        return _no(Verdict.SUPERSEDED, f"the window on {window.parent_version} is frozen", attempt=recorded)
    if not 0 < contribution.steps <= assignment.work_budget:
        return _no(Verdict.REJECTED, f"steps {contribution.steps} outside 1..{assignment.work_budget}")
    if evidence.digest != contribution.shared_digest:
        return _no(Verdict.REJECTED, "evidence is not for this contribution's shared update")
    if problem := durability_problem(evidence, hospitals):
        return _no(Verdict.REJECTED, problem)
    if blocked := collection_block(state, evidence.digest):
        return _no(Verdict.REJECTED, blocked)
    return None


def check_publish(state: RunState | None, publication: Publication, hospitals: Iterable[str]) -> Result | None:
    if state is None:
        return _no(Verdict.UNKNOWN, f"run {publication.run_id} is not open")
    for record in state.versions.values():
        if record.publication_id == publication.publication_id:
            return _no(Verdict.ALREADY, "publication already committed", version=record)
    head = state.head.version
    if publication.parent_version != head:
        return _no(Verdict.PARENT_MOVED, f"expected parent {publication.parent_version}, head is {head}", version=state.head)
    if publication.new_version != head + 1:
        return _no(Verdict.REJECTED, f"new version must be {head + 1}")
    window = state.windows.get(head)
    if window is not None:
        if window.closure is None or window.closure == "below_floor":
            return _no(Verdict.REJECTED, f"the window on {head} has no cohort to publish ({window.closure})")
        if tuple(publication.consumed) != window.frozen:
            return _no(Verdict.REJECTED, f"a windowed publication consumes exactly the frozen cohort {list(window.frozen)}")
    if not publication.consumed or len(set(publication.consumed)) != len(publication.consumed):
        return _no(Verdict.REJECTED, "consumed contributions must be non-empty and distinct")
    used = []
    for contribution_id in publication.consumed:
        admitted = state.contributions.get(contribution_id)
        if admitted is None:
            return _no(Verdict.REJECTED, f"{contribution_id} is not admitted")
        assignment = admitted.contribution.assignment
        if state.attempts[assignment.task_id][assignment.attempt].status is not AttemptStatus.ADMITTED:
            return _no(Verdict.REJECTED, f"{contribution_id} is no longer waiting for publication")
        if assignment.base_version != str(head):
            return _no(Verdict.REJECTED, f"{contribution_id} was trained from {assignment.base_version}, not the parent")
        used.append(admitted.contribution)
    if sorted(publication.accepted) != sorted(AttemptRef(c.assignment.task_id, c.assignment.attempt) for c in used):
        return _no(Verdict.REJECTED, "accepted attempts must be exactly the consumed contributions' attempts")
    owners = [c.assignment.owner_id for c in used]
    if len(set(owners)) != len(owners):
        return _no(Verdict.REJECTED, "one contribution per owner per version")
    expected = {c.assignment.owner_id: c.next_cursor for c in used}
    if dict(publication.cursors) != expected or len(publication.cursors) != len(expected):
        return _no(Verdict.REJECTED, f"cursors must be {sorted(expected.items())}")
    for c in used:
        if state.cursors[c.assignment.owner_id] != c.assignment.sampler_cursor:
            return _no(Verdict.REJECTED, f"{c.assignment.owner_id}'s cursor moved since its assignment")
    if problem := durability_problem(publication.artifact, hospitals):
        return _no(Verdict.REJECTED, problem)
    if blocked := collection_block(state, publication.artifact.digest):
        return _no(Verdict.REJECTED, blocked)
    return None


# Aggregation windows (T5.3). A window pins its terms when it opens on the head; its deadline runs on
# the store's own clock (etcd: a lease), so no client clock value is ever stored or compared. Freezing
# records the cohort once: exactly the window's pinned attempts admitted at that moment, in owner order.
# A publication on a windowed parent must consume exactly that cohort, and nothing more is admitted
# to a frozen window, so a replacement leader reads which contributions count from these records.


def _attempt_of(state: RunState, contribution_id: str) -> AttemptState | None:
    _, task_id, attempt = contribution_id.rsplit("/", 2)
    return state.attempts.get(task_id, {}).get(int(attempt))


def window_cohort(state: RunState, window: WindowRecord) -> tuple[str, ...]:
    """The pinned attempts admitted now, in owner order: what a freeze must record."""
    admitted = []
    for _, contribution_id in window.eligible:
        recorded = _attempt_of(state, contribution_id)
        if recorded is not None and recorded.status is AttemptStatus.ADMITTED:
            admitted.append(contribution_id)
    return tuple(admitted)


def check_open_window(state: RunState | None, window: WindowRecord) -> Result | None:
    if state is None:
        return _no(Verdict.UNKNOWN, f"run {window.run_id} is not open")
    existing = state.windows.get(window.parent_version)
    if existing is not None:
        if existing.terms == window.terms:
            return _no(Verdict.ALREADY, "window already open", window=existing)
        return _no(Verdict.CONFLICT, "a window with other terms is open on this parent", window=existing)
    if window.is_frozen or window.frozen:
        return _no(Verdict.REJECTED, "a window opens without a cohort")
    if window.parent_version != state.head.version:
        return _no(Verdict.PARENT_MOVED, f"a window opens on the head {state.head.version}", version=state.head)
    owners = [owner for owner, _ in window.eligible]
    problems = [
        (not owners or owners != sorted(set(owners)), "eligible owners must be distinct and in order"),
        (not set(owners) <= set(state.manifest.participants), "eligible owners must be participants"),
        (any(len(cid.split("/")) != 3 or cid.split("/")[0] != window.run_id for _, cid in window.eligible), "pinned attempts must be run/task/attempt of this run"),
        (not 1 <= window.floor <= len(owners), f"floor must be 1..{len(owners)}"),
        (window.work_budget < 1 or not window.deadline_seconds > 0, "budget and deadline must be positive"),
    ]  # fmt: skip
    for failed, reason in problems:
        if failed:
            return _no(Verdict.REJECTED, reason)
    return None


def check_freeze_window(
    state: RunState | None, parent: int, closure: str, frozen: tuple[str, ...], deadline_passed: bool
) -> Result | None:
    window = None if state is None else state.windows.get(parent)
    if window is None:
        return _no(Verdict.UNKNOWN, f"no window on {parent}")
    if window.is_frozen:
        if (window.closure, window.frozen) == (closure, tuple(frozen)):
            return _no(Verdict.ALREADY, "window already frozen", window=window)
        return _no(Verdict.CONFLICT, "window already frozen with another cohort", window=window)
    if closure not in CLOSURES:
        return _no(Verdict.REJECTED, f"closure must be one of {list(CLOSURES)}")
    if state.head.version != parent:
        return _no(Verdict.PARENT_MOVED, f"the head is {state.head.version}", version=state.head)
    cohort = window_cohort(state, window)
    if tuple(frozen) != cohort:
        return _no(Verdict.REJECTED, f"the cohort is the pinned attempts admitted now: {list(cohort)}")
    complete = len(cohort) == len(window.eligible)
    problems = {
        "complete": (not complete, "not every eligible owner is admitted"),
        "deadline": (not deadline_passed or len(cohort) < window.floor, "a deadline closure needs the deadline passed and the floor met"),
        "below_floor": (not deadline_passed or len(cohort) >= window.floor, "a below-floor closure needs the deadline passed and the floor missed"),
    }
    failed, reason = problems[closure]
    return _no(Verdict.REJECTED, reason) if failed else None


def freeze_record(window: WindowRecord, closure: str, frozen: tuple[str, ...]) -> WindowRecord:
    return replace(window, closure=closure, frozen=tuple(frozen))


# Garbage collection of artifacts (C4). Objects live in regional stores and references in this store;
# no transaction spans both. Cleanup therefore condemns a digest here first (only while nothing
# references it), deletes its copies, then marks it collected. Admission and publication refuse a
# condemned or collected digest; a publisher replicates it again after seeing `collected` and rearms it
# with the collection count it observed, so a rearm that predates a later collection is refused.


def referenced(state: RunState, digest: str) -> bool:
    """Whether a committed version or an admitted contribution (needed for recovery) names `digest`."""
    return any(record.artifact.digest == digest for record in state.versions.values()) or any(
        admitted.evidence.digest == digest for admitted in state.contributions.values()
    )


def collection_block(state: RunState, digest: str) -> str | None:
    record = state.collections.get(digest)
    if record is not None and record.status not in USABLE:
        return f"artifact {digest} is {record.status}: replicate it again and rearm it after collection {record.collections}"
    return None


def check_condemn(state: RunState | None, digest: str) -> Result | None:
    if state is None:
        return _no(Verdict.UNKNOWN, "run is not open")
    record = state.collections.get(digest)
    if record is not None and record.status is CollectionStatus.CONDEMNED:
        return _no(Verdict.ALREADY, "already condemned", collection=record)
    if referenced(state, digest):
        return _no(Verdict.REJECTED, f"artifact {digest} is referenced")
    return None


def condemn_record(state: RunState, digest: str) -> Collection:
    previous = state.collections.get(digest)
    return Collection(digest, CollectionStatus.CONDEMNED, previous.collections if previous else 0)


def check_collected(state: RunState | None, digest: str) -> Result | None:
    record = None if state is None else state.collections.get(digest)
    if record is None:
        return _no(Verdict.UNKNOWN, f"artifact {digest} was never condemned")
    if record.status is CollectionStatus.COLLECTED:
        return _no(Verdict.ALREADY, "already collected", collection=record)
    if record.status is not CollectionStatus.CONDEMNED:
        return _no(Verdict.REJECTED, f"artifact {digest} is {record.status}, not condemned")
    return None


def collected_record(state: RunState, digest: str) -> Collection:
    return Collection(digest, CollectionStatus.COLLECTED, state.collections[digest].collections + 1)


def check_rearm(state: RunState | None, digest: str, collections: int) -> Result | None:
    if state is None:
        return _no(Verdict.UNKNOWN, "run is not open")
    record = state.collections.get(digest)
    if record is None or (record.status is CollectionStatus.LIVE and record.collections == collections):
        return _no(Verdict.ALREADY, "artifact is live", collection=record)
    if record.status is not CollectionStatus.COLLECTED:
        return _no(Verdict.REJECTED, f"artifact {digest} is {record.status}: wait until it is collected", collection=record)
    if record.collections != collections:
        return _no(Verdict.REJECTED, f"observed collection {collections}, the store has {record.collections}", collection=record)
    return None


def rearm_record(state: RunState, digest: str) -> Collection:
    return Collection(digest, CollectionStatus.LIVE, state.collections[digest].collections)


def outcome_of(state: RunState | None, contribution_id: str, base_version: str | None = None) -> Outcome:
    """The authoritative outcome of a contribution, as `staging` settles it.

    Committed once a published version consumed it. Aborted if its attempt was aborted or
    superseded, or if the head has moved past its base without it (same-base publication can no
    longer accept it). Unknown otherwise.
    """
    if state is None:
        return UNKNOWN
    for record in state.versions.values():
        if contribution_id in record.consumed:
            return committed(record.version)
    _, task_id, attempt = contribution_id.rsplit("/", 2)
    recorded = state.attempts.get(task_id, {}).get(int(attempt))
    if recorded is not None:
        if recorded.status in (AttemptStatus.ABORTED, AttemptStatus.SUPERSEDED):
            return ABORTED
        base_version = recorded.assignment.base_version
    if base_version is not None and state.head.version > int(base_version):
        return ABORTED
    return UNKNOWN


# The records a permitted write produces. Backends store them; neither builds records itself.


def genesis_records(manifest: RunManifest, artifact: ArtifactManifest, fence: Fence) -> tuple[VersionRecord, dict[str, int]]:
    genesis = VersionRecord(manifest.run_id, 0, None, artifact, None, published_by=(fence.holder_id, fence.epoch))
    return genesis, dict.fromkeys(manifest.participants, 0)


def assign_records(state: RunState, assignment: Assignment) -> dict[int, AttemptState]:
    """The task's attempts to write: earlier open or admitted attempts superseded, the new one open."""
    changed = {
        number: replace(previous, status=AttemptStatus.SUPERSEDED)
        for number, previous in state.attempts.get(assignment.task_id, {}).items()
        if previous.status in (AttemptStatus.OPEN, AttemptStatus.ADMITTED)
    }
    changed[assignment.attempt] = AttemptState(assignment, AttemptStatus.OPEN)
    return changed


def abort_record(state: RunState, ref: AttemptRef) -> AttemptState:
    return replace(state.attempts[ref.task_id][ref.attempt], status=AttemptStatus.ABORTED)


def admit_records(state: RunState, contribution: Contribution, evidence: ArtifactManifest) -> tuple[AdmittedContribution, AttemptState]:
    assignment = contribution.assignment
    recorded = state.attempts[assignment.task_id][assignment.attempt]
    return AdmittedContribution(contribution, evidence), replace(
        recorded, status=AttemptStatus.ADMITTED, contribution_digest=contribution.content_digest
    )


def publish_records(state: RunState, publication: Publication, fence: Fence) -> tuple[VersionRecord, list[AttemptState], dict[str, int]]:
    """The new version, the attempts it commits and the owners' cursors after it."""
    record = VersionRecord(
        publication.run_id,
        publication.new_version,
        publication.parent_version,
        publication.artifact,
        publication.publication_id,
        tuple(sorted(publication.accepted)),
        publication.consumed,
        tuple(sorted(publication.cursors)),
        (fence.holder_id, fence.epoch),
    )
    attempts = [
        replace(state.attempts[ref.task_id][ref.attempt], status=AttemptStatus.COMMITTED, committed_in=record.version)
        for ref in publication.accepted
    ]
    return record, attempts, dict(publication.cursors)
