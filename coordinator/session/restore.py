"""Reconcile hospitals with a control history restored from an earlier snapshot (C6).

After a disaster restore the control store holds the history up to the snapshot, under a new
generation. Hospitals keep their own state, which may be ahead of that history: a private checkpoint
promoted from a publication after the snapshot, or a staged contribution the restored store never
admitted. Artifacts from after the snapshot may also survive in the regions. None of that is in the
restored history, and none of it may be trained from or promoted.

`reconcile_restored(driver)` runs before any training or promotion, and before `recovery.recover`:

1. `verify_history`: every version's Backbone and every consumed contribution's update in the
   restored history has verified copies in three hospital regions. An update admitted but not yet
   published at the snapshot is referenced too (recovery may adopt it): its actual copies are counted
   and reported, and `recovery.adoption_refusal` refuses it below three. Artifacts the regions hold but
   the restored history does not reference are reported (garbage collection removes them later).
2. Per hospital, staged contributions the restored store cannot prove (admitted, with the owner's
   staged state hashing to the admitted `private_digest`) are quarantined, never promoted, and so are
   archived states that are not commits of the restored history. Contribution ids are unique within
   one history but not across a restore (attempt numbers restart from the snapshot), so after this
   step no file of the lost history sits under an id the restored history may issue again. For the
   same reason hospitals rejoin the restored generation with fresh serving state: a provider refuses
   an attempt id it served before, and the lost history's ids are not this history's.
3. `assess` classifies the committed private checkpoint against the restored history. A checkpoint
   belongs to it only if the version it names consumed its contribution id *and* the admitted
   `private_digest` equals the checkpoint's fingerprint. A surviving artifact or an equal version
   number proves nothing. It also finds a verified backup (`archive`) of the owner's latest
   committed contribution in the restored history, if the site kept one.
4. `decide` chooses what happens to the site's private state, and `apply` carries it out:
   quarantined files are moved aside, never deleted; a blocked site is held out as an owner.

The control store is only read here.
"""

from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

from coordinator.artifacts.store import ArtifactStore
from coordinator.control.records import MIN_ARTIFACT_REGIONS, AttemptRef, AttemptStatus
from coordinator.control.store import ControlStore
from coordinator.engine.fingerprint import fingerprint, institution_checkpoint_state
from coordinator.engine.staging import CommittedFrom
from coordinator.session.driver import (
    SessionDriver,
    SessionError,
    TraceEvent,
    logical_tasks,
)
from coordinator.session.hospital import Hospital
from split_learning.checkpoint import read_checkpoint


class PrivateState(StrEnum):
    NONE = "none"  # no committed private state, and the restored history has no commit for this owner
    MATCHES = "matches"  # the committed state is the owner's latest commit in the restored history, digest proven
    BEHIND = "behind"  # the restored history has a later commit for this owner (or the state is missing)
    AHEAD = "ahead"  # promoted from a version newer than the restored head
    INCONSISTENT = "inconsistent"  # names a version the restored history has, but not with this contribution and digest


class Reconcile(StrEnum):
    KEEP = "keep"  # the private state already belongs to the restored history
    ROLL_BACK = "roll_back"  # reinstate the verified backup (or no state, if the owner never committed there)
    REONBOARD = "reonboard"  # discard the private state; train fresh Head/Tail from the restored cursor
    BLOCK = "block"  # hold the site out as an owner until an operator restores its private state


@dataclass(frozen=True)
class HistoryCommit:
    """The owner's latest committed contribution in the restored history."""

    contribution_id: str
    version: int
    private_digest: str
    cursor: int


@dataclass(frozen=True)
class Finding:
    site_id: str
    state: PrivateState
    committed: CommittedFrom  # what the site's committed checkpoint says it was promoted from
    latest: HistoryCommit | None  # what the restored history says the site last committed
    backup: Path | None  # an archived private state proven to be `latest`, if the site kept one
    restored_cursor: int


@dataclass(frozen=True)
class SiteOutcome:
    finding: Finding
    action: Reconcile
    quarantined: tuple[Path, ...] = ()
    reinstated: Path | None = None


@dataclass(frozen=True)
class HistoryCheck:
    head: int
    versions: dict[int, tuple[str, ...]]  # version -> hospital regions with a verified Backbone copy
    contributions: dict[str, tuple[str, ...]]  # consumed contribution id -> verified update copies
    pending: dict[str, tuple[str, ...]]  # admitted, not yet published -> verified update copies (may be < 3)
    unreferenced: tuple[str, ...]  # digests in the regions that the restored history does not name


@dataclass(frozen=True)
class RestoreReport:
    history: HistoryCheck
    sites: dict[str, SiteOutcome] = field(default_factory=dict)
    quarantined_pending: dict[str, tuple[Path, ...]] = field(default_factory=dict)
    quarantined_archive: dict[str, tuple[Path, ...]] = field(default_factory=dict)
    blocked: tuple[str, ...] = ()


def decide(finding: Finding) -> Reconcile:
    """What a site does with its private state after the control history was restored.

    `finding.state` says how the committed checkpoint relates to the restored history;
    `finding.latest` is the owner's latest commit there (None: it never committed in it);
    `finding.backup` is a verified archived copy of exactly that state, if the site kept one.

    Constraints: never keep state the restored history does not contain; ROLL_BACK needs `backup`
    unless `latest` is None (then "no state" is the matching state); REONBOARD trains fresh Head/Tail
    from `restored_cursor`, so the Backbone and the private state no longer share a trajectory;
    BLOCK keeps the site's data out of training until an operator restores its own backup.
    """
    if finding.state in (PrivateState.MATCHES, PrivateState.NONE):
        return Reconcile.KEEP
    if finding.latest is None or finding.backup is not None:
        return Reconcile.ROLL_BACK
    return Reconcile.BLOCK


def reconcile_restored(driver: SessionDriver) -> RestoreReport:
    """Bring every reachable hospital in line with the restored history before anything trains."""
    task_ids = [task.task_id for task in logical_tasks(driver.plan)]
    history = verify_history(driver.control, driver.run_id, driver.artifacts, task_ids)
    sites, pending, archive, blocked = {}, {}, {}, []
    for site_id, hospital in driver.hospitals.items():
        if not hospital.up:
            blocked.append(site_id)  # cannot be assessed: it must not own work until it is
            continue
        pending[site_id] = quarantine_unproven_pending(hospital, driver.control, driver.run_id)
        archive[site_id] = quarantine_unproven_archive(hospital, driver.control, driver.run_id)
        finding = assess(hospital, driver.control, driver.run_id)
        outcome = apply(hospital, finding, decide(finding))
        sites[site_id] = outcome
        if outcome.action is Reconcile.BLOCK:
            blocked.append(site_id)
    driver.blocked.update(blocked)
    for site_id, outcome in sites.items():
        f = outcome.finding
        detail = f"{f.state} -> {outcome.action}; committed {f.committed.contribution_id} v{f.committed.version}"
        latest = f"latest {f.latest.contribution_id} v{f.latest.version}" if f.latest else "latest none"
        driver.trace.append(TraceEvent("reconciled", owner_id=site_id, cursor=f.restored_cursor, detail=f"{detail}; {latest}"))
    return RestoreReport(
        history, sites, {s: p for s, p in pending.items() if p}, {s: a for s, a in archive.items() if a}, tuple(blocked)
    )


def verify_history(control: ControlStore, run_id: str, artifacts: ArtifactStore, task_ids: list[str]) -> HistoryCheck:
    head = control.head(run_id).version
    versions, contributions, pending, named = {}, {}, {}, set()
    for number in range(head + 1):
        record = control.version(run_id, number)
        versions[number] = _verified(artifacts, record.artifact.digest, f"v{number}")
        named.add(record.artifact.digest)
        for contribution_id in record.consumed:
            admitted = control.admitted(run_id, contribution_id)
            contributions[contribution_id] = _verified(artifacts, admitted.evidence.digest, contribution_id)
            named.add(admitted.evidence.digest)
    for task_id in task_ids:
        number = 1
        while (state := control.attempt(run_id, AttemptRef(task_id, number))) is not None:
            if state.status is AttemptStatus.ADMITTED:
                admitted = control.admitted(run_id, state.assignment.contribution_id)
                pending[state.assignment.contribution_id] = artifacts.verify(admitted.evidence.digest).verified_regions
                named.add(admitted.evidence.digest)
            number += 1
    found, _ = artifacts.digests()
    return HistoryCheck(head, versions, contributions, pending, tuple(sorted(set(found) - named)))


def quarantine_unproven_pending(hospital: Hospital, control: ControlStore, run_id: str) -> tuple[Path, ...]:
    moved = []
    for pending in hospital.checkpoints.pending():
        admitted = control.admitted(run_id, pending.contribution_id)
        if admitted is None or _digest(pending.path) != admitted.contribution.private_digest:
            moved.append(hospital.checkpoints.quarantine(pending.path))
    return tuple(moved)


def quarantine_unproven_archive(hospital: Hospital, control: ControlStore, run_id: str) -> tuple[Path, ...]:
    checkpoints = hospital.checkpoints
    return tuple(checkpoints.quarantine(path) for path in checkpoints.archived() if not belongs(control, run_id, path))


def belongs(control: ControlStore, run_id: str, checkpoint: Path) -> bool:
    """Whether a promoted private checkpoint is a commit of this history: consumed and digest-proven."""
    saved = read_checkpoint(checkpoint, ("contribution_id", "committed_version"))
    contribution_id, version = saved["contribution_id"], int(saved["committed_version"])
    record = control.version(run_id, version)
    if record is None or contribution_id not in record.consumed:
        return False
    admitted = control.admitted(run_id, contribution_id)
    return admitted is not None and admitted.contribution.private_digest == _digest(checkpoint)


def latest_commit(control: ControlStore, run_id: str, owner_id: str) -> HistoryCommit | None:
    for number in range(control.head(run_id).version, 0, -1):
        record = control.version(run_id, number)
        cursors = dict(record.cursors)
        if owner_id not in cursors:
            continue
        for contribution_id in record.consumed:
            admitted = control.admitted(run_id, contribution_id)
            if admitted.contribution.assignment.owner_id == owner_id:
                return HistoryCommit(contribution_id, number, admitted.contribution.private_digest, cursors[owner_id])
    return None


def assess(hospital: Hospital, control: ControlStore, run_id: str) -> Finding:
    checkpoints = hospital.checkpoints
    committed = checkpoints.committed_from()
    latest = latest_commit(control, run_id, hospital.site_id)
    head = control.head(run_id).version
    if committed.contribution_id is None:
        state = PrivateState.NONE if latest is None else PrivateState.BEHIND
    elif latest is not None and (committed.contribution_id, committed.version) == (latest.contribution_id, latest.version) and _digest(checkpoints.committed_path) == latest.private_digest:
        state = PrivateState.MATCHES
    elif committed.version is not None and committed.version > head:
        state = PrivateState.AHEAD
    elif belongs(control, run_id, checkpoints.committed_path):
        state = PrivateState.BEHIND
    else:
        state = PrivateState.INCONSISTENT
    backup = None
    if latest is not None:
        backup = next((path for path in checkpoints.archived() if _proves(path, latest)), None)
    return Finding(hospital.site_id, state, committed, latest, backup, control.cursor(run_id, hospital.site_id))


def apply(hospital: Hospital, finding: Finding, action: Reconcile) -> SiteOutcome:
    checkpoints = hospital.checkpoints
    if action is Reconcile.KEEP:
        if finding.state not in (PrivateState.MATCHES, PrivateState.NONE):
            raise SessionError(f"{finding.site_id}: cannot keep private state that is {finding.state}")
        return SiteOutcome(finding, action)
    if action is Reconcile.ROLL_BACK and finding.latest is not None and finding.backup is None:
        raise SessionError(f"{finding.site_id}: no verified backup of {finding.latest.contribution_id} to roll back to")
    quarantined = (checkpoints.quarantine(checkpoints.committed_path),) if checkpoints.committed_path.exists() else ()
    reinstated = None
    if action is Reconcile.ROLL_BACK and finding.backup is not None:
        checkpoints.reinstate(finding.backup)
        reinstated = finding.backup
    return SiteOutcome(finding, action, quarantined, reinstated)


def _proves(path: Path, latest: HistoryCommit) -> bool:
    saved = read_checkpoint(path, ("contribution_id", "committed_version"))
    same = (saved["contribution_id"], int(saved["committed_version"])) == (latest.contribution_id, latest.version)
    return same and _digest(path) == latest.private_digest


def _verified(artifacts: ArtifactStore, digest: str, name: str) -> tuple[str, ...]:
    regions = artifacts.verify(digest).verified_regions
    if len(set(regions)) < MIN_ARTIFACT_REGIONS:
        raise SessionError(f"restored history names {name} ({digest}), verified in {list(regions)} only")
    return regions


def _digest(path: Path) -> str:
    return fingerprint(institution_checkpoint_state(path))
