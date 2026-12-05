"""A successor leader resumes a session from authoritative records alone (C5).

The successor holds a fresh fence (same cluster generation, next epoch) and a new `SessionDriver` with
no state from its predecessor. `recover(driver)`:

1. checks that the run's manifest is the driver's and that the head Backbone has verified copies in
   three hospital regions;
2. has every reachable hospital settle its staged contributions from the store's outcomes, which
   promotes a contribution the predecessor published but never reported;
3. finds the frontier, the last logical task with any attempt in the store, and resolves it:
   - committed: continue after it (it is never trained or published again);
   - aborted (owner lost, or given up): closed, continue after it;
   - open (assigned, nothing admitted): ambiguous in flight. The task runs again under a fresh
     attempt, which supersedes the old one in the same write;
   - admitted under the earlier epoch: adopted when both roles prove it (`adoption_refusal`) and
     published under the new fence, otherwise the task runs again;
4. returns where to resume. The caller continues with `driver.run(report.resume_index)`.

Recovery writes only an adoption's publication, so running it again changes nothing: the frontier is
then committed and every staged contribution already settled. Tasks before the frontier without
records were deferred by the predecessor and stay skipped.
"""

from dataclasses import dataclass, field
from enum import StrEnum

from coordinator.control.fence import Fence
from coordinator.control.records import (
    MIN_ARTIFACT_REGIONS,
    AdmittedContribution,
    AttemptRef,
    AttemptState,
    AttemptStatus,
    Verdict,
)
from coordinator.engine.staging import Settlement
from coordinator.session.driver import (
    SessionDriver,
    SessionError,
    TraceEvent,
    logical_tasks,
)
from coordinator.session.payload import read_update


class Resolution(StrEnum):
    FRESH = "fresh"  # nothing was ever assigned
    COMMITTED = "committed"
    CLOSED = "closed"
    ADOPTED = "adopted"
    RERUN = "rerun"


@dataclass(frozen=True)
class RecoveryReport:
    fence: Fence
    head_version: int
    head_regions: tuple[str, ...]  # hospital regions holding a verified copy of the head Backbone
    resolution: Resolution
    resume_index: int
    frontier: AttemptState | None = None  # the frontier task's latest attempt, as found
    detail: str = ""
    published: int | None = None  # the version an adoption published
    settled: dict[str, dict[str, Settlement]] = field(default_factory=dict)  # hospital -> contribution -> settlement


def adoption_refusal(
    attempt: AttemptState,
    admitted: AdmittedContribution | None,
    head_version: int,
    shared_regions: int,
    owner_digest: str | None,
) -> str | None:
    """Why an earlier epoch's admitted contribution must not be adopted, or None to adopt it.

    Plan §3.4: adopt only when both roles prove the same acknowledged checkpoint. The shared half is
    proved by verified copies of the update in three hospital regions, the private half by the owner's
    staged state matching the digest it reported. Same-base publication also needs the head unmoved.
    """
    if attempt.status is not AttemptStatus.ADMITTED or admitted is None:
        return f"attempt is {attempt.status}, not admitted"
    if int(attempt.assignment.base_version) != head_version:
        return f"trained from {attempt.assignment.base_version}, head is {head_version}"
    if shared_regions < MIN_ARTIFACT_REGIONS:
        return f"shared update verified in {shared_regions} regions"
    if owner_digest is None:
        return "owner cannot show its staged state"
    if owner_digest != admitted.contribution.private_digest:
        return "owner's staged state differs from the admitted digest"
    return None


def recover(driver: SessionDriver) -> RecoveryReport:
    control, run_id, artifacts = driver.control, driver.run_id, driver.artifacts
    if control.run(run_id) != driver.manifest:
        raise SessionError(f"run {run_id} is not open with this manifest")
    head = control.head(run_id)
    head_regions = artifacts.verify(head.artifact.digest).verified_regions
    if len(set(head_regions)) < MIN_ARTIFACT_REGIONS:
        raise SessionError(f"head v{head.version} has verified copies in {list(head_regions)} only")
    settled = _settle_reachable(driver)

    tasks = logical_tasks(driver.plan)
    started = [t for t in tasks if control.attempt(run_id, AttemptRef(t.task_id, 1)) is not None]
    if not started:
        return _report(driver, head.version, head_regions, Resolution.FRESH, 0, settled=settled)
    task = started[-1]
    attempts = _attempts(driver, task.task_id)
    latest = attempts[-1]

    def report(resolution: Resolution, resume: int, **extra) -> RecoveryReport:
        extra = {"settled": settled, **extra}
        return _report(driver, control.head(run_id).version, head_regions, resolution, resume, frontier=latest, **extra)

    if any(a.status is AttemptStatus.COMMITTED for a in attempts):
        return report(Resolution.COMMITTED, task.index + 1)
    if latest.status is AttemptStatus.ABORTED:
        return report(Resolution.CLOSED, task.index + 1)
    if latest.status is AttemptStatus.OPEN:
        return report(Resolution.RERUN, task.index, detail="assigned, nothing admitted: ambiguous in flight")

    contribution_id = latest.assignment.contribution_id
    admitted = control.admitted(run_id, contribution_id)
    owner = driver.hospitals[latest.assignment.owner_id]
    shared = 0 if admitted is None else len(set(artifacts.verify(admitted.evidence.digest).verified_regions))
    owner_digest = owner.staged_digest(contribution_id) if owner.up else None
    refusal = adoption_refusal(latest, admitted, head.version, shared, owner_digest)
    if refusal is not None:
        return report(Resolution.RERUN, task.index, detail=refusal)

    update = read_update(artifacts.read(admitted.evidence.digest), contribution_id)
    published = driver.publish_admitted(admitted.contribution, update)
    if published.verdict not in (Verdict.RECORDED, Verdict.ALREADY):
        raise SessionError(f"adopting {contribution_id}: {published.verdict} {published.reason}")
    settled = {**settled, owner.site_id: owner.reconcile(control)}
    return report(Resolution.ADOPTED, task.index + 1, published=published.version.version, settled=settled)


def _attempts(driver: SessionDriver, task_id: str) -> list[AttemptState]:
    found, number = [], 1
    while (state := driver.control.attempt(driver.run_id, AttemptRef(task_id, number))) is not None:
        found.append(state)
        number += 1
    return found


def _settle_reachable(driver: SessionDriver) -> dict[str, dict[str, Settlement]]:
    return {
        site: hospital.reconcile(driver.control)
        for site, hospital in driver.hospitals.items()
        if hospital.up and site not in driver.blocked
    }


def _report(driver: SessionDriver, head_version: int, head_regions, resolution: Resolution, resume: int, **extra) -> RecoveryReport:
    report = RecoveryReport(driver.fence, head_version, tuple(head_regions), resolution, resume, **extra)
    identity = {}
    if report.frontier is not None:
        a = report.frontier.assignment
        identity = {"task_id": a.task_id, "attempt": a.attempt, "owner_id": a.owner_id, "provider_id": a.provider_id, "base_version": a.base_version}
    settled = [f"{site}: {cid} {how}" for site, by in report.settled.items() for cid, how in by.items()]
    detail = "; ".join([f"{resolution}, resume at task {resume}, fence {driver.fence.holder_id} epoch {driver.fence.epoch}", *filter(None, [report.detail]), *settled])
    driver.trace.append(TraceEvent("recovered", version=report.published, detail=detail, **identity))
    return report
