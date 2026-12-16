"""Several owners train at once from one Backbone version, each under a reserved slot pair.

`round_assignments` uses current health, role capacity and measured attempt times to build a feasible
cohort. `run_concurrently`:

1. reserves an owner slot and a provider slot for every assignment (a `slots.SlotLedger`: in process
   or on etcd). If any
   reservation is refused, the ones already granted are released and nothing runs;
2. records the assignments in the control store under the leader's fence;
3. opens the durable window only after reservations and assignments succeed, then runs one thread per
   attempt. Healthy providers still start their batch work together; a failed provider setup no longer
   cancels other pairs;
4. completes each lease. A completion the ledger refuses (the lease expired or was reclaimed) means
   the attempt may not be offered: it is aborted in the control store.

Nothing is admitted or published here: `session.aggregation.SyncBackboneFedAvg` combines the
concurrent same-base contributions (T5.2). The run must use batch-v2 randomness: under round-v1,
concurrent owners share the process-wide random stream (DECISIONS, T5.1), so it is refused. A hospital may own one attempt and provide for another at the same time; its owner state
(Institution, optimizer, pending activations) and its provider state (ComputePeer and the open
attempt on its port) are separate objects per role and attempt.
"""

import threading
import time
from dataclasses import dataclass
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

from coordinator.control.records import AttemptRef
from coordinator.control.slots import Lease, Role, Slot, SlotLedger, SlotResult, SlotVerdict
from coordinator.engine.manifest import Assignment
from coordinator.policy.spec import PolicyError, require_batch_v2
from coordinator.session.driver import SessionDriver, SessionError, logical_tasks
from coordinator.session.hospital import OwnerResult


class NoQuorumError(SessionError):
    """The reachable role slots cannot form the policy's minimum cohort."""


@dataclass(frozen=True)
class ConcurrentAttempt:
    assignment: Assignment
    lease: Lease
    result: OwnerResult | None = None
    payload: bytes | None = None  # the provider's update, as artifact bytes
    completion: SlotResult | None = None
    error: str = ""
    elapsed_seconds: float = 0.0

    @property
    def completed(self) -> bool:
        return self.completion is not None and self.completion.verdict is SlotVerdict.COMPLETED


def round_assignments(
    driver: SessionDriver,
    round_number: int,
    ledger: SlotLedger | None = None,
    floor: int | None = None,
    report: Callable[..., None] | None = None,
) -> list[Assignment]:
    """Build a feasible, cost-ranked same-base cohort for the current round."""
    tasks = [task for task in logical_tasks(driver.plan) if task.round_number == round_number]
    online: dict[str, bool] = {}
    probe_seconds: dict[str, float] = {}
    unavailable: dict[str, str] = {}
    def probe(site_id: str, site) -> tuple[str, bool, float, str]:
        started = time.perf_counter()
        try:
            reachable = bool(getattr(site, "up", True))
            reason = "" if reachable else "site is unreachable"
        except Exception as error:  # noqa: BLE001 - a failed health probe removes the site for this round
            reachable = False
            reason = f"health probe failed: {type(error).__name__}: {error}"
        return site_id, reachable, time.perf_counter() - started, reason

    with ThreadPoolExecutor(max_workers=max(1, len(driver.hospitals))) as pool:
        for site_id, reachable, elapsed, reason in pool.map(lambda item: probe(*item), driver.hospitals.items()):
            online[site_id] = reachable
            probe_seconds[site_id] = elapsed
            if reason:
                unavailable[site_id] = reason

    owner_busy: set[str] = set()
    provider_busy: set[str] = set()
    if ledger is not None:
        try:
            owner_busy = {site for site in driver.hospitals if ledger.holder(Slot(site, Role.OWNER)) is not None}
            provider_busy = {site for site in driver.hospitals if ledger.holder(Slot(site, Role.PROVIDER)) is not None}
        except Exception as error:  # noqa: BLE001 - without the slot view, fail closed before opening a window
            raise SessionError(f"scheduler could not inspect role capacity: {type(error).__name__}: {error}") from error

    all_owners = [task.owner_id for task in tasks]
    owners = [owner for owner in all_owners if online.get(owner, False) and owner not in owner_busy and owner not in driver.blocked]
    providers = [site for site in driver.hospitals if online.get(site, False) and site not in provider_busy]
    preferred = {task.owner_id: task.provider_id for task in tasks}
    owner_probes = {owner: probe_seconds.get(owner, 0.0) for owner in owners}
    provider_probes = {provider: probe_seconds.get(provider, 0.0) for provider in providers}
    placement = driver.scheduler.place(owners, providers, preferred, provider_probes, owner_probes)
    selected = dict(placement.pairs)
    # Owners filtered before matching still accrue wait age, so fairness survives outages.
    for owner in all_owners:
        if owner not in owners:
            driver.scheduler.owner_wait[owner] = driver.scheduler.owner_wait.get(owner, 0) + 1
    minimum = floor or 1
    if len(selected) < minimum:
        detail = (
            f"round {round_number} has {len(selected)} feasible owners, below the contribution floor {minimum}; "
            f"reachable={sorted(site for site, is_up in online.items() if is_up)}, "
            f"owner_slots_busy={sorted(owner_busy)}, provider_slots_busy={sorted(provider_busy)}, "
            f"blocked_owners={sorted(driver.blocked)}"
        )
        if report is not None:
            report("scheduler-paused", round=round_number, reason=detail, unavailable=unavailable)
        raise NoQuorumError(detail)

    head = str(driver.control.head(driver.run_id).version)
    assignments = [
        Assignment(
            run_id=driver.run_id, manifest_id=driver.manifest.manifest_id, task_id=task.task_id,
            attempt=driver.next_attempt(task.task_id), round_number=round_number, owner_id=task.owner_id,
            provider_id=selected[task.owner_id], base_version=head, lease_epoch=driver.fence.epoch,
            work_budget=driver.plan.work_budget, sampler_cursor=driver.control.cursor(driver.run_id, task.owner_id),
            learning_rate=task.learning_rate,
        )
        for task in tasks if task.owner_id in selected
    ]  # fmt: skip
    if report is not None:
        report(
            "schedule",
            round=round_number,
            reachable=sorted(site for site, is_up in online.items() if is_up),
            unavailable=unavailable,
            owner_slots_busy=sorted(owner_busy),
            provider_slots_busy=sorted(provider_busy),
            assignments=[{"owner": a.owner_id, "provider": a.provider_id,
                          "estimated_seconds": driver.scheduler.estimated_seconds(
                              a.owner_id, a.provider_id, owner_probes, provider_probes)} for a in assignments],
            skipped_owners=list(placement.skipped_owners) + [owner for owner in all_owners if owner not in owners],
            floor=minimum,
        )
    return assignments


def run_concurrently(
    driver: SessionDriver,
    ledger: SlotLedger,
    assignments: list[Assignment],
    ttl: float,
    start_together: bool = True,
    timeout: float = 120.0,
    on_assigned: Callable[[], None] | None = None,
) -> list[ConcurrentAttempt]:
    try:
        require_batch_v2(driver.manifest)
    except PolicyError as error:
        raise SessionError(str(error)) from error
    leases = _reserve_all(ledger, assignments, ttl)
    assigned: list[Assignment] = []
    for assignment in assignments:
        if (result := driver.control.assign(driver.fence, assignment)).verdict.value not in ("recorded", "already"):
            for lease in leases:
                ledger.release(lease)
            for recorded in assigned:
                driver.control.abort(driver.fence, driver.run_id, AttemptRef(recorded.task_id, recorded.attempt))
            raise SessionError(f"assign {assignment.contribution_id}: {result.verdict} {result.reason}")
        assigned.append(assignment)
    if on_assigned is not None:
        try:
            on_assigned()
        except Exception:
            for lease in leases:
                ledger.release(lease)
            for assignment in assigned:
                driver.control.abort(driver.fence, driver.run_id, AttemptRef(assignment.task_id, assignment.attempt))
            raise
    parent = driver.control.version(driver.run_id, int(assignments[0].base_version)).artifact
    outcomes: dict[int, ConcurrentAttempt] = {}
    provider_gate = threading.Event() if start_together else None
    ready_lock = threading.Lock()
    ready_count = 0
    provider_ready = [False] * len(assignments)

    def attempt(index: int, assignment: Assignment, lease: Lease) -> None:
        nonlocal ready_count
        owner, provider = driver.hospitals[assignment.owner_id], driver.hospitals[assignment.provider_id]
        started = time.perf_counter()
        provider_setup_seconds = 0.0
        prepared = False
        try:
            provider.provide(assignment, parent)
            prepared = True
            provider_setup_seconds = time.perf_counter() - started
        except Exception as error:  # noqa: BLE001 - a failed provider does not cancel healthy peers
            with ready_lock:
                provider_ready[index] = False
                ready_count += 1
                if ready_count == len(assignments) and provider_gate is not None:
                    provider_gate.set()
            elapsed = time.perf_counter() - started
            ledger.release(lease)
            driver.control.abort(driver.fence, driver.run_id, AttemptRef(assignment.task_id, assignment.attempt))
            outcomes[index] = ConcurrentAttempt(assignment, lease, error=f"{type(error).__name__}: {error}", elapsed_seconds=elapsed)
            return
        if provider_gate is not None:
            with ready_lock:
                provider_ready[index] = prepared
                ready_count += 1
                if ready_count == len(assignments):
                    provider_gate.set()
            if not provider_gate.wait(timeout):
                elapsed = provider_setup_seconds
                ledger.release(lease)
                driver.control.abort(driver.fence, driver.run_id, AttemptRef(assignment.task_id, assignment.attempt))
                outcomes[index] = ConcurrentAttempt(assignment, lease, error="TimeoutError: providers did not all report ready", elapsed_seconds=elapsed)
                return
            if not provider_ready[index]:
                elapsed = provider_setup_seconds
                ledger.release(lease)
                driver.control.abort(driver.fence, driver.run_id, AttemptRef(assignment.task_id, assignment.attempt))
                outcomes[index] = ConcurrentAttempt(assignment, lease, error="ProviderSetupFailed: provider was not ready", elapsed_seconds=elapsed)
                return
        work_started = time.perf_counter()
        try:
            result = owner.own(assignment, provider.address, timeout)
            payload = provider.deliver_update(assignment)
        except Exception as error:  # noqa: BLE001 - recorded per attempt; the others continue
            elapsed = provider_setup_seconds + time.perf_counter() - work_started
            ledger.release(lease)
            driver.control.abort(driver.fence, driver.run_id, AttemptRef(assignment.task_id, assignment.attempt))
            outcomes[index] = ConcurrentAttempt(assignment, lease, error=f"{type(error).__name__}: {error}", elapsed_seconds=elapsed)
            return
        completion = ledger.complete(lease)
        if completion.verdict is not SlotVerdict.COMPLETED:
            driver.control.abort(driver.fence, driver.run_id, AttemptRef(assignment.task_id, assignment.attempt))
        elapsed = provider_setup_seconds + time.perf_counter() - work_started
        detail = "" if completion.verdict is SlotVerdict.COMPLETED else f"SlotCompletionFailed: {completion.verdict} {completion.reason}"
        outcomes[index] = ConcurrentAttempt(assignment, lease, result, payload, completion, detail, elapsed)

    threads = [threading.Thread(target=attempt, args=(i, a, lease)) for i, (a, lease) in enumerate(zip(assignments, leases, strict=True))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout)
    return [outcomes[i] for i in range(len(assignments))]


def _reserve_all(ledger: SlotLedger, assignments: list[Assignment], ttl: float) -> list[Lease]:
    leases: list[Lease] = []
    for assignment in assignments:
        result = ledger.reserve(assignment.contribution_id, assignment.owner_id, assignment.provider_id, ttl)
        if result.verdict is not SlotVerdict.GRANTED:
            for lease in leases:
                ledger.release(lease)
            raise SessionError(f"reserve {assignment.contribution_id}: {result.verdict} {result.reason}")
        leases.append(result.lease)
    return leases
