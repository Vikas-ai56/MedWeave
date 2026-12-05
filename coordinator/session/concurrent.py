"""Several owners training at once from one Backbone version, each under a reserved slot pair (T5.1).

`round_assignments` builds one assignment per task of a round, all from the current head, each at
its owner's committed cursor and its task's learning rate. `run_concurrently`:

1. reserves an owner slot and a provider slot for every assignment (a `slots.SlotLedger`: in process
   or on etcd). If any
   reservation is refused, the ones already granted are released and nothing runs;
2. records the assignments in the control store under the leader's fence;
3. runs one thread per attempt: the provider opens the attempt on its port, all attempts start their
   batch work together (`start_together`, a barrier after every provider is ready), the owner trains
   through its provider and stages, and the provider hands back its update;
4. completes each lease. A completion the ledger refuses (the lease expired or was reclaimed) means
   the attempt may not be offered: it is aborted in the control store.

Nothing is admitted or published here: `session.aggregation.SyncBackboneFedAvg` combines the
concurrent same-base contributions (T5.2). The run must use batch-v2 randomness: under round-v1,
concurrent owners share the process-wide random stream (DECISIONS, T5.1), so it is refused. A hospital may own one attempt and provide for another at the same time; its owner state
(Institution, optimizer, pending activations) and its provider state (ComputePeer and the open
attempt on its port) are separate objects per role and attempt.
"""

import threading
from dataclasses import dataclass

from coordinator.control.records import AttemptRef
from coordinator.control.slots import Lease, SlotLedger, SlotResult, SlotVerdict
from coordinator.engine.manifest import Assignment
from coordinator.policy.spec import PolicyError, require_batch_v2
from coordinator.session.driver import SessionDriver, SessionError, logical_tasks
from coordinator.session.hospital import OwnerResult


@dataclass(frozen=True)
class ConcurrentAttempt:
    assignment: Assignment
    lease: Lease
    result: OwnerResult | None = None
    payload: bytes | None = None  # the provider's update, as artifact bytes
    completion: SlotResult | None = None
    error: str = ""

    @property
    def completed(self) -> bool:
        return self.completion is not None and self.completion.verdict is SlotVerdict.COMPLETED


def round_assignments(driver: SessionDriver, round_number: int) -> list[Assignment]:
    """One unrecorded assignment per task of `round_number`, all from the current head."""
    head = str(driver.control.head(driver.run_id).version)
    return [
        Assignment(
            run_id=driver.run_id, manifest_id=driver.manifest.manifest_id, task_id=task.task_id,
            attempt=driver.next_attempt(task.task_id), round_number=round_number, owner_id=task.owner_id,
            provider_id=task.provider_id, base_version=head, lease_epoch=driver.fence.epoch,
            work_budget=driver.plan.work_budget, sampler_cursor=driver.control.cursor(driver.run_id, task.owner_id),
            learning_rate=task.learning_rate,
        )
        for task in logical_tasks(driver.plan)
        if task.round_number == round_number
    ]  # fmt: skip


def run_concurrently(
    driver: SessionDriver,
    ledger: SlotLedger,
    assignments: list[Assignment],
    ttl: float,
    start_together: bool = True,
    timeout: float = 120.0,
) -> list[ConcurrentAttempt]:
    try:
        require_batch_v2(driver.manifest)
    except PolicyError as error:
        raise SessionError(str(error)) from error
    leases = _reserve_all(ledger, assignments, ttl)
    for assignment in assignments:
        if (result := driver.control.assign(driver.fence, assignment)).verdict.value not in ("recorded", "already"):
            for lease in leases:
                ledger.release(lease)
            raise SessionError(f"assign {assignment.contribution_id}: {result.verdict} {result.reason}")
    parent = driver.control.version(driver.run_id, int(assignments[0].base_version)).artifact
    barrier = threading.Barrier(len(assignments), timeout=timeout) if start_together else None
    outcomes: dict[int, ConcurrentAttempt] = {}

    def attempt(index: int, assignment: Assignment, lease: Lease) -> None:
        owner, provider = driver.hospitals[assignment.owner_id], driver.hospitals[assignment.provider_id]
        try:
            provider.provide(assignment, parent)
            if barrier is not None:
                barrier.wait()
            result = owner.own(assignment, provider.address, timeout)
            payload = provider.deliver_update(assignment)
        except Exception as error:  # noqa: BLE001 - recorded per attempt; the others continue
            if barrier is not None:
                barrier.abort()
            outcomes[index] = ConcurrentAttempt(assignment, lease, error=f"{type(error).__name__}: {error}")
            return
        completion = ledger.complete(lease)
        if completion.verdict is not SlotVerdict.COMPLETED:
            driver.control.abort(driver.fence, driver.run_id, AttemptRef(assignment.task_id, assignment.attempt))
        outcomes[index] = ConcurrentAttempt(assignment, lease, result, payload, completion)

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
