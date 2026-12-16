"""One synchronous round as the elected coordinator runs it, whatever carries the calls to the hospitals.

Open the durable window on the head, reserve and train every owner/provider pair at once, offer each
completed reply, wait for the window to close (complete, or at the store's deadline), then have every
hospital settle from the authoritative outcomes. `report(kind, **fields)` receives each step; the T5.3
loopback harness and the cross-host coordinator (`coordinator.agent.coordinator_main`) both use it.
"""

import time
from collections.abc import Callable, Iterable
from dataclasses import asdict

from coordinator.control.records import WindowRecord
from coordinator.control.slots import SlotLedger
from coordinator.session.aggregation import SyncBackboneFedAvg, WindowOutcome, sync_policy
from coordinator.session.concurrent import round_assignments, run_concurrently
from coordinator.session.driver import SessionDriver

Report = Callable[..., None]


def run_round(
    driver: SessionDriver,
    ledger: SlotLedger,
    report: Report,
    round_number: int = 1,
    slot_ttl: float = 120.0,
    withhold: Iterable[str] = (),
    on_frozen: Callable[[WindowRecord], None] | None = None,
    poll: float = 0.2,
) -> WindowOutcome:
    withheld = frozenset(withhold)
    policy = sync_policy(driver)
    assignments = round_assignments(driver, round_number, ledger, policy.floor, report)

    def frozen(record: WindowRecord) -> None:
        report("frozen", window=asdict(record))
        if on_frozen is not None:
            on_frozen(record)

    opened: dict[str, SyncBackboneFedAvg] = {}

    def open_window() -> None:
        window = SyncBackboneFedAvg.open(driver, assignments, on_frozen=frozen)
        opened["window"] = window
        report("window-opened", window=asdict(window.record), remaining=window.remaining)

    # Reserving every chosen owner/provider role and recording its attempt must
    # succeed before the store pins this cohort and starts the deadline.
    attempts = run_concurrently(driver, ledger, assignments, ttl=slot_ttl, on_assigned=open_window)
    window = opened["window"]
    report("trained", attempts=[
        {
            "contribution": a.assignment.contribution_id, "owner": a.assignment.owner_id, "provider": a.assignment.provider_id,
            "lease_id": a.lease.lease_id, "completion": None if a.completion is None else str(a.completion.verdict), "error": a.error,
            "assignment": a.assignment.to_dict(), "private_digest": None if a.result is None else a.result.private_digest,
            "summary": None if a.result is None else asdict(a.result.summary),
        }
        for a in attempts
    ])  # fmt: skip
    for attempt in sorted(attempts, key=lambda a: a.assignment.owner_id):
        if attempt.assignment.owner_id in withheld or not attempt.completed:
            continue
        offered = window.offer(attempt.assignment, attempt.result, attempt.payload)
        report("offered", contribution=attempt.assignment.contribution_id, verdict=str(offered.verdict), reason=offered.reason)
    while (outcome := window.close_if_due()) is None:
        time.sleep(poll)
    included = set(outcome.included)
    for attempt in attempts:
        driver.scheduler.observe(
            attempt.assignment.owner_id,
            attempt.assignment.provider_id,
            attempt.elapsed_seconds,
            attempt.completed,
            progressed=attempt.assignment.contribution_id in included,
        )
    report("outcome", state=str(outcome.state), closure=outcome.closure, included=list(outcome.included), excluded=list(outcome.excluded),
           version=None if outcome.version is None else outcome.version.version, weights=outcome.weights, detail=outcome.detail)  # fmt: skip
    report("settled", settled={site: hospital.reconcile(driver.control) for site, hospital in driver.hospitals.items()})
    return outcome
