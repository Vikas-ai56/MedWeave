"""The coordinator as its own OS process: leader, slot ledger, durable window, publication.

    python -m experiments.distributed.four_process.coordinator_main <config.json>

1. Take the MedWeave leadership for `leader` (an etcd-leased fence, renewed in this process only), open
   the run under a manifest pinning the `adapter` preset (id, version), build round 1's assignments (the T5.1 ring, all from v0).
2. Open the durable aggregation window on v0 (`SyncBackboneFedAvg.open`).
3. Reserve every owner/provider slot pair on etcd (`EtcdSlotLedger`) and train all four attempts at once
   (`run_concurrently`, real hospitals in their own processes).
4. Offer the replies, except those of `withhold` owners, then wait for the window to close: complete,
   or once etcd ends the deadline lease. Publish, then have each hospital settle from the store.

Every step is appended to `report` as one JSON line. With `barrier: "frozen"` it reports the frozen
cohort (after `freeze_window` committed, before anything is merged or published) and blocks there until
it is killed; it never resigns.
"""

import json
import os
import sys
import threading
import time
from dataclasses import asdict
from pathlib import Path

from coordinator.control.etcd_slots import EtcdSlotLedger
from coordinator.control.etcd_store import EtcdControlStore
from coordinator.control.records import WindowRecord
from coordinator.engine.adapters import resolve
from coordinator.session.aggregation import SyncBackboneFedAvg
from coordinator.session.concurrent import round_assignments, run_concurrently
from coordinator.session.driver import SessionDriver
from experiments.distributed.four_process.bridge import RemoteHospital
from experiments.distributed.four_process.common import (
    HOSPITALS,
    artifacts,
    manifest,
    plan,
)


class Report:
    def __init__(self, path: Path) -> None:
        self._file, self._lock = path.open("a", encoding="utf-8"), threading.Lock()

    def __call__(self, kind: str, **fields) -> None:
        with self._lock:
            self._file.write(json.dumps({"kind": kind, "pid": os.getpid(), "t": time.monotonic(), **fields}, default=str) + "\n")
            self._file.flush()


def remote_hospitals(ready: dict) -> dict[str, RemoteHospital]:
    return {site: RemoteHospital(site, tuple(entry["bridge"]), bytes.fromhex(entry["authkey"])) for site, entry in ready.items()}


def main(config_path: str) -> None:
    config = json.loads(Path(config_path).read_text())
    root = Path(config["root"])
    report = Report(Path(config["report"]))
    store = EtcdControlStore(config["endpoint"], config["namespace"], HOSPITALS, lease_ttl=config["lease_ttl"])
    fence = store.acquire_leadership(config["leader"])
    report("leader", fence=asdict(fence))
    hospitals = remote_hospitals(config["hospitals"])
    adapter = resolve(*config["adapter"])
    driver = SessionDriver(plan(config["budget"]), manifest(config["floor"], config["deadline"], adapter), store, fence, artifacts(root / "regions"), hospitals)
    driver.open()
    report("manifest", adapter=driver.manifest.adapter, adapter_version=driver.manifest.adapter_version, manifest_id=driver.manifest.manifest_id)
    assignments = round_assignments(driver, 1)

    def at_barrier(record: WindowRecord) -> None:
        report("frozen", window=asdict(record))
        if config.get("barrier") == "frozen":
            threading.Event().wait()  # blocked after the freeze committed, before any merge or publication

    window = SyncBackboneFedAvg.open(driver, assignments, on_frozen=at_barrier)
    report("window-opened", window=asdict(window.record), remaining=window.remaining)

    ledger = EtcdSlotLedger(config["endpoint"], config["namespace"])
    attempts = run_concurrently(driver, ledger, assignments, ttl=config["slot_ttl"])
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
        if attempt.assignment.owner_id in config.get("withhold", []) or not attempt.completed:
            continue
        offered = window.offer(attempt.assignment, attempt.result, attempt.payload)
        report("offered", contribution=attempt.assignment.contribution_id, verdict=str(offered.verdict), reason=offered.reason)
    while (outcome := window.close_if_due()) is None:
        time.sleep(0.2)
    report("outcome", state=str(outcome.state), closure=outcome.closure, included=list(outcome.included), excluded=list(outcome.excluded),
           version=None if outcome.version is None else outcome.version.version, weights=outcome.weights, detail=outcome.detail)  # fmt: skip
    settled = {site: hospital.reconcile() for site, hospital in hospitals.items()}
    report("settled", settled=settled)
    report("done")


if __name__ == "__main__":
    main(sys.argv[1])
