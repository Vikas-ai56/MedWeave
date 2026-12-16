"""The elected coordinator on a hospital host: leadership, genesis, one synchronous round, settlement.

    python -m coordinator.agent.coordinator_main --deployment deployment.json --host host.json --report report.jsonl

It runs on the leader candidate's host with that site's certificate and etcd client pair. Every hospital,
its own included, is reached through its agent (`RemoteSite`), and every shared artifact is written to
and verified in the hospitals' regions through their agents (`RemoteRegionStore`): a version is published
only with three verified hospital regions. Each step is appended to `report` as one JSON line.
"""

import argparse
import json
import os
import sys
import threading
import time
from dataclasses import asdict
from pathlib import Path

from coordinator.agent.audit import FileAudit
from coordinator.agent.client import RemoteRegionStore, RemoteSite
from coordinator.agent.deployment import Deployment, Host
from coordinator.artifacts.store import ArtifactStore
from coordinator.control.etcd_slots import EtcdSlotLedger
from coordinator.control.etcd_store import EtcdControlStore
from coordinator.control.etcd_tls import EtcdTLS
from coordinator.session.driver import SessionDriver
from coordinator.session.concurrent import NoQuorumError
from coordinator.session.round import run_round
from coordinator.transport.tls import SiteTLS


class Report:
    def __init__(self, path: Path) -> None:
        self._file, self._lock = path.open("a", encoding="utf-8"), threading.Lock()

    def __call__(self, kind: str, **fields) -> None:
        with self._lock:
            self._file.write(json.dumps({"kind": kind, "pid": os.getpid(), "t": time.monotonic(), **fields}, default=str) + "\n")
            self._file.flush()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="The MedWeave coordinator on the leader candidate's host")
    parser.add_argument("--deployment", type=Path, required=True)
    parser.add_argument("--host", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args(argv)
    deployment, host = Deployment.read(args.deployment), Host.read(args.host)
    audit = FileAudit([Path(host.audit_root or host.root)]) if host.audit else None
    if host.site != deployment.leader:
        parser.error(f"this host is {host.site}; the deployment's leader candidate is {deployment.leader}")
    report = Report(args.report)
    report("deployment", digest=deployment.digest, run_id=deployment.run_id, hospitals=list(deployment.hospitals))

    tls = SiteTLS.from_dir(host.path("certs"), host.site)
    etcd_tls = EtcdTLS.from_dir(host.path("etcd"), host.site, host.etcd_server_name)
    store = EtcdControlStore(host.etcd_endpoint, deployment.namespace, deployment.hospitals, lease_ttl=deployment.lease_ttl, tls=etcd_tls)
    fence = store.acquire_leadership(host.site)
    report("leader", fence=asdict(fence))
    hospitals = {h: RemoteSite(h, deployment.agents[h], tls, timeout=deployment.rpc_timeout) for h in deployment.hospitals}
    regions = [RemoteRegionStore(h, deployment.agents[h], tls) for h in deployment.hospitals]
    artifacts = ArtifactStore(deployment.run_id, regions, deployment.hospitals)
    driver = SessionDriver(deployment.plan(), deployment.manifest(), store, fence, artifacts, hospitals)
    driver.open()
    report("manifest", adapter=driver.manifest.adapter, adapter_version=driver.manifest.adapter_version, manifest_id=driver.manifest.manifest_id,
           genesis=asdict(store.head(deployment.run_id).artifact))  # fmt: skip
    ledger = EtcdSlotLedger(host.etcd_endpoint, deployment.namespace, tls=etcd_tls)
    for round_number in range(1, deployment.rounds + 1):
        try:
            outcome = run_round(driver, ledger, report, round_number=round_number, slot_ttl=deployment.slot_ttl)
        except NoQuorumError as error:
            report("paused", round=round_number, reason=str(error))
            return 2
        if outcome.version is None:
            report("paused", round=round_number, reason=outcome.detail or outcome.closure)
            break
    head = store.head(deployment.run_id)
    report("head", version=head.version, artifact=asdict(head.artifact), consumed=list(head.consumed))
    if audit is not None:
        report("audit", opened=audit.opened())
    report("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
