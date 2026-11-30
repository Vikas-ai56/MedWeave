"""The coordinator as its own process, for the C5 coordinator-death tests.

    python coordinator_process.py <config.json>

It connects to etcd, acquires leadership for `leader` (lease renewed in this process only), opens the
run and drives the session through `hospital_bridge` proxies. At the configured barrier (`point` of
`task`'s first attempt) it reports to the test and blocks; the test then kills it. It never resigns.
"""

import json
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from hospital_bridge import RemoteHospital, connect
from session_world import HOSPITALS, RUN, SETTINGS, plan

from coordinator.artifacts.regions import LocalRegionStore
from coordinator.artifacts.store import ArtifactStore
from coordinator.control.etcd_store import EtcdControlStore
from coordinator.session.driver import SessionDriver, session_manifest


def main(config_path: str) -> None:
    config = json.loads(Path(config_path).read_text())
    store = EtcdControlStore(config["endpoint"], config["namespace"], HOSPITALS, lease_ttl=config["lease_ttl"])
    bridge = connect(tuple(config["bridge"]), bytes.fromhex(config["authkey"]))
    lock = threading.Lock()

    def report(kind: str, payload: object) -> None:
        with lock:
            bridge.send(("report", kind, payload))
            bridge.recv()

    fence = store.acquire_leadership(config["leader"])
    report("leader", fence)
    root = Path(config["root"])
    artifacts = ArtifactStore(RUN, [LocalRegionStore(root / "regions" / h, h) for h in HOSPITALS], HOSPITALS)
    hospitals = {h: RemoteHospital(bridge, h) for h in HOSPITALS}
    barrier = (config["point"], config["task"])
    driver: SessionDriver

    def at_barrier(point, assignment, value) -> None:
        if (point, assignment.task_id) == barrier and assignment.attempt == 1:
            report("barrier", {"point": point, "assignment": assignment, "value": value, "trace": list(driver.trace), "fence": fence})
            threading.Event().wait()  # blocked here until the test kills this process

    driver = SessionDriver(plan(config["rounds"]), session_manifest(RUN, HOSPITALS, SETTINGS), store, fence, artifacts, hospitals, at_barrier)
    driver.open()
    driver.run()
    report("done", list(driver.trace))


if __name__ == "__main__":
    main(sys.argv[1])
