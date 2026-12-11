"""The serving screen: the inference node's scheduler under a mixed load, measured.

The scheduler lives on the `feature/inference-node` branch, not on this one. Rather than copy it, this module
reads `serving/node/scheduler.py` and the `serving/contract` package it imports from that branch's commit
(`git show`), unchanged, into `.medweave_local/observatory/serving-<rev>/`, and imports them from there. The
`serving.node` package itself is not imported (its server pulls in the model runtimes); only the scheduler.

The load: four hospitals send urgent, routine and batch requests at once to a node with two slots. Each
granted request sleeps for SERVICE seconds in place of running the model, so the waits measure the
scheduler, not the model. A request's class is the lowest of what it asked for and what its hospital may
ask for (`lowest`, also from that branch): D may ask for urgent, but it is only allowed routine.
"""

import importlib
import statistics
import subprocess
import sys
import threading
import time
import types

from observatory.environment import REPO, STATE

BRANCH = "origin/feature/inference-node"
PINNED = "6cf2b079702a5377d8622ba4c32c9ff9c2ce8d8e"
SERVICE = 0.04
CAPACITY = 2
CEILING = {"inst-1": "urgent", "inst-2": "urgent", "inst-3": "routine", "inst-4": "routine"}


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO, check=True, capture_output=True, text=True).stdout


def load_scheduler():
    """`serving.node.scheduler` and `serving.contract` from the pinned commit, imported from a local copy."""
    root = STATE / f"serving-{PINNED[:7]}"
    files = ["serving/__init__.py", "serving/node/scheduler.py"]
    files += [p for p in _git("ls-tree", "--name-only", PINNED, "serving/contract/").split() if p.endswith(".py")]
    for path in files:
        target = root / path
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(_git("show", f"{PINNED}:{path}"), encoding="utf-8")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    if "serving.node" not in sys.modules:  # the package's __init__ starts the server; only the scheduler is wanted
        package = types.ModuleType("serving.node")
        package.__path__ = [str(root / "serving" / "node")]
        sys.modules["serving.node"] = package
    scheduler = importlib.import_module("serving.node.scheduler")
    contract = importlib.import_module("serving.contract")
    return scheduler, contract


def available() -> dict:
    try:
        _git("cat-file", "-e", f"{PINNED}^{{commit}}")
        return {"available": True, "commit": PINNED[:7], "branch": BRANCH}
    except subprocess.CalledProcessError:
        return {"available": False, "commit": PINNED[:7], "branch": BRANCH, "hint": f"git fetch origin {BRANCH.split('/', 1)[1]}"}


def workload() -> list[tuple[float, str, str]]:
    """(arrival s, hospital, class asked): steady urgent and routine traffic, a growing pile of batch work."""
    arrivals = []
    for i in range(16):
        arrivals.append((0.30 + i * 0.22, ["inst-1", "inst-2"][i % 2], "urgent"))
    arrivals.append((1.5, "inst-4", "urgent"))  # D asks for more than it is allowed
    arrivals.append((2.6, "inst-4", "urgent"))
    for i in range(40):
        arrivals.append((0.05 + i * 0.09, ["inst-1", "inst-2", "inst-3", "inst-4"][i % 4], "routine"))
    for i in range(90):
        arrivals.append((0.10 + i * 0.035, ["inst-3", "inst-4"][i % 2], "batch"))
    return sorted(arrivals)


def run() -> dict:
    scheduler_module, contract = load_scheduler()
    RequestClass, lowest = contract.RequestClass, contract.lowest
    policy = scheduler_module.Policy(capacity=CAPACITY, max_queue=128, deadline_caps={
        RequestClass.URGENT: 1.0, RequestClass.ROUTINE: 5.0, RequestClass.BATCH: 30.0})  # fmt: skip
    scheduler = scheduler_module.Scheduler(policy)
    results, lock, started = [], threading.Lock(), time.monotonic()
    samples, stop = [], threading.Event()

    def request(at: float, site: str, asked: str, index: int) -> None:
        time.sleep(max(0.0, at - (time.monotonic() - started)))
        effective = lowest(RequestClass(asked), RequestClass(CEILING[site]))
        arrived = time.monotonic()
        record = {"site": site, "asked": asked, "class": str(effective), "arrived": round(arrived - started, 3)}
        try:
            with scheduler.slot(site=site, key="release-v1", effective=effective, deadline_at=arrived + policy.deadline_caps[effective]) as granted:
                record |= {"outcome": "served", "waited": round(granted.waited, 4), "served_as": str(granted.tier), "demoted": granted.demoted}
                time.sleep(SERVICE)
        except scheduler_module.Busy as busy:
            record |= {"outcome": "busy", "reason": busy.reason, "retry_after": round(busy.retry_after, 3)}
        except scheduler_module.Expired:
            record |= {"outcome": "expired"}
        with lock:
            results.append(record | {"index": index})

    def sample() -> None:
        while not stop.wait(0.05):
            load = scheduler.load()
            samples.append({"t": round(time.monotonic() - started, 2), "running": load.running,
                            "queued": {str(k): v for k, v in load.queued.items()}})  # fmt: skip

    threads = [threading.Thread(target=request, args=(*arrival, i)) for i, arrival in enumerate(workload())]
    sampler = threading.Thread(target=sample)
    sampler.start()
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    stop.set()
    sampler.join()

    def summary(cls: str) -> dict:
        mine = [r for r in results if r["class"] == cls]
        waits = sorted(r["waited"] for r in mine if r["outcome"] == "served")
        return {
            "requests": len(mine), "served": len(waits), "refused": sum(r["outcome"] != "served" for r in mine),
            "p50_ms": round(statistics.median(waits) * 1000, 1) if waits else None,
            "p95_ms": round(waits[min(len(waits) - 1, int(0.95 * len(waits)))] * 1000, 1) if waits else None,
            "max_ms": round(waits[-1] * 1000, 1) if waits else None,
        }  # fmt: skip

    capped = [r for r in results if r["asked"] != r["class"]]
    return {
        "commit": PINNED[:7], "branch": BRANCH, "capacity": CAPACITY, "service_ms": SERVICE * 1000,
        "classes": {cls: summary(cls) for cls in ("urgent", "routine", "batch")},
        "capped": [{"site": r["site"], "asked": r["asked"], "served_as": r["class"]} for r in capped],
        "samples": samples, "requests": sorted(results, key=lambda r: r["index"]),
        "peak_batch_queue": max((s["queued"]["batch"] for s in samples), default=0),
        "duration_s": round(time.monotonic() - started, 2),
    }  # fmt: skip
