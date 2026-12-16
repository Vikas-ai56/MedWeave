"""The launcher of the four-process run: processes, clock calibration, traces, reference, scenarios.

**Timing basis.** Each hospital records `time.monotonic()` in its own process. Before and after a run the
launcher calibrates every hospital process. It asks for the remote clock in a round trip and keeps the
fastest of `samples` round trips: the remote reading lies between the launcher's send and receive, so
`offset = remote - midpoint` holds within `+-rtt/2`. Times from different processes are comparable when
every offset is within its bound (the processes share one clock, on Windows QueryPerformanceCounter);
the larger bound is reported with the overlap.

**Same-work reference.** Each assignment is trained alone in this process from the same parent, data,
learning rate, noise and batch-v2 randomness at the hospitals' thread count, with the preset the launcher
selected (`Launch.adapter`, not the manifest the processes resolved it from). The merge is T2.1's
sample-weighted delta average of those updates. The evidence also lists the convolution layers of the
published Backbone and of every committed private checkpoint, against the ones the preset builds, so a
v1 run carrying a v2 label cannot pass on its manifest id alone.
"""

import json
import os
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Self

import torch

from coordinator.control.etcd_store import EtcdControlStore
from coordinator.control.records import LeadershipHeld, Publication
from coordinator.engine.adapters import DEFAULT_ADAPTER, ModelAdapter
from coordinator.engine.fingerprint import fingerprint, institution_state
from coordinator.engine.handlers import Site, load_institution, owner_batches
from coordinator.engine.manifest import Assignment
from coordinator.engine.turn import RunSettings
from coordinator.session.aggregation import SyncBackboneFedAvg
from coordinator.session.driver import SessionDriver
from coordinator.session.hospital import OwnerResult
from coordinator.session.payload import read_backbone
from experiments.distributed.four_process.bridge import RemoteHospital
from experiments.distributed.four_process.common import (
    HOSPITALS,
    RUN,
    SETTINGS,
    artifacts,
    conv_layout,
    manifest,
    plan,
)
from experiments.distributed.sync_backbone_avg import average_backbone_deltas
from privacy import GaussianActivationNoise, derive_seed
from split_learning.backbone import build_backbone
from split_learning.compute_peer import ComputePeer
from split_learning.config import SplitModelConfig
from split_learning.institution import Institution
from split_learning.training import Summary, train_batches

REPO = Path(__file__).resolve().parents[3]
LEADER, SUCCESSOR = "inst-3", "inst-1"


@dataclass
class Launch:
    """The hospital processes and coordinators of one run, under `root`; a context manager."""

    root: Path
    data_dir: Path
    certs: Path
    endpoints: list[str]
    namespace: str
    threads: int = 1
    adapter: ModelAdapter = DEFAULT_ADAPTER  # the preset only the coordinator is told
    hospitals: dict[str, dict] = field(default_factory=dict)  # site -> ready record
    remotes: dict[str, RemoteHospital] = field(default_factory=dict)
    processes: dict[str, subprocess.Popen] = field(default_factory=dict)

    def __enter__(self) -> Self:
        self.root.mkdir(parents=True, exist_ok=True)
        for site in HOSPITALS:
            self._spawn(site, "hospital_main", {
                "site": site, "root": str(self.root), "data_dir": str(self.data_dir), "certs": str(self.certs),
                "endpoint": self.endpoints[HOSPITALS.index(site) % len(self.endpoints)], "namespace": self.namespace,
                "threads": self.threads,
            })  # fmt: skip
        for site in HOSPITALS:
            self.hospitals[site] = self._ready(site)
            entry = self.hospitals[site]
            self.remotes[site] = RemoteHospital(site, tuple(entry["bridge"]), bytes.fromhex(entry["authkey"]))
        return self

    def __exit__(self, *_) -> None:
        for remote in self.remotes.values():
            remote.close()
        for process in self.processes.values():
            if process.poll() is None:
                process.kill()
            process.wait(timeout=30)

    def coordinator(self, name: str, leader: str, budget: int, floor: int, deadline: float, **options) -> Path:
        """Start a coordinator process; its JSON-lines report is returned."""
        report = self.root / f"{name}.report.jsonl"
        self._spawn(name, "coordinator_main", {
            "root": str(self.root), "endpoint": self.endpoints[-1], "namespace": self.namespace, "leader": leader,
            "hospitals": self.hospitals, "budget": budget, "floor": floor, "deadline": deadline, "lease_ttl": 3,
            "slot_ttl": 120, "adapter": list(self.adapter.key), "report": str(report), **options,
        })  # fmt: skip
        return report

    def wait_for(self, name: str, report: Path, kind: str, timeout: float = 600.0) -> dict:
        """The first `kind` line of a coordinator's report; fails fast if the process ended without it."""
        started = time.monotonic()
        while time.monotonic() - started < timeout:
            for line in report.read_text(encoding="utf-8").splitlines() if report.exists() else []:
                entry = json.loads(line)
                if entry["kind"] == kind:
                    return entry
            if self.processes[name].poll() is not None:
                raise RuntimeError(f"{name} exited ({self.processes[name].returncode}) before {kind!r}: see {self.root / (name + '.log')}")
            time.sleep(0.1)
        raise TimeoutError(f"{name}: no {kind!r} report in {timeout} s")

    def kill(self, name: str) -> float:
        """Kill a process outright (TerminateProcess on Windows, SIGKILL elsewhere); the launcher's clock then."""
        self.processes[name].kill()
        self.processes[name].wait(timeout=30)
        return time.monotonic()

    def _spawn(self, name: str, module: str, config: dict) -> None:
        path = self.root / f"{name}.json"
        path.write_text(json.dumps(config, indent=2))
        log = (self.root / f"{name}.log").open("w")
        self.processes[name] = subprocess.Popen(
            [sys.executable, "-m", f"experiments.distributed.four_process.{module}", str(path)],
            cwd=REPO, stdout=log, stderr=subprocess.STDOUT,
        )  # fmt: skip

    def _ready(self, site: str, timeout: float = 180.0) -> dict:
        """The hospital's ready record. On Windows the file cannot be opened while the hospital renames it
        into place (PermissionError), so a read is retried until it gives a whole record."""
        path, started = self.root / "ready" / f"{site}.json", time.monotonic()
        while True:
            try:
                return json.loads(path.read_text())
            except (FileNotFoundError, PermissionError, json.JSONDecodeError):
                pass
            if self.processes[site].poll() is not None:
                raise RuntimeError(f"hospital {site} exited before serving: see {self.root / (site + '.log')}")
            if time.monotonic() - started > timeout:
                raise TimeoutError(f"hospital {site} not ready in {timeout} s")
            time.sleep(0.1)


def calibrate(remotes: dict[str, RemoteHospital], samples: int = 40) -> dict[str, dict]:
    """Per hospital process: its clock's offset from this process's, bounded by half the best round trip."""
    calibrated = {}
    for site, remote in remotes.items():
        best = None
        for _ in range(samples):
            sent = time.monotonic()
            remote_time, pid, implementation = remote.clock()
            received = time.monotonic()
            if best is None or received - sent < best[1] - best[0]:
                best = (sent, received, remote_time, pid, implementation)
        sent, received, remote_time, pid, implementation = best
        offset, bound = remote_time - (sent + received) / 2, (received - sent) / 2
        calibrated[site] = {"pid": pid, "clock": implementation, "offset_us": round(offset * 1e6, 1), "bound_us": round(bound * 1e6, 1), "within_bound": abs(offset) <= bound}
    return calibrated


def read_traces(root: Path) -> list[dict]:
    return [json.loads(line) for site in HOSPITALS for line in (root / "trace" / f"{site}.jsonl").read_text(encoding="utf-8").splitlines()]


def timeline(events: list[dict], leases: dict[str, int]) -> dict:
    """Owner batch work and provider steps per hospital process, and the interval all four owners trained."""
    by_site = {}
    for site in HOSPITALS:
        own = [e for e in events if e["site"] == site and e["owner"] == site and e["point"] in ("batches-started", "batches-finished")]
        steps = sorted(e["value"] for e in events if e["site"] == site and e["point"] == "provider-step")
        started = min(e["value"] for e in own if e["point"] == "batches-started")
        finished = max(e["value"] for e in own if e["point"] == "batches-finished")
        owned = next(e["contribution"] for e in own)
        served = {e["contribution"] for e in events if e["site"] == site and e["point"] == "provider-step"}
        by_site[site] = {
            "pids": sorted({e["pid"] for e in events if e["site"] == site}), "owner_contribution": owned,
            "owner_lease": leases[owned], "provider_contribution": sorted(served), "provider_lease": [leases[c] for c in sorted(served)],
            "owner_batch_work": (started, finished), "provider_steps": (steps[0], steps[-1], len(steps)) if steps else None,
        }  # fmt: skip
    latest_start = max(s["owner_batch_work"][0] for s in by_site.values())
    earliest_finish = min(s["owner_batch_work"][1] for s in by_site.values())
    origin = min(s["owner_batch_work"][0] for s in by_site.values())

    def ms(t: float) -> float:
        return round((t - origin) * 1000, 1)

    for entry in by_site.values():
        entry["owner_batch_work_ms"] = tuple(ms(t) for t in entry.pop("owner_batch_work"))
        steps = entry.pop("provider_steps")
        entry["provider_steps_ms"] = None if steps is None else (ms(steps[0]), ms(steps[1]), steps[2])
    return {"hospitals": by_site, "latest_start_ms": ms(latest_start), "earliest_finish_ms": ms(earliest_finish), "all_four_overlap_ms": round((earliest_finish - latest_start) * 1000, 1)}


def reference(data_dir: Path, scratch: Path, assignments: Sequence[Assignment], parent: dict, threads: int, model: SplitModelConfig,
              settings: RunSettings = SETTINGS) -> dict:
    """Each assignment trained alone in this process from `parent` with preset `model`, and their sample-weighted merge."""
    previous = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        trained = {}
        for assignment in assignments:
            site = Site(assignment.owner_id, scratch / assignment.contribution_id.replace("/", "_"), data_dir)
            institution = load_institution(site, settings, assignment.learning_rate, model)
            peer = ComputePeer(model, settings.optimizer_at(assignment.learning_rate))
            peer.load_backbone(parent, assignment.base_version)
            noise = GaussianActivationNoise(settings.noise_std, derive_seed(settings.noise_seed, assignment.owner_id, assignment.round_number))
            summary = train_batches(institution, peer, owner_batches(site, settings, assignment.as_turn(30.0), institution), perturb=noise)
            trained[assignment.owner_id] = (fingerprint(institution_state(institution)), peer.backbone_update().state_dict, summary.num_samples)
    finally:
        torch.set_num_threads(previous)
    total = sum(samples for _, _, samples in trained.values())
    merged = average_backbone_deltas(parent, {owner: (update, samples / total) for owner, (_, update, samples) in trained.items()})
    return {"private": {owner: private for owner, (private, _, _) in trained.items()}, "backbone": fingerprint(merged), "samples": {o: s for o, (_, _, s) in trained.items()}}


def preset_layers(adapter: ModelAdapter) -> dict:
    """The convolution layers `adapter` builds, from the preset itself rather than from the run."""
    institution = Institution("reference", adapter.config)
    return {
        "backbone": conv_layout(build_backbone(adapter.config).state_dict()),
        "private": {"head": conv_layout(institution.head.state_dict()), "tail": conv_layout(institution.tail.state_dict())},
    }


def committed(store: EtcdControlStore, launch: Launch, version: int) -> dict:
    head = store.head(RUN)
    record = store.version(RUN, version)
    backbone = read_backbone(artifacts(launch.root / "regions").read(record.artifact.digest), RUN, version)
    manifest = store.run(RUN)
    return {
        "head": head.version, "backbone": fingerprint(backbone), "consumed": list(record.consumed),
        "adapter": {"id": manifest.adapter, "version": manifest.adapter_version, "manifest_id": manifest.manifest_id},
        "layers": {"backbone": conv_layout(backbone), "private": {site: remote.layout() for site, remote in launch.remotes.items()}},
        "private": {site: remote.committed_fingerprint() for site, remote in launch.remotes.items()},
        "cursors": {site: store.cursor(RUN, site) for site in HOSPITALS},
    }  # fmt: skip


def trained_attempts(report: Path) -> dict[str, dict]:
    entry = next(json.loads(line) for line in report.read_text(encoding="utf-8").splitlines() if json.loads(line)["kind"] == "trained")
    return {a["owner"]: a for a in entry["attempts"]}


def overlap_run(launch: Launch, budget: int, etcd_pids: dict[str, int], deadline: float = 120.0) -> dict:
    """All four owners train at once in their own processes; the window closes complete and publishes v1."""
    before = calibrate(launch.remotes)
    report = launch.coordinator("coordinator", LEADER, budget, floor=3, deadline=deadline)
    done = launch.wait_for("coordinator", report, "done")
    after = calibrate(launch.remotes)
    attempts = trained_attempts(report)
    leases = {a["contribution"]: a["lease_id"] for a in attempts.values()}
    store = EtcdControlStore(launch.endpoints[0], launch.namespace, HOSPITALS)
    try:
        result = committed(store, launch, 1)
        parent = read_backbone(artifacts(launch.root / "regions").read(store.version(RUN, 0).artifact.digest), RUN, 0)
    finally:
        store.close()
    assignments = [Assignment.from_dict(attempts[o]["assignment"]) for o in HOSPITALS]
    expected = reference(launch.data_dir, launch.root / "reference", assignments, parent, launch.threads, launch.adapter.config)
    layers = preset_layers(launch.adapter)
    outcome = next(json.loads(line) for line in report.read_text(encoding="utf-8").splitlines() if json.loads(line)["kind"] == "outcome")
    return {
        "layout": {"launcher_pid": os.getpid(), "coordinator_pid": done["pid"], "hospitals": {s: e["pid"] for s, e in launch.hospitals.items()},
                   "split_step": {s: e["split_step"] for s, e in launch.hospitals.items()}, "etcd_voters": etcd_pids, "threads_per_hospital": launch.threads},
        "calibration": {"before": before, "after": after},
        "timeline": timeline(read_traces(launch.root), leases),
        "outcome": outcome, "committed": result, "reference": expected, "preset_layers": layers,
        "matches": {
            "backbone": result["backbone"] == expected["backbone"],
            "private": result["private"] == expected["private"],
            "cursors": result["cursors"] == dict.fromkeys(HOSPITALS, budget),
            "adapter": (result["adapter"]["id"], result["adapter"]["version"]) == launch.adapter.key,
            "layers": result["layers"] == {"backbone": layers["backbone"], "private": dict.fromkeys(HOSPITALS, layers["private"])},
        },
    }  # fmt: skip


def kill_run(launch: Launch, budget: int, deadline: float = 15.0, withheld: str = "inst-4") -> dict:
    """Freeze a partial cohort, kill the coordinator before publication, recover and publish from records."""
    report = launch.coordinator("doomed", LEADER, budget, floor=3, deadline=deadline, withhold=[withheld], barrier="frozen")
    frozen = launch.wait_for("doomed", report, "frozen")
    killed_at = launch.kill("doomed")
    attempts = trained_attempts(report)

    store = EtcdControlStore(launch.endpoints[0], launch.namespace, HOSPITALS)
    try:
        before = store.snapshot()
        nothing_published = store.head(RUN).version == 0
        while True:
            try:
                fence = store.acquire_leadership(SUCCESSOR)
                break
            except LeadershipHeld:
                time.sleep(0.1)
        lapse = time.monotonic() - killed_at
        driver = SessionDriver(plan(budget), manifest(3, deadline, launch.adapter), store, fence, artifacts(launch.root / "regions"), launch.remotes)
        recovered = SyncBackboneFedAvg.recover(driver, 0)
        recovered_record = json.loads(json.dumps(asdict(recovered.record)))  # as the dead leader reported it: JSON
        outcome = recovered.close_if_due()
        after_publish = store.snapshot()

        late = attempts[withheld]
        assignment = Assignment.from_dict(late["assignment"])
        payload = launch.remotes[assignment.provider_id].deliver_update(assignment)
        offered = recovered.offer(assignment, OwnerResult(assignment, late["private_digest"], Summary(**late["summary"])), payload)
        after_late = store.snapshot()

        replay = SyncBackboneFedAvg.recover(driver, 0).close_if_due()
        head = store.head(RUN)
        republished = store.publish(fence, Publication(RUN, 0, 1, head.accepted, head.consumed, head.artifact, head.cursors))
        after_replay = store.snapshot()
        settled = {site: remote.reconcile() for site, remote in launch.remotes.items()}
        result = committed(store, launch, 1)
        parent = read_backbone(artifacts(launch.root / "regions").read(store.version(RUN, 0).artifact.digest), RUN, 0)
        versions = [v for v in range(4) if store.version(RUN, v) is not None]
    finally:
        store.close()
    included = [Assignment.from_dict(attempts[o]["assignment"]) for o in HOSPITALS if o != withheld]
    expected = reference(launch.data_dir, launch.root / "reference", included, parent, launch.threads, launch.adapter.config)
    return {
        "killed_pid": frozen["pid"], "frozen_by_old_leader": frozen["window"], "recovered_window": recovered_record,
        "old_fence_epoch": json.loads(report.read_text(encoding="utf-8").splitlines()[0])["fence"]["epoch"], "successor_fence": asdict(fence),
        "leader_lapse_s": round(lapse, 2), "nothing_published_before_recovery": nothing_published, "store_before_recovery_revision": before["revision"],
        "outcome": {"state": str(outcome.state), "closure": outcome.closure, "version": outcome.version.version, "included": list(outcome.included), "excluded": list(outcome.excluded)},
        "late": {"verdict": str(offered.verdict), "reason": offered.reason, "store_unchanged": after_late == after_publish},
        "replay": {"recovered_state": str(replay.state), "same_version": replay.version == outcome.version, "republish": str(republished.verdict),
                   "store_unchanged": after_replay == after_publish},
        "versions": versions, "settled": settled, "committed": result, "reference": expected,
        "matches": {
            "backbone": result["backbone"] == expected["backbone"],
            "private": {s: result["private"][s] == expected["private"][s] for s in expected["private"]},
            "excluded_private_none": result["private"][withheld] is None,
            "cursors": result["cursors"] == {s: (0 if s == withheld else budget) for s in HOSPITALS},
        },
    }  # fmt: skip
