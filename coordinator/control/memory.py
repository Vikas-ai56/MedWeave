"""In-memory ControlStore: the reference backend for the shared contract.

`MemoryCluster` is the shared state (the stand-in for the etcd cluster); each `InMemoryControlStore`
is one client connection to it, so a former leader can stay connected while another hospital leads.
Every write checks the fence and applies its change under one lock, the in-memory counterpart of one
etcd transaction. The store revision rises by one per applied write, as etcd's does, and never moves on
a rejected one.
"""

import copy
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any

from coordinator.control import fence as fencing
from coordinator.control import rules
from coordinator.control.fence import Fence, FenceCheck
from coordinator.control.records import (
    AdmittedContribution,
    ArtifactManifest,
    AttemptRef,
    AttemptState,
    Collection,
    LeadershipHeld,
    NotEligible,
    Publication,
    Result,
    StaleLeader,
    Verdict,
    VersionRecord,
    WindowRecord,
)
from coordinator.engine.manifest import Assignment, Contribution, RunManifest
from coordinator.engine.staging import UNKNOWN, Outcome


@dataclass
class _Run:
    manifest: RunManifest
    versions: dict[int, VersionRecord]
    attempts: dict[str, dict[int, AttemptState]] = field(default_factory=dict)
    contributions: dict[str, AdmittedContribution] = field(default_factory=dict)
    cursors: dict[str, int] = field(default_factory=dict)
    collections: dict[str, Collection] = field(default_factory=dict)
    windows: dict[int, WindowRecord] = field(default_factory=dict)
    deadlines: dict[int, float] = field(default_factory=dict)  # parent -> deadline on the cluster's clock

    def state(self) -> rules.RunState:
        return rules.RunState(self.manifest, self.versions, self.attempts, self.contributions, self.cursors, self.collections, self.windows)


class MemoryCluster:
    """Shared authoritative state. `hospitals` may lead; `generation` names this control cluster."""

    def __init__(self, hospitals: frozenset[str], generation: str = "g1", clock: Callable[[], float] = time.monotonic) -> None:
        self.hospitals, self.generation, self.clock = frozenset(hospitals), generation, clock
        self.lock = threading.RLock()
        self.revision = 0
        self.last_epoch = 0
        self.leader: Fence | None = None
        self.runs: dict[str, _Run] = {}

    def connect(self) -> "InMemoryControlStore":
        return InMemoryControlStore(self)

    def backup(self) -> "MemoryCluster":
        """A copy of the authoritative state, as an etcd snapshot would hold it."""
        with self.lock:
            copied = MemoryCluster(self.hospitals, self.generation, self.clock)
            copied.revision, copied.last_epoch, copied.leader = self.revision, self.last_epoch, self.leader
            copied.runs = copy.deepcopy(self.runs)
            return copied

    @classmethod
    def restore(cls, backup: "MemoryCluster", generation: str) -> "MemoryCluster":
        """A new cluster from `backup` under a new generation, its stale leader record dropped (C6)."""
        if generation == backup.generation:
            raise ValueError("a restore needs a new generation")
        restored = backup.backup()
        restored.generation, restored.leader = generation, None
        restored.revision += 1
        return restored

    def expire_window_deadline(self, run_id: str, parent: int) -> None:
        """The window's deadline passes now (in etcd: its deadline lease is revoked)."""
        with self.lock:
            self.runs[run_id].deadlines[parent] = float("-inf")

    def expire_leader(self) -> None:
        """The leader's lease lapses (in etcd: the lease expires and its record is deleted)."""
        with self.lock:
            if self.leader is not None:
                self.leader = None
                self.revision += 1


class InMemoryControlStore:
    def __init__(self, cluster: MemoryCluster) -> None:
        self.cluster = cluster

    # leadership

    def acquire_leadership(self, candidate_id: str) -> Fence:
        cluster = self.cluster
        if candidate_id not in cluster.hospitals:
            raise NotEligible(f"{candidate_id} is not a hospital")
        with cluster.lock:
            if cluster.leader is not None:
                raise LeadershipHeld(cluster.leader)
            cluster.revision += 1
            cluster.last_epoch += 1
            cluster.leader = Fence(candidate_id, cluster.generation, cluster.last_epoch, cluster.revision)
            return cluster.leader

    def resign(self, fence: Fence) -> None:
        with self.cluster.lock:
            self._check(fence)
            self.cluster.leader = None
            self.cluster.revision += 1

    def leader(self) -> Fence | None:
        with self.cluster.lock:
            return self.cluster.leader

    def _check(self, fence: Fence) -> None:
        check = fencing.check_fence(fence, self.cluster.leader)
        if check is not FenceCheck.HOLDS:
            raise StaleLeader(check, fence)

    def _state(self, run_id: str) -> rules.RunState | None:
        run = self.cluster.runs.get(run_id)
        return None if run is None else run.state()

    # fenced writes

    def open_run(self, fence: Fence, manifest: RunManifest, artifact: ArtifactManifest) -> Result:
        with self.cluster.lock:
            self._check(fence)
            if refusal := rules.check_open_run(self._state(manifest.run_id), manifest, artifact, self.cluster.hospitals):
                return refusal
            genesis, cursors = rules.genesis_records(manifest, artifact, fence)
            self.cluster.runs[manifest.run_id] = _Run(manifest, {0: genesis}, cursors=cursors)
            self.cluster.revision += 1
            return Result(Verdict.RECORDED, version=genesis)

    def assign(self, fence: Fence, assignment: Assignment) -> Result:
        with self.cluster.lock:
            self._check(fence)
            if refusal := rules.check_assign(self._state(assignment.run_id), fence, assignment):
                return refusal
            run = self.cluster.runs[assignment.run_id]
            attempts = run.attempts.setdefault(assignment.task_id, {})
            attempts.update(rules.assign_records(run.state(), assignment))
            self.cluster.revision += 1
            return Result(Verdict.RECORDED, attempt=attempts[assignment.attempt])

    def abort(self, fence: Fence, run_id: str, attempt: AttemptRef) -> Result:
        with self.cluster.lock:
            self._check(fence)
            if refusal := rules.check_abort(self._state(run_id), attempt):
                return refusal
            run = self.cluster.runs[run_id]
            attempts = run.attempts[attempt.task_id]
            attempts[attempt.attempt] = rules.abort_record(run.state(), attempt)
            self.cluster.revision += 1
            return Result(Verdict.RECORDED, attempt=attempts[attempt.attempt])

    def admit(self, fence: Fence, contribution: Contribution, evidence: ArtifactManifest) -> Result:
        assignment = contribution.assignment
        with self.cluster.lock:
            self._check(fence)
            if refusal := rules.check_admit(self._state(assignment.run_id), contribution, evidence, self.cluster.hospitals):
                return refusal
            run = self.cluster.runs[assignment.run_id]
            admitted, state = rules.admit_records(run.state(), contribution, evidence)
            run.contributions[contribution.contribution_id] = admitted
            run.attempts[assignment.task_id][assignment.attempt] = state
            self.cluster.revision += 1
            return Result(Verdict.RECORDED, attempt=state, outcome=UNKNOWN)  # admitted from the head: not yet decided

    def publish(self, fence: Fence, publication: Publication) -> Result:
        with self.cluster.lock:
            self._check(fence)
            if refusal := rules.check_publish(self._state(publication.run_id), publication, self.cluster.hospitals):
                return refusal
            run = self.cluster.runs[publication.run_id]
            record, attempts, cursors = rules.publish_records(run.state(), publication, fence)
            run.versions[record.version] = record
            for state in attempts:
                run.attempts[state.assignment.task_id][state.assignment.attempt] = state
            run.cursors.update(cursors)
            self.cluster.revision += 1
            return Result(Verdict.RECORDED, version=record)

    def _collection(self, fence: Fence, run_id: str, check, record) -> Result:
        with self.cluster.lock:
            self._check(fence)
            if refusal := check(self._state(run_id)):
                return refusal
            run = self.cluster.runs[run_id]
            collection = record(run.state())
            run.collections[collection.digest] = collection
            self.cluster.revision += 1
            return Result(Verdict.RECORDED, collection=collection)

    def condemn(self, fence: Fence, run_id: str, digest: str) -> Result:
        return self._collection(fence, run_id, lambda s: rules.check_condemn(s, digest), lambda s: rules.condemn_record(s, digest))

    def collected(self, fence: Fence, run_id: str, digest: str) -> Result:
        return self._collection(fence, run_id, lambda s: rules.check_collected(s, digest), lambda s: rules.collected_record(s, digest))

    def rearm(self, fence: Fence, run_id: str, digest: str, collections: int) -> Result:
        return self._collection(fence, run_id, lambda s: rules.check_rearm(s, digest, collections), lambda s: rules.rearm_record(s, digest))

    def open_window(self, fence: Fence, window: WindowRecord) -> Result:
        with self.cluster.lock:
            self._check(fence)
            if refusal := rules.check_open_window(self._state(window.run_id), window):
                return refusal
            run = self.cluster.runs[window.run_id]
            run.windows[window.parent_version] = window
            run.deadlines[window.parent_version] = self.cluster.clock() + window.deadline_seconds
            self.cluster.revision += 1
            return Result(Verdict.RECORDED, window=window)

    def freeze_window(self, fence: Fence, run_id: str, parent: int, closure: str, frozen: tuple[str, ...]) -> Result:
        with self.cluster.lock:
            self._check(fence)
            remaining = self.window_remaining(run_id, parent)
            if refusal := rules.check_freeze_window(self._state(run_id), parent, closure, frozen, remaining == 0):
                return refusal
            run = self.cluster.runs[run_id]
            run.windows[parent] = rules.freeze_record(run.windows[parent], closure, frozen)
            self.cluster.revision += 1
            return Result(Verdict.RECORDED, window=run.windows[parent])

    # authoritative reads

    def run(self, run_id: str) -> RunManifest | None:
        with self.cluster.lock:
            run = self.cluster.runs.get(run_id)
            return None if run is None else run.manifest

    def head(self, run_id: str) -> VersionRecord | None:
        with self.cluster.lock:
            state = self._state(run_id)
            return None if state is None else state.head

    def version(self, run_id: str, version: int) -> VersionRecord | None:
        with self.cluster.lock:
            run = self.cluster.runs.get(run_id)
            return None if run is None else run.versions.get(version)

    def cursor(self, run_id: str, owner_id: str) -> int | None:
        with self.cluster.lock:
            run = self.cluster.runs.get(run_id)
            return None if run is None else run.cursors.get(owner_id)

    def attempt(self, run_id: str, attempt: AttemptRef) -> AttemptState | None:
        with self.cluster.lock:
            run = self.cluster.runs.get(run_id)
            return None if run is None else run.attempts.get(attempt.task_id, {}).get(attempt.attempt)

    def admitted(self, run_id: str, contribution_id: str) -> AdmittedContribution | None:
        with self.cluster.lock:
            run = self.cluster.runs.get(run_id)
            return None if run is None else run.contributions.get(contribution_id)

    def outcome(self, contribution_id: str, base_version: str) -> Outcome:
        with self.cluster.lock:
            return rules.outcome_of(self._state(contribution_id.split("/", 1)[0]), contribution_id, base_version)

    def collections(self, run_id: str) -> dict[str, Collection]:
        with self.cluster.lock:
            run = self.cluster.runs.get(run_id)
            return {} if run is None else dict(run.collections)

    def window(self, run_id: str, parent: int) -> WindowRecord | None:
        with self.cluster.lock:
            run = self.cluster.runs.get(run_id)
            return None if run is None else run.windows.get(parent)

    def window_remaining(self, run_id: str, parent: int) -> float | None:
        with self.cluster.lock:
            run = self.cluster.runs.get(run_id)
            if run is None or parent not in run.deadlines:
                return None
            return max(0.0, run.deadlines[parent] - self.cluster.clock())

    def snapshot(self) -> dict[str, Any]:
        with self.cluster.lock:
            cluster = self.cluster
            return {
                "revision": cluster.revision,
                "last_epoch": cluster.last_epoch,
                "leader": None if cluster.leader is None else asdict(cluster.leader),
                "runs": {
                    run_id: {
                        "manifest_id": run.manifest.manifest_id,
                        "versions": {n: asdict(r) for n, r in sorted(run.versions.items())},
                        "attempts": {t: {n: asdict(a) for n, a in sorted(by.items())} for t, by in sorted(run.attempts.items())},
                        "contributions": {c: asdict(a) for c, a in sorted(run.contributions.items())},
                        "cursors": dict(sorted(run.cursors.items())),
                        "collections": {d: asdict(c) for d, c in sorted(run.collections.items())},
                        "windows": {n: asdict(w) for n, w in sorted(run.windows.items())},
                    }
                    for run_id, run in sorted(cluster.runs.items())
                },
            }
