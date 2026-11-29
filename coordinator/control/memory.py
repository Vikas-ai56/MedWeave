"""In-memory ControlStore: the reference backend for the shared contract.

`MemoryCluster` is the shared state (the stand-in for the etcd cluster); each `InMemoryControlStore`
is one client connection to it, so a former leader can stay connected while another hospital leads.
Every write checks the fence and applies its change under one lock, the in-memory counterpart of one
etcd transaction. The store revision rises by one per applied write, as etcd's does, and never moves on
a rejected one.
"""

import threading
from dataclasses import asdict, dataclass, field, replace
from typing import Any

from coordinator.control import fence as fencing
from coordinator.control import rules
from coordinator.control.fence import Fence, FenceCheck
from coordinator.control.records import (
    AdmittedContribution,
    ArtifactManifest,
    AttemptRef,
    AttemptState,
    AttemptStatus,
    LeadershipHeld,
    NotEligible,
    Publication,
    Result,
    StaleLeader,
    Verdict,
    VersionRecord,
)
from coordinator.engine.manifest import Assignment, Contribution, RunManifest
from coordinator.engine.staging import Outcome


@dataclass
class _Run:
    manifest: RunManifest
    versions: dict[int, VersionRecord]
    attempts: dict[str, dict[int, AttemptState]] = field(default_factory=dict)
    contributions: dict[str, AdmittedContribution] = field(default_factory=dict)
    cursors: dict[str, int] = field(default_factory=dict)

    def state(self) -> rules.RunState:
        return rules.RunState(self.manifest, self.versions, self.attempts, self.contributions, self.cursors)


class MemoryCluster:
    """Shared authoritative state. `hospitals` may lead; `generation` names this control cluster."""

    def __init__(self, hospitals: frozenset[str], generation: str = "g1") -> None:
        self.hospitals, self.generation = frozenset(hospitals), generation
        self.lock = threading.RLock()
        self.revision = 0
        self.last_epoch = 0
        self.leader: Fence | None = None
        self.runs: dict[str, _Run] = {}

    def connect(self) -> "InMemoryControlStore":
        return InMemoryControlStore(self)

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
            genesis = VersionRecord(manifest.run_id, 0, None, artifact, None, published_by=(fence.holder_id, fence.epoch))
            self.cluster.runs[manifest.run_id] = _Run(manifest, {0: genesis}, cursors=dict.fromkeys(manifest.participants, 0))
            self.cluster.revision += 1
            return Result(Verdict.RECORDED, version=genesis)

    def assign(self, fence: Fence, assignment: Assignment) -> Result:
        with self.cluster.lock:
            self._check(fence)
            if refusal := rules.check_assign(self._state(assignment.run_id), fence, assignment):
                return refusal
            run = self.cluster.runs[assignment.run_id]
            attempts = run.attempts.setdefault(assignment.task_id, {})
            for number, previous in attempts.items():
                if previous.status in (AttemptStatus.OPEN, AttemptStatus.ADMITTED):
                    attempts[number] = replace(previous, status=AttemptStatus.SUPERSEDED)
            attempts[assignment.attempt] = AttemptState(assignment, AttemptStatus.OPEN)
            self.cluster.revision += 1
            return Result(Verdict.RECORDED, attempt=attempts[assignment.attempt])

    def abort(self, fence: Fence, run_id: str, attempt: AttemptRef) -> Result:
        with self.cluster.lock:
            self._check(fence)
            if refusal := rules.check_abort(self._state(run_id), attempt):
                return refusal
            attempts = self.cluster.runs[run_id].attempts[attempt.task_id]
            attempts[attempt.attempt] = replace(attempts[attempt.attempt], status=AttemptStatus.ABORTED)
            self.cluster.revision += 1
            return Result(Verdict.RECORDED, attempt=attempts[attempt.attempt])

    def admit(self, fence: Fence, contribution: Contribution, evidence: ArtifactManifest) -> Result:
        assignment = contribution.assignment
        with self.cluster.lock:
            self._check(fence)
            if refusal := rules.check_admit(self._state(assignment.run_id), contribution, evidence, self.cluster.hospitals):
                return refusal
            run = self.cluster.runs[assignment.run_id]
            run.contributions[contribution.contribution_id] = AdmittedContribution(contribution, evidence)
            attempts = run.attempts[assignment.task_id]
            attempts[assignment.attempt] = replace(
                attempts[assignment.attempt], status=AttemptStatus.ADMITTED, contribution_digest=contribution.content_digest
            )
            self.cluster.revision += 1
            return Result(Verdict.RECORDED, attempt=attempts[assignment.attempt], outcome=rules.outcome_of(run.state(), contribution.contribution_id))

    def publish(self, fence: Fence, publication: Publication) -> Result:
        with self.cluster.lock:
            self._check(fence)
            if refusal := rules.check_publish(self._state(publication.run_id), publication, self.cluster.hospitals):
                return refusal
            run = self.cluster.runs[publication.run_id]
            record = VersionRecord(
                publication.run_id,
                publication.new_version,
                publication.parent_version,
                publication.artifact,
                publication.publication_id,
                tuple(sorted(publication.accepted)),
                publication.consumed,
                tuple(sorted(publication.cursors)),
                (fence.holder_id, fence.epoch),
            )
            run.versions[record.version] = record
            for ref in publication.accepted:
                attempts = run.attempts[ref.task_id]
                attempts[ref.attempt] = replace(attempts[ref.attempt], status=AttemptStatus.COMMITTED, committed_in=record.version)
            run.cursors.update(dict(publication.cursors))
            self.cluster.revision += 1
            return Result(Verdict.RECORDED, version=record)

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

    def outcome(self, contribution_id: str, base_version: str) -> Outcome:
        with self.cluster.lock:
            return rules.outcome_of(self._state(contribution_id.split("/", 1)[0]), contribution_id, base_version)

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
                    }
                    for run_id, run in sorted(cluster.runs.items())
                },
            }
