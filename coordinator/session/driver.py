"""The leader's session driver: logical tasks from the schedule, attempts from committed state (T4.2).

Plan. `logical_tasks` turns `build_schedule(hospitals, rounds)` into one task per turn, id
`r<round>-<owner>`. The learning rate is `base * LRSchedule.factor(index)` for the turn's index in the
schedule, as in the Flower baseline. It belongs to the task, so a retried attempt trains at the same
rate and a deferred task never shifts the rates of the others.

One attempt, under the current leader fence:

1. Read the head version and the owner's committed cursor from the control store and assign the next
   attempt number (the first the store has no record of) at that base and cursor. A newer attempt
   supersedes the older ones in the same write.
2. The provider loads the parent Backbone from its C4 artifact (SHA-256 checked) and opens the attempt
   on its mutual-TLS port. The owner trains from its committed private state and stages the result
   under the contribution id; its committed checkpoint is untouched.
3. The provider's update is replicated through C4 and admitted with three-region evidence. Admission
   alone changes no cursor and promotes nothing.
4. Sequential policy: the provider's updated Backbone is the next version. It is replicated through
   C4 and published on the contribution's base version, together with the owner's cursor after the
   contribution.
5. The owner settles from `ControlStore.outcome`: promoted if published, discarded if aborted or
   superseded.

Failures:

- Provider lost before its update arrives (including after the owner staged): the same task is
  assigned again under a fresh attempt to the next reachable provider (`reassign_peer`). It starts
  from the same committed Backbone, cursor and private state and the same learning rate. The old
  attempt is superseded, so its late reply is refused at admission (`offer`) and its staged state is
  discarded when the owner settles.
- Owner lost before it reports: the attempt is aborted and the owner deferred. The others continue.
- Owner lost after reporting: the publication goes ahead; its staged state stays pending until it
  returns.

A lost hospital rejoins only at a round boundary: it settles everything it staged from the store's
outcomes and then trains from its committed cursor. Leader loss and recovery from records are C5.

Every step is appended to `trace` with the attempt's identity, versions and cursors.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum

from coordinator.artifacts.store import ArtifactStore
from coordinator.control.fence import Fence
from coordinator.control.records import (
    ArtifactManifest,
    AttemptRef,
    Publication,
    Result,
    Verdict,
    VersionRecord,
)
from coordinator.control.store import ControlStore
from coordinator.engine.adapters import DEFAULT_ADAPTER, ModelAdapter, adapter_of
from coordinator.engine.manifest import (
    Assignment,
    Contribution,
    RunManifest,
)
from coordinator.engine.turn import RunSettings
from coordinator.policy.spec import SEQUENTIAL
from coordinator.scheduling.adaptive import AdaptiveScheduler
from coordinator.scheduling.schedule import (
    SchedulingError,
    Turn,
    build_schedule,
    reassign_peer,
)
from coordinator.session.hospital import Hospital, OwnerResult, SiteLost
from coordinator.session.payload import backbone_bytes, read_update
from coordinator.transport.client import StepFailed
from split_learning.backbone import build_backbone
from split_learning.compute_peer import BackboneUpdate
from split_learning.schedule import LRSchedule

Events = Callable[[str, Assignment, object], None]


class SessionError(Exception):
    """The control store refused a write the driver's own reads said was valid."""


@dataclass(frozen=True)
class SessionPlan:
    hospitals: tuple[str, ...]
    rounds: int
    work_budget: int  # batches per task
    learning_rate: float
    lr_schedule: str = "cosine"
    lr_warmup: float = 0.05
    max_attempts: int = 3  # per task, before it is given up for this session

    @property
    def schedule(self) -> LRSchedule:
        return LRSchedule(self.lr_schedule, self.rounds * len(self.hospitals), self.lr_warmup)


@dataclass(frozen=True)
class LogicalTask:
    index: int  # position in the schedule: decides the learning rate
    round_number: int
    owner_id: str
    provider_id: str  # the scheduled provider; a retry may use another
    learning_rate: float

    @property
    def task_id(self) -> str:
        return f"r{self.round_number}-{self.owner_id}"


def logical_tasks(plan: SessionPlan) -> list[LogicalTask]:
    schedule = plan.schedule
    return [
        LogicalTask(index, turn.round_number, turn.data_owner_id, turn.compute_peer_id, plan.learning_rate * schedule.factor(index))
        for index, turn in enumerate(build_schedule(plan.hospitals, plan.rounds))
    ]


def session_manifest(
    run_id: str,
    hospitals: Sequence[str],
    settings: RunSettings,
    model_seed: int = 0,
    aggregation_policy: str = SEQUENTIAL,
    adapter: ModelAdapter = DEFAULT_ADAPTER,
) -> RunManifest:
    """The run manifest of a direct-path session: the adapter's id, version and tensor schema pinned
    (v1 unless another preset is given), sequential unless a policy key is given."""
    return RunManifest(
        run_id=run_id,
        adapter=adapter.adapter_id,
        adapter_version=adapter.version,
        dataset_id="pathmnist",
        partition_id=f"seed-{settings.partition_seed}",
        shared_tensors=adapter.shared_tensors,
        head_boundary=adapter.head_boundary,
        backbone_boundary=adapter.backbone_boundary,
        serialization_version=1,
        checkpoint_schema="institution-checkpoint-v1",
        sharing_policy="backbone",
        aggregation_policy=aggregation_policy,
        participants=tuple(hospitals),
        settings=settings,
        model_seed=model_seed,
    )


@dataclass(frozen=True)
class TraceEvent:
    kind: str  # assigned, provider-lost, owner-lost, deferred, admitted, published, refused, settled, rejoined, abandoned
    task_id: str = ""
    attempt: int | None = None
    owner_id: str = ""
    provider_id: str = ""
    base_version: str = ""
    cursor: int | None = None  # assigned: the cursor it starts from; published: the owner's cursor after it
    version: int | None = None  # published: the new version
    detail: str = ""


class _Next(Enum):
    DONE = "done"
    RETRY = "retry"
    DEFERRED = "deferred"


@dataclass
class SessionDriver:
    plan: SessionPlan
    manifest: RunManifest
    control: ControlStore
    fence: Fence
    artifacts: ArtifactStore
    hospitals: Mapping[str, Hospital]
    events: Events | None = None  # observer at "assigned", "provided", "staged", "admitted", "published"
    timeout: float = 30.0
    trace: list[TraceEvent] = field(default_factory=list)
    away: set[str] = field(default_factory=set)
    blocked: set[str] = field(default_factory=set)  # may provide compute, never own work (C6 reconciliation)
    scheduler: AdaptiveScheduler = field(default_factory=AdaptiveScheduler)

    @property
    def run_id(self) -> str:
        return self.manifest.run_id

    def open(self) -> VersionRecord:
        """Replicate the initial Backbone of the run's adapter and open the run on it as version 0."""
        data = backbone_bytes(self.run_id, 0, build_backbone(adapter_of(self.manifest).config).state_dict())
        result = self.control.open_run(self.fence, self.manifest, self.artifacts.replicate("backbone", data).evidence())
        if result.verdict not in (Verdict.RECORDED, Verdict.ALREADY):
            raise SessionError(f"open_run: {result.verdict} {result.reason}")
        return result.version

    def run(self, start: int = 0) -> list[TraceEvent]:
        """Run the logical tasks from index `start` (a successor resumes there, see `recovery`)."""
        per_round = len(self.plan.hospitals)
        for task in logical_tasks(self.plan)[start:]:
            if task.index % per_round == 0:
                self.boundary()
            self.run_task(task)
        self.boundary()
        return self.trace

    def boundary(self) -> None:
        """Between rounds: every lost hospital that is reachable again settles its staged work and rejoins."""
        for site_id in sorted(self.away - self.blocked):
            hospital = self.hospitals[site_id]
            if not hospital.up:
                continue
            settled = hospital.reconcile(self.control)
            self.away.discard(site_id)
            detail = ", ".join(f"{cid}: {how}" for cid, how in settled.items())
            self._record("rejoined", owner_id=site_id, cursor=self.control.cursor(self.run_id, site_id), detail=detail)

    def run_task(self, task: LogicalTask) -> None:
        if task.owner_id in self.blocked:
            self._record("deferred", task_id=task.task_id, owner_id=task.owner_id, detail="owner blocked: private state not reconciled")
            return
        if task.owner_id in self.away or not self.hospitals[task.owner_id].up:
            self.away.add(task.owner_id)
            self._record("deferred", task_id=task.task_id, owner_id=task.owner_id, detail="owner away")
            return
        last: Assignment | None = None
        for _ in range(self.plan.max_attempts):
            online = [h for h in self.plan.hospitals if h not in self.away and self.hospitals[h].up]
            try:
                turn = reassign_peer(Turn(task.round_number, task.owner_id, task.provider_id), self.plan.hospitals, online)
            except SchedulingError as error:
                self._record("deferred", task_id=task.task_id, owner_id=task.owner_id, detail=str(error))
                break
            last = self.assign(task, turn.compute_peer_id)
            step = self.attempt(last)
            if step is not _Next.RETRY:
                return
        if last is not None:
            self.control.abort(self.fence, self.run_id, AttemptRef(last.task_id, last.attempt))
            self._record("abandoned", **_identity(last), detail=f"after {last.attempt} attempts")

    def assign(self, task: LogicalTask, provider_id: str) -> Assignment:
        assignment = Assignment(
            run_id=self.run_id,
            manifest_id=self.manifest.manifest_id,
            task_id=task.task_id,
            attempt=self.next_attempt(task.task_id),
            round_number=task.round_number,
            owner_id=task.owner_id,
            provider_id=provider_id,
            base_version=str(self.control.head(self.run_id).version),
            lease_epoch=self.fence.epoch,
            work_budget=self.plan.work_budget,
            sampler_cursor=self.control.cursor(self.run_id, task.owner_id),
            learning_rate=task.learning_rate,
        )
        self._require(self.control.assign(self.fence, assignment), "assign")
        self._record("assigned", **_identity(assignment), cursor=assignment.sampler_cursor)
        self._event("assigned", assignment, None)
        return assignment

    def attempt(self, assignment: Assignment) -> _Next:
        owner, provider = self.hospitals[assignment.owner_id], self.hospitals[assignment.provider_id]
        parent = self.control.version(self.run_id, int(assignment.base_version))
        try:
            provider.provide(assignment, parent.artifact)
            self._event("provided", assignment, None)
            result = owner.own(assignment, provider.address, self.timeout)
            self._event("staged", assignment, result)
            payload = provider.deliver_update(assignment)
        except SiteLost as lost:
            return self._lost(assignment, lost.site_id)
        except StepFailed as failure:
            return self._lost(assignment, assignment.provider_id, str(failure))

        self._require(self.offer(assignment, result, payload), "publish")
        try:
            settled = owner.reconcile(self.control)
        except SiteLost:
            self.away.add(owner.site_id)
            self._record("owner-lost", **_identity(assignment), detail="before settling; its staged state waits")
            return _Next.DONE
        detail = ", ".join(f"{cid}: {how}" for cid, how in settled.items())
        self._record("settled", **_identity(assignment), detail=detail)
        return _Next.DONE

    def offer(self, assignment: Assignment, result: OwnerResult, payload: bytes) -> Result:
        """Admit an attempt's reply and publish it. Late replies of superseded attempts come here too."""
        update = read_update(payload, assignment.contribution_id)
        replication = self.artifacts.replicate("contribution", payload)
        contribution = Contribution(
            assignment, replication.digest, result.private_digest, result.summary.num_batches, result.summary.num_samples
        )
        admitted = self.control.admit(self.fence, contribution, replication.evidence())
        if admitted.verdict not in (Verdict.RECORDED, Verdict.ALREADY):
            self._record("refused", **_identity(assignment), detail=f"admit {admitted.verdict}: {admitted.reason}")
            return admitted
        self._record("admitted", **_identity(assignment), cursor=self.control.cursor(self.run_id, assignment.owner_id))
        self._event("admitted", assignment, contribution)

        return self.publish_admitted(contribution, update)

    def publish_admitted(self, contribution: Contribution, update: BackboneUpdate) -> Result:
        """Sequential policy: publish the contribution's updated Backbone as the version after its base."""
        if self.manifest.aggregation_policy != SEQUENTIAL:
            raise SessionError(f"the run's policy is {self.manifest.aggregation_policy!r}: contributions are published by its window")
        assignment = contribution.assignment
        parent = int(assignment.base_version)
        backbone = self.artifacts.replicate("backbone", backbone_bytes(self.run_id, parent + 1, update.state_dict))
        published = self.control.publish(self.fence, sequential_publication(contribution, backbone.evidence()))
        if published.verdict not in (Verdict.RECORDED, Verdict.ALREADY):
            self._record("refused", **_identity(assignment), detail=f"publish {published.verdict}: {published.reason}")
            return published
        self._record("published", **_identity(assignment), cursor=contribution.next_cursor, version=published.version.version)
        self._event("published", assignment, published.version)
        return published

    def _lost(self, assignment: Assignment, site_id: str, detail: str = "") -> _Next:
        self.away.add(site_id)
        if site_id == assignment.owner_id:
            self.control.abort(self.fence, self.run_id, AttemptRef(assignment.task_id, assignment.attempt))
            self._record("owner-lost", **_identity(assignment), detail=detail or "attempt aborted")
            self._record("deferred", task_id=assignment.task_id, owner_id=assignment.owner_id, detail="owner lost")
            return _Next.DEFERRED
        self._record("provider-lost", **_identity(assignment), detail=detail or "no update")
        return _Next.RETRY

    def next_attempt(self, task_id: str) -> int:
        attempt = 1
        while self.control.attempt(self.run_id, AttemptRef(task_id, attempt)) is not None:
            attempt += 1
        return attempt

    def _require(self, result: Result, operation: str) -> None:
        if result.verdict not in (Verdict.RECORDED, Verdict.ALREADY):
            raise SessionError(f"{operation}: {result.verdict} {result.reason}")

    def _event(self, point: str, assignment: Assignment, value: object) -> None:
        if self.events is not None:
            self.events(point, assignment, value)

    def _record(self, kind: str, **fields) -> None:
        self.trace.append(TraceEvent(kind, **fields))


def sequential_publication(contribution: Contribution, artifact: ArtifactManifest) -> Publication:
    """The publication of one contribution on its base version, with its owner's cursor after it."""
    assignment = contribution.assignment
    parent = int(assignment.base_version)
    return Publication(
        run_id=assignment.run_id,
        parent_version=parent,
        new_version=parent + 1,
        accepted=(AttemptRef(assignment.task_id, assignment.attempt),),
        consumed=(contribution.contribution_id,),
        artifact=artifact,
        cursors=((assignment.owner_id, contribution.next_cursor),),
    )


def _identity(assignment: Assignment) -> dict[str, object]:
    return {
        "task_id": assignment.task_id, "attempt": assignment.attempt, "owner_id": assignment.owner_id,
        "provider_id": assignment.provider_id, "base_version": assignment.base_version,
    }  # fmt: skip
