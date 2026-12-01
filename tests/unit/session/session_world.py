"""A four-hospital session world for the T4.2 tests, and the in-process reference it must match.

Each hospital has its own state directory, its own site certificate and a temporary directory as its
artifact region. Leadership is held by `LEADER` throughout (leader loss is C5). Every observer point,
from the driver and from the hospitals, goes through one `Observer` that logs it and calls the
handlers a test registered for it.
"""

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from coordinator.artifacts.regions import LocalRegionStore
from coordinator.artifacts.store import ArtifactStore
from coordinator.control.store import ControlStore
from coordinator.engine.adapters import DEFAULT_ADAPTER, ModelAdapter
from coordinator.engine.fingerprint import (
    fingerprint,
    institution_checkpoint_state,
    institution_state,
)
from coordinator.engine.handlers import Site, load_institution, owner_batches
from coordinator.engine.manifest import Assignment
from coordinator.engine.randomness import BATCH_V2
from coordinator.engine.turn import MODEL_CONFIG, RunSettings, TurnAssignment
from coordinator.policy.spec import SEQUENTIAL
from coordinator.session.driver import (
    SessionDriver,
    SessionPlan,
    logical_tasks,
    session_manifest,
)
from coordinator.session.hospital import Hospital
from coordinator.session.payload import read_backbone
from coordinator.transport.client import RetryPolicy
from coordinator.transport.tls import SiteTLS
from institution_data.provision import DEFAULT_INSTITUTION_IDS
from privacy import GaussianActivationNoise, derive_seed
from split_learning.backbone import build_backbone
from split_learning.checkpoint import save_institution_checkpoint
from split_learning.compute_peer import BackboneUpdate, ComputePeer
from split_learning.training import Summary, train_batches

HOSPITALS = DEFAULT_INSTITUTION_IDS  # inst-1 .. inst-4, as provisioned by `provisioned_data_dir`
LEADER = "inst-3"
RUN = "session-1"
BUDGET = 2
BASE_RATE = 1e-3
SETTINGS = RunSettings("adamw", 1e-4, 0, 4, True, 0.2, 0.15, 0, randomness=BATCH_V2)
POLICY = RetryPolicy(max_sends=3, step_deadline=20.0, rpc_timeout=5.0, initial_backoff=0.01, max_backoff=0.05)

Handler = Callable[[Assignment, object], None]


def plan(rounds: int, budget: int = BUDGET) -> SessionPlan:
    return SessionPlan(HOSPITALS, rounds, budget, BASE_RATE)


@dataclass
class Observer:
    log: list[tuple[str, Assignment, object]] = field(default_factory=list)
    handlers: dict[str, list[Handler]] = field(default_factory=lambda: defaultdict(list))

    def on(self, point: str, handler: Handler) -> None:
        self.handlers[point].append(handler)

    def __call__(self, point: str, assignment: Assignment, value: object) -> None:
        self.log.append((point, assignment, value))
        for handler in self.handlers[point]:
            handler(assignment, value)

    def seen(self, point: str, task_id: str) -> dict[int, object]:
        """Attempt number -> value logged at `point` for that task."""
        return {a.attempt: value for p, a, value in self.log if p == point and a.task_id == task_id}


@dataclass
class World:
    driver: SessionDriver
    control: ControlStore
    artifacts: ArtifactStore
    hospitals: dict[str, Hospital]
    observer: Observer

    def close(self) -> None:
        for hospital in self.hospitals.values():
            hospital.lose()


def build_world(
    root: Path,
    data_dir: Path,
    certs: Path,
    control: ControlStore,
    rounds: int,
    regions: tuple[str, ...] = HOSPITALS,
    budget: int = BUDGET,
    policy: str = SEQUENTIAL,
    adapter: ModelAdapter = DEFAULT_ADAPTER,
) -> World:
    """`regions`: the hospitals whose temporary directories receive artifact copies (all four by default);
    `policy`: the run's aggregation policy key."""
    artifacts = ArtifactStore(RUN, [LocalRegionStore(root / "regions" / h, h) for h in regions], HOSPITALS)
    observer = Observer()
    hospitals = {
        h: Hospital(Site(h, root / "sites" / h, data_dir), SiteTLS.from_dir(certs, h), SETTINGS, artifacts, POLICY, observer, manifests=control.run)
        for h in HOSPITALS
    }
    fence = control.acquire_leadership(LEADER)
    manifest = session_manifest(RUN, HOSPITALS, SETTINGS, aggregation_policy=policy, adapter=adapter)
    driver = SessionDriver(plan(rounds, budget), manifest, control, fence, artifacts, hospitals, observer)
    driver.open()
    return World(driver, control, artifacts, hospitals, observer)


def successor(world: World, control: ControlStore, candidate: str) -> SessionDriver:
    """A new leader's driver: a fresh fence and none of the predecessor's in-memory state."""
    fence = control.acquire_leadership(candidate)
    old = world.driver
    return SessionDriver(old.plan, old.manifest, control, fence, world.artifacts, world.hospitals, world.observer)


def final_state(world: World) -> dict[str, object]:
    """Head version and Backbone, every committed private checkpoint and cursor."""
    head = world.control.head(RUN)
    backbone = read_backbone(world.artifacts.read(head.artifact.digest), RUN, head.version)
    return {
        "version": head.version,
        "backbone": fingerprint(backbone),
        "private": {h: hospital.committed_fingerprint() for h, hospital in world.hospitals.items()},
        "cursors": {h: world.control.cursor(RUN, h) for h in HOSPITALS},
    }


def reference_session(
    root: Path, data_dir: Path, rounds: int, skipped: frozenset[str] = frozenset(), fresh_before: frozenset[str] = frozenset()
) -> dict[str, object]:
    """The same logical tasks chained in process with `train_batches`: no transport, store or artifacts.

    `skipped` tasks are not run; before a `fresh_before` task its owner's private state is discarded.
    """
    backbone, version = build_backbone(MODEL_CONFIG).state_dict(), 0
    cursors = dict.fromkeys(HOSPITALS, 0)
    sites = {h: Site(h, root / h, data_dir) for h in HOSPITALS}
    for task in logical_tasks(plan(rounds)):
        if task.task_id in skipped:
            continue
        site, owner = sites[task.owner_id], task.owner_id
        if task.task_id in fresh_before:
            site.checkpoint.unlink(missing_ok=True)
        institution = load_institution(site, SETTINGS, task.learning_rate)
        peer = ComputePeer(MODEL_CONFIG, SETTINGS.optimizer_at(task.learning_rate))
        peer.load_backbone(backbone, str(version))
        turn = TurnAssignment(task.round_number, owner, task.provider_id, str(version), "", BUDGET, 30.0, task.learning_rate, cursors[owner])
        noise = GaussianActivationNoise(SETTINGS.noise_std, derive_seed(SETTINGS.noise_seed, owner, task.round_number))
        train_batches(institution, peer, owner_batches(site, SETTINGS, turn, institution), perturb=noise)
        site.checkpoint.parent.mkdir(parents=True, exist_ok=True)
        save_institution_checkpoint(site.checkpoint, institution)
        backbone = {name: tensor.clone() for name, tensor in peer.backbone_update().state_dict.items()}
        version, cursors[owner] = version + 1, cursors[owner] + BUDGET
    return {
        "version": version,
        "backbone": fingerprint(backbone),
        "private": {h: fingerprint(institution_checkpoint_state(s.checkpoint)) if s.checkpoint.exists() else None for h, s in sites.items()},
        "cursors": cursors,
    }


def train_alone(root: Path, data_dir: Path, assignment: Assignment, backbone: dict, model=MODEL_CONFIG) -> tuple[str, BackboneUpdate, Summary]:
    """One attempt trained alone in process from a fresh private state and `backbone`, with preset
    `model`: the fingerprint of the owner's resulting private state, the provider's update and the summary."""
    site = Site(assignment.owner_id, root / assignment.contribution_id.replace("/", "_"), data_dir)
    institution = load_institution(site, SETTINGS, assignment.learning_rate, model)
    peer = ComputePeer(model, SETTINGS.optimizer_at(assignment.learning_rate))
    peer.load_backbone(backbone, assignment.base_version)
    noise = GaussianActivationNoise(SETTINGS.noise_std, derive_seed(SETTINGS.noise_seed, assignment.owner_id, assignment.round_number))
    summary = train_batches(institution, peer, owner_batches(site, SETTINGS, assignment.as_turn(30.0), institution), perturb=noise)
    return fingerprint(institution_state(institution)), peer.backbone_update(), summary


def isolated_attempt(root: Path, data_dir: Path, assignment: Assignment, backbone: dict, model=MODEL_CONFIG) -> tuple[str, str]:
    """`train_alone`'s fingerprints of the owner's private state and of the provider's updated Backbone."""
    private, update, _ = train_alone(root, data_dir, assignment, backbone, model)
    return private, fingerprint(update.state_dict)


class FakeClock:
    """A controllable clock for the slot ledger: time moves only when a test advances it."""

    def __init__(self, now: float = 100.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds
