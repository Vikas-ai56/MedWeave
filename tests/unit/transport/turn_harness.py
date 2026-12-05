"""One owner/provider turn, run in process (`train_batches`) or over mutual-TLS loopback gRPC.

Shared by the T3.5 parity and T3.6 fault tests. Both paths build their state independently with equal
starting fingerprints, read the same owner batches and cursor under batch-v2 (augmentation, per-position
dropout) and use separately constructed noise generators with the same seed. State is fingerprinted
before every batch and after the last, so a mismatch names the first divergent batch and component.
"""

from collections.abc import Callable
from dataclasses import dataclass, field

import grpc

from coordinator.engine.fingerprint import (
    compute_peer_state,
    fingerprint,
    institution_state,
)
from coordinator.engine.handlers import Site, owner_batches
from coordinator.engine.manifest import Assignment
from coordinator.engine.randomness import BATCH_V2
from coordinator.engine.turn import MODEL_CONFIG, RunSettings
from coordinator.transport.client import RetryPolicy, SplitStepClient, StepFailed
from coordinator.transport.faults import FaultInjector
from coordinator.transport.owner import run_owner_attempt
from coordinator.transport.server import SplitStepPeer, StepSchema, start_server
from coordinator.transport.tls import SiteTLS
from privacy import GaussianActivationNoise, derive_seed
from split_learning.backbone import build_backbone
from split_learning.compute_peer import BackboneUpdate, ComputePeer
from split_learning.institution import Institution
from split_learning.training import Summary, train_batches

OWNER, PROVIDER = "inst-1", "inst-2"
SETTINGS = RunSettings("adamw", 1e-4, 0, 4, True, 0.2, 0.15, 0, randomness=BATCH_V2)
# The shared data gives each owner 10 samples, two full batches of 4 per epoch: cursor 3 with 5 batches
# covers positions 3-7, across epochs 1, 2 and 3.
ASSIGNMENT = Assignment(
    run_id="run-1", manifest_id="manifest-a", task_id=f"r1-{OWNER}", attempt=1, round_number=1,
    owner_id=OWNER, provider_id=PROVIDER, base_version="3", lease_epoch=0, work_budget=5,
    sampler_cursor=3, learning_rate=1e-3,
)  # fmt: skip
SCHEMA = StepSchema(SETTINGS.batch_size, MODEL_CONFIG.head_output_shape, MODEL_CONFIG.backbone_output_shape)
POLICY = RetryPolicy(max_sends=3, step_deadline=30.0, rpc_timeout=10.0, initial_backoff=0.01, max_backoff=0.05)
COMPONENTS = ("head", "tail", "head_optimizer", "tail_optimizer", "backbone", "backbone_optimizer")

Snapshot = dict[str, str]
Serve = Callable[[SplitStepPeer, SiteTLS], tuple[grpc.Server, int]]


def fresh_state() -> tuple[Institution, ComputePeer, GaussianActivationNoise]:
    """An owner, a provider and a noise generator built from scratch, as each side would at turn start."""
    base = build_backbone(MODEL_CONFIG).state_dict()
    institution = Institution(OWNER, MODEL_CONFIG, SETTINGS.optimizer_at(ASSIGNMENT.learning_rate))
    peer = ComputePeer(MODEL_CONFIG, SETTINGS.optimizer_at(ASSIGNMENT.learning_rate))
    peer.load_backbone(base, ASSIGNMENT.base_version)
    noise = GaussianActivationNoise(SETTINGS.noise_std, derive_seed(SETTINGS.noise_seed, OWNER, ASSIGNMENT.round_number))
    return institution, peer, noise


def components(institution: Institution, peer: ComputePeer) -> Snapshot:
    owner, provider = institution_state(institution), compute_peer_state(peer)
    state = {name: owner[name] for name in COMPONENTS[:4]}
    state |= {"backbone": provider["backbone"], "backbone_optimizer": provider["backbone_optimizer"]}
    return {name: fingerprint(value) for name, value in state.items()}


def snapshotting(batches, institution: Institution, peer: ComputePeer, snapshots: list[Snapshot]):
    """Yield the batches, fingerprinting both sides before each one and after the last."""
    for batch in batches:
        snapshots.append(components(institution, peer))
        yield batch
    snapshots.append(components(institution, peer))


def first_divergence(expected: list[Snapshot], actual: list[Snapshot]) -> str | None:
    for index, (want, got) in enumerate(zip(expected, actual)):
        differing = [name for name in COMPONENTS if want[name] != got[name]]
        if differing:
            return f"state before batch {index} (after {index} trained) differs in {differing}"
    if len(expected) != len(actual):
        return f"{len(actual)} snapshots, expected {len(expected)}"
    return None


@dataclass(frozen=True)
class Reference:
    summary: Summary
    update: BackboneUpdate
    snapshots: list[Snapshot]


def reference_turn(site: Site) -> Reference:
    institution, peer, noise = fresh_state()
    snapshots: list[Snapshot] = []
    batches = owner_batches(site, SETTINGS, ASSIGNMENT.as_turn(timeout=10.0), institution)
    summary = train_batches(institution, peer, snapshotting(batches, institution, peer, snapshots), perturb=noise)
    return Reference(summary, peer.backbone_update(), snapshots)


@dataclass
class TurnRun:
    started: Snapshot
    snapshots: list[Snapshot] = field(default_factory=list)
    executed: list[tuple[str, int]] = field(default_factory=list)  # (kind, sequence) the provider computed
    head_backwards: list[int] = field(default_factory=list)  # sequences whose gradient the owner applied
    summary: Summary | None = None
    update: BackboneUpdate | None = None
    failure: StepFailed | None = None
    completed: int = 0  # provider frontier: steps run


def tls_server(faults: grpc.ServerInterceptor | None = None) -> Serve:
    return lambda provider, tls: start_server(provider, tls=tls, faults=faults)


def transport_turn(
    site: Site,
    certs,
    serve: Serve | None = None,
    policy: RetryPolicy = POLICY,
    faults: FaultInjector | None = None,
    observer: Callable[[str, int], None] | None = None,
) -> TurnRun:
    """Run the turn through `SplitStepClient.connect_tls` and a site-bound `SplitStepPeer`.

    `faults` is installed with `start_server(..., faults=)` and drained before the server stops;
    `observer(kind, sequence)` is called each time the provider actually computes a step.
    """
    institution, peer, noise = fresh_state()
    run = TurnRun(components(institution, peer))
    for name in ("forward", "backward"):
        step = getattr(peer, name)

        def recorded(batch_id, tensor, version, _name=name, _step=step):
            result = _step(batch_id, tensor, version)
            sequence = int(batch_id.rsplit("/", 1)[1])
            run.executed.append((_name, sequence))
            if observer is not None:
                observer(_name, sequence)
            return result

        setattr(peer, name, recorded)
    head_backward = institution.head_backward

    def counted_head_backward(batch_id, gradient):
        run.head_backwards.append(int(batch_id.rsplit("/", 1)[1]))
        return head_backward(batch_id, gradient)

    institution.head_backward = counted_head_backward

    provider = SplitStepPeer(site_id=PROVIDER)
    provider.open_attempt(ASSIGNMENT, peer, SCHEMA)
    server, port = (serve or tls_server(faults))(provider, SiteTLS.from_dir(certs, PROVIDER))
    owner_tls = SiteTLS.from_dir(certs, OWNER)
    try:
        with SplitStepClient.connect_tls(f"127.0.0.1:{port}", PROVIDER, owner_tls, policy=policy, jitter=lambda cap: 0.0) as client:
            batches = owner_batches(site, SETTINGS, ASSIGNMENT.as_turn(timeout=10.0), institution)
            try:
                run.summary = run_owner_attempt(
                    institution, snapshotting(batches, institution, peer, run.snapshots), client.attempt(ASSIGNMENT), noise
                )
            except StepFailed as failure:
                run.failure = failure
        run.completed = provider.frontier().completed
        if run.failure is None:
            run.update = provider.backbone_update()
    finally:
        if faults is not None:
            faults.drain()
        server.stop(None)
    return run


def assert_parity(reference: Reference, run: TurnRun) -> None:
    """Exact equality with the in-process reference: every snapshot, the update and the summary."""
    divergence = first_divergence(reference.snapshots, run.snapshots)
    assert divergence is None, divergence
    assert run.snapshots[-1] == reference.snapshots[-1]  # exact: same machine, FP32
    assert run.summary == reference.summary  # loss, accuracy, batches, samples, bit for bit
    assert (run.summary.num_batches, run.summary.num_samples) == (5, 20)
    assert (run.update.base_version, run.update.num_batches) == (reference.update.base_version, reference.update.num_batches) == ("3", 5)
    assert fingerprint(run.update.state_dict) == fingerprint(reference.update.state_dict)
    assert run.executed == [(kind, sequence) for sequence in range(5) for kind in ("forward", "backward")]
    assert run.head_backwards == [0, 1, 2, 3, 4]
