"""T3.5 parity: one owner/provider turn over mutual-TLS loopback gRPC equals in-process `train_batches`.

Both paths use independently built state with equal starting fingerprints, the same owner batches and
cursor under batch-v2 (augmentation, per-position dropout), and separately constructed activation-noise
generators with the same seed. The reference is `split_learning.training.train_batches`, untouched.

State is fingerprinted after every batch on both sides, so a mismatch names the first divergent batch
and component instead of only failing at the end.
"""

from concurrent import futures

import grpc
import pytest

from coordinator.engine.fingerprint import (
    compute_peer_state,
    fingerprint,
    institution_state,
)
from coordinator.engine.handlers import Site, owner_batches
from coordinator.engine.manifest import Assignment
from coordinator.engine.randomness import BATCH_V2
from coordinator.engine.turn import MODEL_CONFIG, RunSettings
from coordinator.transport import split_step_pb2_grpc as pb_grpc
from coordinator.transport.client import RetryPolicy, SplitStepClient
from coordinator.transport.owner import run_owner_attempt
from coordinator.transport.server import (
    SplitStepPeer,
    SplitStepService,
    StepSchema,
    start_server,
)
from coordinator.transport.tls import SiteTLS
from privacy import GaussianActivationNoise, derive_seed
from split_learning.backbone import build_backbone
from split_learning.compute_peer import ComputePeer
from split_learning.institution import Institution
from split_learning.training import train_batches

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


def fresh_state() -> tuple[Institution, ComputePeer, GaussianActivationNoise]:
    """An owner, a provider and a noise generator built from scratch, as each side would at turn start."""
    base = build_backbone(MODEL_CONFIG).state_dict()
    institution = Institution(OWNER, MODEL_CONFIG, SETTINGS.optimizer_at(ASSIGNMENT.learning_rate))
    peer = ComputePeer(MODEL_CONFIG, SETTINGS.optimizer_at(ASSIGNMENT.learning_rate))
    peer.load_backbone(base, ASSIGNMENT.base_version)
    noise = GaussianActivationNoise(SETTINGS.noise_std, derive_seed(SETTINGS.noise_seed, OWNER, ASSIGNMENT.round_number))
    return institution, peer, noise


def components(institution: Institution, peer: ComputePeer) -> dict[str, str]:
    owner, provider = institution_state(institution), compute_peer_state(peer)
    state = {name: owner[name] for name in COMPONENTS[:4]}
    state |= {"backbone": provider["backbone"], "backbone_optimizer": provider["backbone_optimizer"]}
    return {name: fingerprint(value) for name, value in state.items()}


def snapshotting(batches, institution: Institution, peer: ComputePeer, snapshots: list[dict[str, str]]):
    """Yield the batches, fingerprinting both sides before each one and after the last."""
    for batch in batches:
        snapshots.append(components(institution, peer))
        yield batch
    snapshots.append(components(institution, peer))


def first_divergence(expected: list[dict[str, str]], actual: list[dict[str, str]]) -> str | None:
    for index, (want, got) in enumerate(zip(expected, actual, strict=True)):
        differing = [name for name in COMPONENTS if want[name] != got[name]]
        if differing:
            return f"state before batch {index} (after {index} trained) differs in {differing}"
    return None


@pytest.fixture
def site(tmp_path, provisioned_data_dir) -> Site:
    return Site(OWNER, tmp_path / "owner", provisioned_data_dir)


@pytest.fixture(scope="module")
def certs(tmp_path_factory, make_certs):
    return make_certs(tmp_path_factory.mktemp("certs"), "--site", OWNER, "--site", PROVIDER)


@pytest.fixture
def reference(site):
    institution, peer, noise = fresh_state()
    turn = ASSIGNMENT.as_turn(timeout=10.0)
    snapshots: list[dict[str, str]] = []
    batches = snapshotting(owner_batches(site, SETTINGS, turn, institution), institution, peer, snapshots)
    summary = train_batches(institution, peer, batches, perturb=noise)
    return summary, peer.backbone_update(), snapshots


class LossyService(SplitStepService):
    """The production servicer, losing the reply of one Backward after the provider has run it."""

    def __init__(self, provider: SplitStepPeer, lost_sequence: int) -> None:
        super().__init__(provider)
        self.lost_sequence = lost_sequence
        self.backwards: list[tuple[int, int]] = []  # (sequence, delivery) of every Backward received

    def Backward(self, request, context):
        self.backwards.append((request.sequence, request.delivery))
        reply = super().Backward(request, context)  # the optimizer step has been applied (or replayed)
        if (request.sequence, request.delivery) == (self.lost_sequence, 1):
            context.abort(grpc.StatusCode.UNAVAILABLE, "reply lost after the optimizer step")
        return reply


def transport_turn(site: Site, certs, lost_sequence: int | None = None):
    institution, peer, noise = fresh_state()
    started = components(institution, peer)
    provider = SplitStepPeer(site_id=PROVIDER)
    provider.open_attempt(ASSIGNMENT, peer, SCHEMA)
    provider_tls, owner_tls = SiteTLS.from_dir(certs, PROVIDER), SiteTLS.from_dir(certs, OWNER)
    if lost_sequence is None:
        service, (server, port) = None, start_server(provider, tls=provider_tls)
    else:
        service = LossyService(provider, lost_sequence)
        server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
        pb_grpc.add_SplitStepServicer_to_server(service, server)
        port = server.add_secure_port("127.0.0.1:0", provider_tls.server_credentials())
        server.start()

    head_backwards: list[int] = []
    head_backward = institution.head_backward

    def counted_head_backward(batch_id, gradient):
        head_backwards.append(int(batch_id.rsplit("/", 1)[1]))
        return head_backward(batch_id, gradient)

    institution.head_backward = counted_head_backward
    snapshots: list[dict[str, str]] = []
    try:
        with SplitStepClient.connect_tls(f"127.0.0.1:{port}", PROVIDER, owner_tls, policy=POLICY, jitter=lambda cap: 0.0) as client:
            batches = owner_batches(site, SETTINGS, ASSIGNMENT.as_turn(timeout=10.0), institution)
            summary = run_owner_attempt(
                institution, snapshotting(batches, institution, peer, snapshots), client.attempt(ASSIGNMENT), noise
            )
        update = provider.backbone_update()
    finally:
        server.stop(None)
    return started, summary, update, snapshots, head_backwards, service


def assert_parity(reference, summary, update, snapshots) -> None:
    expected_summary, expected_update, expected_snapshots = reference
    assert first_divergence(expected_snapshots, snapshots) is None, first_divergence(expected_snapshots, snapshots)
    assert snapshots[-1] == expected_snapshots[-1]  # exact: same machine, FP32
    assert summary == expected_summary  # loss, accuracy, batches, samples, bit for bit
    assert (summary.num_batches, summary.num_samples) == (5, 20)
    assert (update.base_version, update.num_batches) == (expected_update.base_version, expected_update.num_batches) == ("3", 5)
    assert fingerprint(update.state_dict) == fingerprint(expected_update.state_dict)


def test_both_paths_start_from_equal_state():
    first, second = fresh_state(), fresh_state()
    assert components(*first[:2]) == components(*second[:2])
    assert first[0] is not second[0] and first[1].backbone is not second[1].backbone


def test_a_turn_over_mtls_loopback_equals_train_batches(site, certs, reference):
    started, summary, update, snapshots, head_backwards, _ = transport_turn(site, certs)

    assert started == reference[2][0]  # equal starting fingerprints, built independently
    assert_parity(reference, summary, update, snapshots)
    assert head_backwards == [0, 1, 2, 3, 4]
    assert snapshots[0] != snapshots[-1]  # training moved every component
    assert all(snapshots[0][name] != snapshots[-1][name] for name in COMPONENTS)


def test_a_lost_backward_reply_mid_turn_still_ends_in_the_reference_state(site, certs, reference):
    _, summary, update, snapshots, head_backwards, service = transport_turn(site, certs, lost_sequence=2)

    assert service.backwards == [(0, 1), (1, 1), (2, 1), (2, 2), (3, 1), (4, 1)]  # resent once, by the client
    assert head_backwards == [0, 1, 2, 3, 4]  # the replayed gradient was applied once
    assert_parity(reference, summary, update, snapshots)


def test_the_divergence_report_names_the_batch_and_component(reference):
    snapshots = reference[2]
    changed = [dict(state) for state in snapshots]
    for state in changed[3:]:
        state["backbone_optimizer"] = "different"
    assert first_divergence(snapshots, changed) == "state before batch 3 (after 3 trained) differs in ['backbone_optimizer']"
    assert first_divergence(snapshots, snapshots) is None
