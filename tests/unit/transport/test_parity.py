"""T3.5 parity: one owner/provider turn over mutual-TLS loopback gRPC equals in-process `train_batches`.

The turn, the fingerprints and the reference are in `turn_harness`. The reference is
`split_learning.training.train_batches`, untouched.
"""

from concurrent import futures

import grpc
import pytest
from turn_harness import (
    COMPONENTS,
    OWNER,
    PROVIDER,
    assert_parity,
    components,
    first_divergence,
    fresh_state,
    reference_turn,
    transport_turn,
)

from coordinator.engine.handlers import Site
from coordinator.transport import split_step_pb2_grpc as pb_grpc
from coordinator.transport.server import SplitStepPeer, SplitStepService
from coordinator.transport.tls import SiteTLS


@pytest.fixture
def site(tmp_path, provisioned_data_dir) -> Site:
    return Site(OWNER, tmp_path / "owner", provisioned_data_dir)


@pytest.fixture(scope="module")
def certs(tmp_path_factory, make_certs):
    return make_certs(tmp_path_factory.mktemp("certs"), "--site", OWNER, "--site", PROVIDER)


@pytest.fixture
def reference(site):
    return reference_turn(site)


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


def lossy_server(services: list[LossyService], lost_sequence: int):
    def serve(provider: SplitStepPeer, tls: SiteTLS):
        services.append(LossyService(provider, lost_sequence))
        server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
        pb_grpc.add_SplitStepServicer_to_server(services[-1], server)
        port = server.add_secure_port("127.0.0.1:0", tls.server_credentials())
        server.start()
        return server, port

    return serve


def test_both_paths_start_from_equal_state():
    first, second = fresh_state(), fresh_state()
    assert components(*first[:2]) == components(*second[:2])
    assert first[0] is not second[0] and first[1].backbone is not second[1].backbone


def test_a_turn_over_mtls_loopback_equals_train_batches(site, certs, reference):
    run = transport_turn(site, certs)

    assert run.started == reference.snapshots[0]  # equal starting fingerprints, built independently
    assert_parity(reference, run)
    assert all(run.snapshots[0][name] != run.snapshots[-1][name] for name in COMPONENTS)  # training moved all


def test_a_lost_backward_reply_mid_turn_still_ends_in_the_reference_state(site, certs, reference):
    services: list[LossyService] = []
    run = transport_turn(site, certs, serve=lossy_server(services, lost_sequence=2))

    assert services[0].backwards == [(0, 1), (1, 1), (2, 1), (2, 2), (3, 1), (4, 1)]  # resent once, by the client
    assert_parity(reference, run)  # includes: the replayed gradient was applied once


def test_the_divergence_report_names_the_batch_and_component(reference):
    snapshots = reference.snapshots
    changed = [dict(state) for state in snapshots]
    for state in changed[3:]:
        state["backbone_optimizer"] = "different"
    assert first_divergence(snapshots, changed) == "state before batch 3 (after 3 trained) differs in ['backbone_optimizer']"
    assert first_divergence(snapshots, snapshots) is None
