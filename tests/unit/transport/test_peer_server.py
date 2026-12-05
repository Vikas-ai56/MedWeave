"""T3.2 peer server: checks before torch, retry equality, step order, eviction and restart.

Most tests run twice: calling `SplitStepPeer.handle` directly, and through the generated stub
against a real local gRPC server.
"""

import threading
import time
from dataclasses import replace

import grpc
import pytest
import torch

from coordinator.engine.fingerprint import compute_peer_state, fingerprint
from coordinator.engine.manifest import Assignment, RunManifest, TensorSpec
from coordinator.engine.turn import MODEL_CONFIG, RunSettings
from coordinator.transport import server as server_module
from coordinator.transport import split_step_pb2 as pb
from coordinator.transport import split_step_pb2_grpc as pb_grpc
from coordinator.transport.contract import resend, step_request
from coordinator.transport.server import (
    Frontier,
    SplitStepPeer,
    StepRejected,
    StepSchema,
    start_server,
)
from split_learning.backbone import build_backbone
from split_learning.compute_peer import ComputePeer

BATCH = 4
HEAD, BACKBONE = MODEL_CONFIG.head_output_shape, MODEL_CONFIG.backbone_output_shape
SETTINGS = RunSettings("adamw", 1e-4, 0, BATCH, True, 0.2, 0.15, 0)
SCHEMA = StepSchema(BATCH, HEAD, BACKBONE, max_payload_bytes=200_000)  # a step payload is 100,352 bytes
BASE = {name: tensor.clone() for name, tensor in build_backbone(MODEL_CONFIG).state_dict().items()}
Code = grpc.StatusCode


def loaded_peer() -> ComputePeer:
    peer = ComputePeer(MODEL_CONFIG, SETTINGS.optimizer_at(1e-3))
    peer.load_backbone(BASE, "3")
    return peer


def head_output(seed: int) -> torch.Tensor:
    return torch.randn(BATCH, *HEAD, generator=torch.Generator().manual_seed(seed))


def backbone_gradient(seed: int) -> torch.Tensor:
    return torch.randn(BATCH, *BACKBONE, generator=torch.Generator().manual_seed(1000 + seed))


def state_of(peer: ComputePeer) -> str:
    return fingerprint(compute_peer_state(peer))


class Rejected(Exception):
    def __init__(self, code: grpc.StatusCode) -> None:
        super().__init__(code)
        self.code = code


class Direct:
    def __init__(self, provider: SplitStepPeer) -> None:
        self._provider = provider

    def forward(self, request: pb.StepRequest) -> pb.StepReply:
        return self._call(request, pb.FORWARD)

    def backward(self, request: pb.StepRequest) -> pb.StepReply:
        return self._call(request, pb.BACKWARD)

    def _call(self, request: pb.StepRequest, method: int) -> pb.StepReply:
        try:
            return self._provider.handle(request, method)
        except StepRejected as rejection:
            raise Rejected(rejection.code) from rejection


class Remote:
    def __init__(self, stub: pb_grpc.SplitStepStub) -> None:
        self._stub = stub

    def forward(self, request: pb.StepRequest) -> pb.StepReply:
        return self._call(self._stub.Forward, request)

    def backward(self, request: pb.StepRequest) -> pb.StepReply:
        return self._call(self._stub.Backward, request)

    @staticmethod
    def _call(method, request: pb.StepRequest) -> pb.StepReply:
        try:
            return method(request, timeout=30)
        except grpc.RpcError as error:
            raise Rejected(error.code()) from error


def status(call, *args) -> grpc.StatusCode:
    with pytest.raises(Rejected) as caught:
        call(*args)
    return caught.value.code


@pytest.fixture
def assignment() -> Assignment:
    return Assignment(
        run_id="run-1", manifest_id="manifest-a", task_id="r1-inst-1", attempt=1, round_number=1,
        owner_id="inst-1", provider_id="inst-2", base_version="3", lease_epoch=0, work_budget=3,
        sampler_cursor=0, learning_rate=1e-3,
    )  # fmt: skip


@pytest.fixture
def peer() -> ComputePeer:
    return loaded_peer()


@pytest.fixture
def provider(assignment, peer) -> SplitStepPeer:
    provider = SplitStepPeer()
    provider.open_attempt(assignment, peer, SCHEMA)
    return provider


@pytest.fixture(params=["direct", "grpc"])
def client(request, provider):
    if request.param == "direct":
        yield Direct(provider)
        return
    server, port = start_server(provider)
    channel = grpc.insecure_channel(f"127.0.0.1:{port}")
    try:
        yield Remote(pb_grpc.SplitStepStub(channel))
    finally:
        channel.close()
        server.stop(None)


@pytest.fixture
def compute_calls(peer) -> list[str]:
    """Names of the ComputePeer steps that actually ran."""
    calls: list[str] = []
    for name in ("forward", "backward"):
        original = getattr(peer, name)

        def counted(*args, _name=name, _original=original):
            calls.append(_name)
            return _original(*args)

        setattr(peer, name, counted)
    return calls


@pytest.fixture
def decoded(monkeypatch) -> list[int]:
    """Counts payloads turned into torch tensors."""
    calls: list[int] = []
    real = server_module.decode_tensor

    def spy(message):
        calls.append(1)
        return real(message)

    monkeypatch.setattr(server_module, "decode_tensor", spy)
    return calls


def test_a_lost_backward_reply_is_replayed_without_a_second_optimizer_step(client, peer, assignment, compute_calls):
    activations, gradient = head_output(0), backbone_gradient(0)
    client.forward(step_request(assignment, 0, pb.FORWARD, activations))
    backward = step_request(assignment, 0, pb.BACKWARD, gradient)
    lost = client.backward(backward)  # the peer has stepped its optimizer; the owner never sees this reply
    stepped_once = state_of(peer)

    retry = client.backward(resend(backward))

    assert retry.SerializeToString() == lost.SerializeToString()
    assert compute_calls == ["forward", "backward"]
    reference = loaded_peer()
    reference.forward("reference-0", activations, "3")
    reference.backward("reference-0", gradient, "3")
    assert state_of(peer) == stepped_once == state_of(reference)
    reference.forward("reference-1", activations, "3")
    reference.backward("reference-1", gradient, "3")
    assert state_of(reference) != stepped_once  # a second Backward would have shown


def test_simultaneous_copies_reach_the_compute_step_once(client, peer, assignment, compute_calls):
    counted = peer.forward

    def slow_forward(*args):
        time.sleep(0.05)  # keep the first copy inside the compute step while the others arrive
        return counted(*args)

    peer.forward = slow_forward
    first = step_request(assignment, 0, pb.FORWARD, head_output(0))
    copies = [first]
    while len(copies) < 4:
        copies.append(resend(copies[-1]))
    replies: list[bytes] = [b""] * len(copies)
    barrier = threading.Barrier(len(copies))

    def send(index: int) -> None:
        barrier.wait()
        replies[index] = client.forward(copies[index]).SerializeToString()

    threads = [threading.Thread(target=send, args=(index,)) for index in range(len(copies))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)

    assert compute_calls == ["forward"]
    assert len(set(replies)) == 1 and replies[0]


def test_different_content_under_one_key_is_refused_and_the_original_still_replays(client, assignment):
    first = step_request(assignment, 0, pb.FORWARD, head_output(0))
    original = client.forward(first)
    conflicting = step_request(assignment, 0, pb.FORWARD, head_output(1))
    conflicting.delivery = 2

    assert status(lambda: client.forward(conflicting)) == Code.ALREADY_EXISTS
    assert client.forward(resend(first)).SerializeToString() == original.SerializeToString()


def test_steps_out_of_order_are_refused_before_any_compute(client, provider, assignment, compute_calls):
    assert status(lambda: client.backward(step_request(assignment, 0, pb.BACKWARD, backbone_gradient(0)))) == (
        Code.FAILED_PRECONDITION  # Backward before its Forward
    )
    assert status(lambda: client.forward(step_request(assignment, 1, pb.FORWARD, head_output(1)))) == Code.FAILED_PRECONDITION
    client.forward(step_request(assignment, 0, pb.FORWARD, head_output(0)))
    assert status(lambda: client.forward(step_request(assignment, 1, pb.FORWARD, head_output(1)))) == (
        Code.FAILED_PRECONDITION  # Forward 1 while Backward 0 is still owed
    )
    assert compute_calls == ["forward"]
    assert provider.frontier() == Frontier(completed=1, acknowledged=0, cached=(0,))


def test_stale_and_unknown_attempts_are_refused(client, provider, assignment):
    forward = step_request(assignment, 0, pb.FORWARD, head_output(0))
    client.forward(forward)
    reassigned = replace(assignment, attempt=2)
    provider.open_attempt(reassigned, loaded_peer(), SCHEMA)

    assert status(lambda: client.forward(resend(forward))) == Code.FAILED_PRECONDITION  # even its completed step
    other_task = step_request(replace(reassigned, task_id="r1-inst-4"), 0, pb.FORWARD, head_output(0))
    assert status(lambda: client.forward(other_task)) == Code.FAILED_PRECONDITION
    other_base = step_request(replace(reassigned, base_version="4"), 0, pb.FORWARD, head_output(0))
    assert status(lambda: client.forward(other_base)) == Code.FAILED_PRECONDITION
    client.forward(step_request(reassigned, 0, pb.FORWARD, head_output(0)))  # the new attempt starts at batch 0
    with pytest.raises(ValueError, match="already served"):
        provider.open_attempt(assignment, loaded_peer(), SCHEMA)


def test_a_delayed_copy_never_runs_again_after_its_reply_is_evicted(client, provider, peer, assignment, compute_calls):
    requests = []
    for sequence in range(2):
        requests.append(step_request(assignment, sequence, pb.FORWARD, head_output(sequence)))
        client.forward(requests[-1])
        requests.append(step_request(assignment, sequence, pb.BACKWARD, backbone_gradient(sequence)))
        newest = client.backward(requests[-1])
    assert provider.frontier() == Frontier(completed=4, acknowledged=3, cached=(2, 3))
    before = state_of(peer)

    for evicted in requests[:2]:  # F0 and B0: completed, acknowledged and no longer cached
        call = client.forward if evicted.kind == pb.FORWARD else client.backward
        assert status(call, resend(evicted)) == Code.FAILED_PRECONDITION
    conflicting = step_request(assignment, 0, pb.FORWARD, head_output(7))
    assert status(lambda: client.forward(conflicting)) == Code.ALREADY_EXISTS  # signatures outlive replies
    assert client.backward(resend(requests[3])).SerializeToString() == newest.SerializeToString()

    assert compute_calls == ["forward", "backward"] * 2
    assert state_of(peer) == before


def test_the_smallest_cache_still_keeps_the_unacknowledged_reply(assignment):
    provider = SplitStepPeer()
    provider.open_attempt(assignment, loaded_peer(), SCHEMA, cache_size=1)
    provider.handle(step_request(assignment, 0, pb.FORWARD, head_output(0)), pb.FORWARD)
    backward = step_request(assignment, 0, pb.BACKWARD, backbone_gradient(0))
    lost = provider.handle(backward, pb.BACKWARD)
    assert provider.frontier() == Frontier(completed=2, acknowledged=1, cached=(1,))
    assert provider.handle(resend(backward), pb.BACKWARD) == lost


def malformed(change):
    def apply(request: pb.StepRequest) -> pb.StepRequest:
        copy = resend(request)
        change(copy)
        return copy

    return apply


def set_field(path: str, value):
    def change(request: pb.StepRequest) -> None:
        *parents, name = path.split(".")
        target = request
        for parent in parents:
            target = getattr(target, parent)
        setattr(target, name, value)

    return change


def flip_first_byte(request: pb.StepRequest) -> None:
    request.tensor.data = bytes([request.tensor.data[0] ^ 1]) + request.tensor.data[1:]


MALFORMED = {
    "kind differs from method": (lambda request: None, pb.BACKWARD, Code.INVALID_ARGUMENT),
    "no attempt": (lambda request: request.ClearField("attempt"), pb.FORWARD, Code.INVALID_ARGUMENT),
    "no sequence": (lambda request: request.ClearField("sequence"), pb.FORWARD, Code.INVALID_ARGUMENT),
    "delivery 0": (set_field("delivery", 0), pb.FORWARD, Code.INVALID_ARGUMENT),
    "sequence beyond budget": (set_field("sequence", 3), pb.FORWARD, Code.INVALID_ARGUMENT),
    "stale attempt": (set_field("attempt.attempt", 2), pb.FORWARD, Code.FAILED_PRECONDITION),
    "other base version": (set_field("attempt.base_version", "4"), pb.FORWARD, Code.FAILED_PRECONDITION),
    "unknown dtype": (set_field("tensor.dtype", pb.DTYPE_UNSPECIFIED), pb.FORWARD, Code.INVALID_ARGUMENT),
    "unknown codec": (set_field("tensor.codec", pb.CODEC_UNSPECIFIED), pb.FORWARD, Code.INVALID_ARGUMENT),
    "shape off the manifest": (
        lambda request: request.tensor.shape.__setitem__(slice(None), [BATCH, HEAD[0], HEAD[1] * HEAD[2]]),
        pb.FORWARD,
        Code.INVALID_ARGUMENT,
    ),
    "payload over the limit": (
        lambda request: setattr(request.tensor, "data", request.tensor.data + bytes(150_000)),
        pb.FORWARD,
        Code.INVALID_ARGUMENT,
    ),
    "payload short": (lambda request: setattr(request.tensor, "data", request.tensor.data[:-4]), pb.FORWARD, Code.INVALID_ARGUMENT),
    "payload corrupted": (flip_first_byte, pb.FORWARD, Code.INVALID_ARGUMENT),
    "digest of other bytes": (set_field("tensor.data_sha256", bytes(32)), pb.FORWARD, Code.INVALID_ARGUMENT),
}


@pytest.mark.parametrize("cached", [False, True], ids=["first-send", "after-success"])
@pytest.mark.parametrize("case", MALFORMED, ids=list(MALFORMED))
def test_malformed_requests_are_refused_before_torch_even_when_a_reply_is_cached(
    client, assignment, compute_calls, decoded, case, cached
):
    change, method, expected = MALFORMED[case]
    forward = step_request(assignment, 0, pb.FORWARD, head_output(0))
    if cached:
        client.forward(forward)
    ran, built = len(compute_calls), len(decoded)

    call = client.forward if method == pb.FORWARD else client.backward
    assert status(lambda: call(malformed(change)(forward))) == expected
    assert (len(compute_calls), len(decoded)) == (ran, built)


def test_a_failed_compute_step_ends_the_attempt(client, peer, assignment):
    client.forward(step_request(assignment, 0, pb.FORWARD, head_output(0)))

    def broken(*args):
        raise RuntimeError("out of memory")

    peer.backward = broken
    backward = step_request(assignment, 0, pb.BACKWARD, backbone_gradient(0))
    assert status(lambda: client.backward(backward)) == Code.INTERNAL
    assert status(lambda: client.backward(resend(backward))) == Code.FAILED_PRECONDITION


def test_a_whole_attempt_matches_the_in_process_peer(client, provider, peer, assignment):
    reference = loaded_peer()
    for sequence in range(assignment.work_budget):
        with pytest.raises(ValueError, match="steps have run"):
            provider.backbone_update()
        reply = client.forward(step_request(assignment, sequence, pb.FORWARD, head_output(sequence)))
        expected = reference.forward(f"reference-{sequence}", head_output(sequence), "3")
        assert torch.equal(server_module.decode_tensor(reply.tensor), expected.detach())
        reply = client.backward(step_request(assignment, sequence, pb.BACKWARD, backbone_gradient(sequence)))
        assert torch.equal(server_module.decode_tensor(reply.tensor), reference.backward(f"reference-{sequence}", backbone_gradient(sequence), "3"))

    assert provider.frontier().completed == 2 * assignment.work_budget
    update = provider.backbone_update()
    assert (update.base_version, update.num_batches) == ("3", 3)
    assert state_of(peer) == state_of(reference)


def test_after_a_restart_no_step_of_the_old_attempt_runs_again(assignment):
    provider = SplitStepPeer()
    provider.open_attempt(assignment, loaded_peer(), SCHEMA)
    server, port = start_server(provider)
    forward = step_request(assignment, 0, pb.FORWARD, head_output(0))
    with grpc.insecure_channel(f"127.0.0.1:{port}") as channel:
        pb_grpc.SplitStepStub(channel).Forward(forward, timeout=30)
    server.stop(None)

    server, port = start_server(SplitStepPeer())  # a restarted provider holds nothing
    try:
        with grpc.insecure_channel(f"127.0.0.1:{port}") as channel, pytest.raises(grpc.RpcError) as caught:
            pb_grpc.SplitStepStub(channel).Forward(resend(forward), timeout=30)
        assert caught.value.code() == Code.FAILED_PRECONDITION
        assert "no attempt is open" in caught.value.details()
    finally:
        server.stop(None)


def test_the_schema_comes_from_the_manifest():
    manifest = RunManifest(
        "run-1", "path_cnn_v1-group", "1", "data", "seed-0", (),
        TensorSpec("head_output", HEAD, "torch.float32"), TensorSpec("backbone_output", BACKBONE, "torch.float32"),
        1, "institution-checkpoint-v1", "backbone", "sequential", ("inst-1", "inst-2"), SETTINGS, 0,
    )  # fmt: skip
    schema = StepSchema.from_manifest(manifest)
    assert schema.request_shape(pb.FORWARD) == (BATCH, *HEAD)
    assert schema.request_shape(pb.BACKWARD) == (BATCH, *BACKBONE)
    with pytest.raises(ValueError, match="float32"):
        StepSchema.from_manifest(replace(manifest, head_boundary=TensorSpec("head_output", HEAD, "torch.float16")))
    with pytest.raises(ValueError, match="exceeds"):
        StepSchema.from_manifest(manifest, max_payload_bytes=1024)
