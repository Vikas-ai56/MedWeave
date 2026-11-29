"""T3.3 owner client: one channel per provider, bounded resends of one built request."""

import time
from concurrent import futures
from dataclasses import replace

import grpc
import pytest
import torch

from coordinator.engine.fingerprint import compute_peer_state, fingerprint
from coordinator.engine.manifest import Assignment
from coordinator.engine.turn import MODEL_CONFIG, RunSettings
from coordinator.transport import client as client_module
from coordinator.transport import split_step_pb2 as pb
from coordinator.transport import split_step_pb2_grpc as pb_grpc
from coordinator.transport.client import RetryPolicy, SplitStepClient, StepFailed
from coordinator.transport.contract import operation_key, step_reply
from coordinator.transport.server import SplitStepPeer, SplitStepService, StepSchema
from split_learning.backbone import build_backbone
from split_learning.compute_peer import ComputePeer

BATCH = 4
HEAD, BACKBONE = MODEL_CONFIG.head_output_shape, MODEL_CONFIG.backbone_output_shape
SETTINGS = RunSettings("adamw", 1e-4, 0, BATCH, True, 0.2, 0.15, 0)
SCHEMA = StepSchema(BATCH, HEAD, BACKBONE)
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


def without_delivery(request: pb.StepRequest) -> bytes:
    copy = pb.StepRequest()
    copy.CopyFrom(request)
    copy.delivery = 0
    return copy.SerializeToString()


@pytest.fixture
def assignment() -> Assignment:
    return Assignment(
        run_id="run-1", manifest_id="manifest-a", task_id="r1-inst-1", attempt=1, round_number=1,
        owner_id="inst-1", provider_id="inst-2", base_version="3", lease_epoch=0, work_budget=3,
        sampler_cursor=0, learning_rate=1e-3,
    )  # fmt: skip


# A real provider whose replies can be lost after the step has run


class LossyService(SplitStepService):
    """Runs every step on the real provider, then loses the replies named in `lose`.

    `lose[(kind, delivery)]` is "unavailable" (the reply is replaced by UNAVAILABLE) or "late" (the
    reply is held past the owner's RPC timeout).
    """

    def __init__(self, provider: SplitStepPeer, lose: dict[tuple[int, int], str], hold: float = 0.0) -> None:
        super().__init__(provider)
        self.lose, self.hold = lose, hold
        self.received: list[pb.StepRequest] = []

    def Forward(self, request, context):
        return self._lossy(request, context, super().Forward)

    def Backward(self, request, context):
        return self._lossy(request, context, super().Backward)

    def _lossy(self, request, context, serve):
        self.received.append(request)
        reply = serve(request, context)  # the provider runs the step, or answers from its cache
        loss = self.lose.get((request.kind, request.delivery))
        if loss == "unavailable":
            context.abort(Code.UNAVAILABLE, "reply lost after the step ran")
        if loss == "late":
            time.sleep(self.hold)
        return reply


@pytest.fixture
def peer() -> ComputePeer:
    return loaded_peer()


@pytest.fixture
def compute_calls(peer) -> list[str]:
    calls: list[str] = []
    for name in ("forward", "backward"):
        original = getattr(peer, name)

        def counted(*args, _name=name, _original=original):
            calls.append(_name)
            return _original(*args)

        setattr(peer, name, counted)
    return calls


@pytest.fixture
def serve(assignment, peer):
    """Start a real local gRPC server around a lossy provider; returns (service, provider, target)."""
    servers = []

    def start(lose=None, hold=0.0):
        provider = SplitStepPeer()
        provider.open_attempt(assignment, peer, SCHEMA)
        service = LossyService(provider, lose or {}, hold)
        server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
        pb_grpc.add_SplitStepServicer_to_server(service, server)
        port = server.add_insecure_port("127.0.0.1:0")
        server.start()
        servers.append(server)
        return service, provider, f"127.0.0.1:{port}"

    yield start
    for server in servers:
        server.stop(None)


FAST = RetryPolicy(max_sends=3, step_deadline=20.0, rpc_timeout=1.0, initial_backoff=0.01, max_backoff=0.05)


@pytest.mark.parametrize(
    ("loss", "hold", "status"),
    [("unavailable", 0.0, Code.UNAVAILABLE), ("late", 1.5, Code.DEADLINE_EXCEEDED)],
    ids=["reply-unavailable", "reply-past-deadline"],
)
def test_a_lost_backward_reply_is_resent_and_answered_from_the_cache(
    serve, assignment, peer, compute_calls, loss, hold, status
):
    service, _, target = serve({(pb.BACKWARD, 1): loss}, hold)
    activations, gradient = head_output(0), backbone_gradient(0)
    with SplitStepClient.connect(target, policy=FAST, jitter=lambda cap: 0.0) as client:
        steps = client.attempt(assignment)
        steps.forward(0, activations)
        input_gradient = steps.backward(0, gradient)

    backwards = [request for request in service.received if request.kind == pb.BACKWARD]
    assert [request.delivery for request in backwards] == [1, 2]  # resent automatically after the loss
    assert without_delivery(backwards[0]) == without_delivery(backwards[1])
    assert compute_calls == ["forward", "backward"]  # the resend was answered from the cache

    reference = loaded_peer()
    reference.forward("reference-0", activations, "3")
    assert torch.equal(input_gradient, reference.backward("reference-0", gradient, "3"))
    assert state_of(peer) == state_of(reference)  # Backbone and optimizer as after one Backward


def test_a_resent_forward_is_not_perturbed_or_encoded_again(serve, assignment, monkeypatch):
    service, _, target = serve({(pb.FORWARD, 1): "unavailable"})
    perturbed: list[int] = []
    built: list[int] = []
    real_build = client_module.step_request

    def build(*args):
        built.append(1)
        return real_build(*args)

    def noise(tensor):
        perturbed.append(1)
        return tensor + torch.randn(tensor.shape)  # a fresh draw each call: a second call would show

    monkeypatch.setattr(client_module, "step_request", build)
    with SplitStepClient.connect(target, policy=FAST, jitter=lambda cap: 0.0) as client:
        client.attempt(assignment).forward(0, head_output(0), perturb=noise)

    assert (len(perturbed), len(built)) == (1, 1)
    sent = [request for request in service.received if request.kind == pb.FORWARD]
    assert [request.delivery for request in sent] == [1, 2]
    assert sent[0].tensor == sent[1].tensor  # same metadata, digest and payload bytes
    assert without_delivery(sent[0]) == without_delivery(sent[1])


def test_one_channel_and_stub_serve_every_step_and_close_with_the_client(serve, assignment, peer, monkeypatch):
    _, provider, target = serve()
    channels, stubs = [], []
    real_channel, real_stub = grpc.insecure_channel, pb_grpc.SplitStepStub

    def channel(*args, **kwargs):
        channels.append(real_channel(*args, **kwargs))
        return channels[-1]

    def stub(*args):
        stubs.append(real_stub(*args))
        return stubs[-1]

    monkeypatch.setattr(client_module.grpc, "insecure_channel", channel)
    monkeypatch.setattr(client_module.pb_grpc, "SplitStepStub", stub)
    with SplitStepClient.connect(target, policy=FAST) as client:
        first = client.attempt(assignment)
        for sequence in range(2):
            first.forward(sequence, head_output(sequence))
            first.backward(sequence, backbone_gradient(sequence))
        reassigned = replace(assignment, attempt=2)
        provider.open_attempt(reassigned, loaded_peer(), SCHEMA)
        second = client.attempt(reassigned)
        second.forward(0, head_output(0))
    assert (len(channels), len(stubs)) == (1, 1)

    with pytest.raises(ValueError, match="closed channel"):
        second.backward(0, backbone_gradient(0))


# Retry limits on a controllable clock


class FakeClock:
    def __init__(self) -> None:
        self.now = 100.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


class FakeRpcError(grpc.RpcError):
    def __init__(self, code: grpc.StatusCode) -> None:
        self._code = code

    def code(self) -> grpc.StatusCode:
        return self._code

    def details(self) -> str:
        return f"scripted {self._code.name}"


WRONG_STEP = "wrong-step"


class ScriptedChannel:
    """Stands in for a channel under the generated stub. Each send takes `elapsed` clock seconds, then
    fails with `outcome` (a status), answers for another step (`WRONG_STEP`) or answers (None)."""

    def __init__(self, clock: FakeClock, script: list[tuple[float, object]]) -> None:
        self.clock, self.script = clock, list(script)
        self.sent: list[pb.StepRequest] = []
        self.timeouts: list[float] = []
        self.closed = False

    def unary_unary(self, method, request_serializer, response_deserializer, **_):
        def call(request, timeout=None):
            self.sent.append(pb.StepRequest.FromString(request_serializer(request)))
            self.timeouts.append(timeout)
            elapsed, outcome = self.script.pop(0)
            self.clock.now += elapsed
            if isinstance(outcome, grpc.StatusCode):
                raise FakeRpcError(outcome)
            reply = step_reply(request, torch.zeros(2, 3))
            if outcome == WRONG_STEP:
                reply.sequence += 1
            return response_deserializer(reply.SerializeToString())

        return call

    def close(self) -> None:
        self.closed = True


def scripted(script, policy: RetryPolicy, jitter=lambda cap: cap / 2):
    clock = FakeClock()
    channel = ScriptedChannel(clock, script)
    return SplitStepClient(channel, policy=policy, clock=clock, sleep=clock.sleep, jitter=jitter), channel, clock


POLICY = RetryPolicy(max_sends=4, step_deadline=30.0, rpc_timeout=5.0, initial_backoff=0.1, max_backoff=0.3)


@pytest.mark.parametrize(
    "status",
    [Code.FAILED_PRECONDITION, Code.ALREADY_EXISTS, Code.INVALID_ARGUMENT, Code.INTERNAL, Code.RESOURCE_EXHAUSTED, Code.UNKNOWN],
    ids=lambda status: status.name,
)
def test_any_other_status_stops_at_once_and_halts_the_attempt(assignment, status):
    client, channel, clock = scripted([(0.01, status)], POLICY)
    steps = client.attempt(assignment)
    with pytest.raises(StepFailed) as caught:
        steps.forward(0, head_output(0))

    failure = caught.value
    assert (failure.status, failure.sends, failure.may_have_run) == (status, 1, False)
    assert failure.key == operation_key(channel.sent[0])
    assert clock.sleeps == []
    with pytest.raises(StepFailed) as again:
        steps.forward(0, head_output(0))
    assert again.value is failure and len(channel.sent) == 1  # nothing more is sent for this attempt


def test_a_refusal_after_a_lost_send_still_reports_the_step_may_have_run(assignment):
    client, _, _ = scripted([(0.01, Code.UNAVAILABLE), (0.01, Code.FAILED_PRECONDITION)], POLICY)
    with pytest.raises(StepFailed) as caught:
        client.attempt(assignment).forward(0, head_output(0))
    assert (caught.value.status, caught.value.sends, caught.value.may_have_run) == (Code.FAILED_PRECONDITION, 2, True)


def test_repeated_transient_errors_stop_at_the_send_limit_with_the_step_identity(assignment):
    client, channel, clock = scripted([(0.01, Code.UNAVAILABLE)] * 4, POLICY)
    with pytest.raises(StepFailed, match="send limit") as caught:
        client.attempt(assignment).forward(0, head_output(0))

    failure = caught.value
    assert (failure.status, failure.sends, failure.may_have_run) == (Code.UNAVAILABLE, 4, True)
    assert (failure.key.contribution_id, failure.key.sequence, failure.key.kind) == ("run-1/r1-inst-1/1", 0, pb.FORWARD)
    assert [request.delivery for request in channel.sent] == [1, 2, 3, 4]
    assert len({without_delivery(request) for request in channel.sent}) == 1  # one logical request
    assert clock.sleeps == pytest.approx([0.05, 0.1, 0.15])  # half of caps 0.1, 0.2, 0.3 (max_backoff)
    assert channel.timeouts == [5.0] * 4


def test_transient_errors_then_an_answer_complete_the_step_and_the_attempt_moves_on(assignment):
    script = [(0.01, Code.UNAVAILABLE), (0.01, Code.DEADLINE_EXCEEDED), (0.01, None), (0.01, None)]
    client, channel, _ = scripted(script, POLICY)
    steps = client.attempt(assignment)
    assert steps.forward(0, head_output(0)).shape == (2, 3)
    steps.backward(0, backbone_gradient(0))
    assert [(request.kind, request.delivery) for request in channel.sent] == [
        (pb.FORWARD, 1), (pb.FORWARD, 2), (pb.FORWARD, 3), (pb.BACKWARD, 1)
    ]  # fmt: skip


def test_the_step_deadline_ends_the_step_during_backoff(assignment):
    policy = RetryPolicy(max_sends=5, step_deadline=1.0, rpc_timeout=0.6, initial_backoff=1.0, max_backoff=1.0)
    client, channel, clock = scripted([(0.6, Code.DEADLINE_EXCEEDED)], policy, jitter=lambda cap: cap)
    with pytest.raises(StepFailed, match="deadline") as caught:
        client.attempt(assignment).forward(0, head_output(0))

    assert channel.timeouts == [0.6]
    assert clock.sleeps == pytest.approx([0.4])  # a 1.0 s backoff cut to the 0.4 s left
    assert (caught.value.status, caught.value.sends, caught.value.may_have_run) == (Code.DEADLINE_EXCEEDED, 1, True)


def test_each_send_timeout_is_capped_by_the_remaining_budget(assignment):
    policy = RetryPolicy(max_sends=10, step_deadline=1.0, rpc_timeout=0.6, initial_backoff=0.1, max_backoff=1.0)
    script = [(0.5, Code.UNAVAILABLE), (0.3, Code.UNAVAILABLE), (0.05, Code.UNAVAILABLE)]
    client, channel, clock = scripted(script, policy)
    with pytest.raises(StepFailed, match="deadline") as caught:
        client.attempt(assignment).forward(0, head_output(0))

    # t=0: 0.6 (cap); t=0.55 after 0.5 + 0.05 backoff: 0.45 left; t=0.95 after 0.3 + 0.1: 0.05 left.
    assert channel.timeouts == pytest.approx([0.6, 0.45, 0.05])
    assert clock.sleeps == pytest.approx([0.05, 0.1, 0.0])
    assert (caught.value.status, caught.value.sends) == (Code.UNAVAILABLE, 3)


def test_a_reply_for_another_step_is_not_accepted(assignment):
    client, channel, _ = scripted([(0.01, WRONG_STEP)], POLICY)
    with pytest.raises(StepFailed, match="another step") as caught:
        client.attempt(assignment).forward(0, head_output(0))
    assert (caught.value.status, caught.value.may_have_run, len(channel.sent)) == (None, True, 1)


def test_steps_are_sent_only_in_order(assignment):
    client, channel, _ = scripted([], POLICY)
    steps = client.attempt(assignment)
    with pytest.raises(ValueError, match="step 0 is next"):
        steps.backward(0, backbone_gradient(0))
    with pytest.raises(ValueError, match="step 0 is next"):
        steps.forward(1, head_output(1))
    assert channel.sent == []


def test_retry_policy_limits():
    assert [POLICY.backoff_cap(sends) for sends in (1, 2, 3, 4)] == pytest.approx([0.1, 0.2, 0.3, 0.3])
    for bad in ({"max_sends": 0}, {"step_deadline": 0}, {"rpc_timeout": -1}, {"multiplier": 0.5}):
        with pytest.raises(ValueError):
            RetryPolicy(**bad)
