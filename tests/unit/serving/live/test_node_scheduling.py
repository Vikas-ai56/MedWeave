"""The scheduler behind real certificates and sockets: class limits, priority under a flood, fair share,
and "busy" turning into failover."""

import threading
import time
import uuid

import grpc
import numpy as np
import pytest

from serving.client import NotAnswered
from serving.contract import Criticality, RequestClass, ServedModel, ServingManifest
from serving.node import CLASS_HEADER, RETRY_AFTER_HEADER, Policy
from serving.wire import inference_pb2 as pb
from serving.wire import inference_pb2_grpc as rpc
from serving.wire.tensor_bytes import to_bytes

URGENT, ROUTINE, BATCH = RequestClass.URGENT, RequestClass.ROUTINE, RequestClass.BATCH


def wait_for(condition, timeout=5.0):
    end = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < end, "condition never became true"
        time.sleep(0.005)


class Sender:
    """Sends requests from threads, one client each, and records when each finished."""

    def __init__(self, stack, address, live_release):
        self.stack, self.address, self.live_release = stack, address, live_release
        self.finished: list[str] = []
        self.results: dict[str, object] = {}
        self.latency: dict[str, float] = {}
        self.threads: list[threading.Thread] = []
        self.lock = threading.Lock()

    def send(self, name, site, request_class, deadline=10.0, nodes=None):
        client = self.stack.client(site, nodes or [self.address])
        image = self.live_release.images[:1]

        def run():
            started = time.monotonic()
            try:
                result = client.predict({"image": image}, deadline=deadline, request_class=request_class)
            except NotAnswered as error:
                result = error
            with self.lock:
                self.results[name] = result
                self.latency[name] = time.monotonic() - started
                self.finished.append(name)

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        self.threads.append(thread)

    def join(self):
        for thread in self.threads:
            thread.join(timeout=20)


@pytest.mark.parametrize(
    ("site", "asked", "served"),
    [
        ("inst-1", URGENT, "urgent"),
        ("inst-1", ROUTINE, "routine"),
        ("inst-1", BATCH, "batch"),
        ("inst-2", URGENT, "routine"),
        ("inst-2", BATCH, "batch"),
    ],
)
def test_a_request_is_served_in_the_lowest_of_what_it_asked_and_its_site_may_ask(stack, live_release, site, asked, served):
    address, _, _ = stack.node("node-a")
    prediction = stack.client(site, [address]).predict({"image": live_release.images[:1]}, request_class=asked)
    assert prediction.served_class == served


def test_a_routine_model_is_never_served_as_urgent_even_to_a_site_that_may_ask(stack, live_release):
    address, _, _ = stack.node("node-a")
    offer = stack.catalog.offers()[0]
    routine = ServedModel(model_name="pathmnist", criticality=Criticality.ROUTINE, latest=offer.release)
    stack.catalog.manifest = ServingManifest(version=2, models=(routine,), sites=stack.catalog.manifest.sites)
    prediction = stack.client("inst-1", [address]).predict({"image": live_release.images[:1]}, request_class=URGENT)
    assert prediction.served_class == "routine"


def test_a_request_that_names_no_class_is_routine(stack, live_release):
    address, _, _ = stack.node("node-a")
    stub, channel = raw(stack, "inst-1", address)
    request = pb.ForwardRequest(request_id=str(uuid.uuid4()), release_id=live_release.manifest.release_id, tensors=cut_payloads(live_release))
    _, call = stub.Forward.with_call(request, timeout=5)
    channel.close()
    assert dict(call.trailing_metadata())[CLASS_HEADER] == "routine"


def raw(stack, site, address):
    credentials = stack.credentials(site)
    channel = grpc.secure_channel(
        address,
        grpc.ssl_channel_credentials(
            root_certificates=credentials.authority.read_bytes(),
            private_key=credentials.key.read_bytes(),
            certificate_chain=credentials.certificate.read_bytes(),
        ),
    )
    return rpc.InferenceStub(channel), channel


def cut_payloads(live_release):
    import torch

    contract = live_release.manifest.contract
    with torch.inference_mode():
        features = live_release.direct["inst-1/head"](torch.from_numpy(live_release.images[:1])).numpy()
    return to_bytes({contract.inputs[0].name: features}, contract.inputs)


def test_urgent_work_overtakes_a_queue_of_batch_work(stack, live_release):
    address, recorder, _ = stack.node("node-a", Policy(capacity=1, max_queue=40, initial_service=0.15))
    recorder.delay = 0.15
    sender = Sender(stack, address, live_release)
    for index in range(8):
        sender.send(f"batch-{index}", "inst-2", BATCH, deadline=25.0)
    wait_for(lambda: stack.schedulers["node-a"].load().queued[BATCH] >= 6)
    sender.send("urgent", "inst-1", URGENT, deadline=3.0)
    sender.join()
    assert sender.results["urgent"].served_class == "urgent"
    assert sender.latency["urgent"] < 0.6
    assert sender.finished.index("urgent") <= 2
    assert all(not isinstance(result, NotAnswered) for result in sender.results.values())


def test_one_hospitals_backlog_does_not_starve_another(stack, live_release):
    address, recorder, _ = stack.node("node-a", Policy(capacity=2, max_queue=40, initial_service=0.15))
    recorder.delay = 0.15
    sender = Sender(stack, address, live_release)
    for index in range(8):
        sender.send(f"inst-1-{index}", "inst-1", ROUTINE, deadline=10.0)
    wait_for(lambda: stack.schedulers["node-a"].load().queued[ROUTINE] >= 5)
    sender.send("inst-2", "inst-2", ROUTINE, deadline=10.0)
    sender.join()
    assert sender.finished.index("inst-2") <= 4
    assert len(sender.finished) == 9


def test_a_busy_node_sends_the_client_to_the_next_node_without_touching_its_worker(stack, live_release):
    busy, busy_recorder, _ = stack.node("node-a", Policy(capacity=1, initial_service=0.3))
    free, free_recorder, _ = stack.node("node-b")
    busy_recorder.delay = 0.3
    sender = Sender(stack, busy, live_release)
    sender.send("occupant", "inst-1", ROUTINE, deadline=5.0)
    wait_for(lambda: len(busy_recorder.requests) == 1)
    seen_before = len(busy_recorder.requests)
    prediction = stack.client("inst-1", [busy, free]).predict({"image": live_release.images[:1]}, deadline=0.5)
    sender.join()
    assert (prediction.node, prediction.attempts) == ("node-b", 2)
    assert len(busy_recorder.requests) == seen_before
    assert len(free_recorder.requests) == 1


def test_when_every_node_is_busy_the_client_learns_when_to_retry(stack, live_release):
    address, recorder, _ = stack.node("node-a", Policy(capacity=1, initial_service=0.3))
    recorder.delay = 0.3
    sender = Sender(stack, address, live_release)
    sender.send("occupant", "inst-1", ROUTINE, deadline=5.0)
    wait_for(lambda: stack.schedulers["node-a"].load().running == 1)
    with pytest.raises(NotAnswered) as unanswered:
        stack.client("inst-1", [address]).predict({"image": live_release.images[:1]}, deadline=0.5)
    sender.join()
    assert 0.2 <= unanswered.value.retry_after <= 0.4


def test_a_refusal_carries_the_retry_after_in_milliseconds(stack, live_release):
    address, recorder, _ = stack.node("node-a", Policy(capacity=1, initial_service=0.3))
    recorder.delay = 0.3
    sender = Sender(stack, address, live_release)
    sender.send("occupant", "inst-1", ROUTINE, deadline=5.0)
    wait_for(lambda: stack.schedulers["node-a"].load().running == 1)
    stub, channel = raw(stack, "inst-1", address)
    request = pb.ForwardRequest(request_id=str(uuid.uuid4()), release_id=live_release.manifest.release_id, tensors=cut_payloads(live_release))
    with pytest.raises(grpc.RpcError) as refused:
        stub.Forward(request, timeout=0.5)
    channel.close()
    sender.join()
    assert refused.value.code() == grpc.StatusCode.RESOURCE_EXHAUSTED
    assert 200 <= int(dict(refused.value.trailing_metadata())[RETRY_AFTER_HEADER]) <= 400


def test_status_reports_the_nodes_load(stack, live_release):
    address, recorder, _ = stack.node("node-a", Policy(capacity=2, initial_service=0.3))
    recorder.delay = 0.3
    sender = Sender(stack, address, live_release)
    sender.send("occupant", "inst-1", ROUTINE, deadline=5.0)
    wait_for(lambda: stack.schedulers["node-a"].load().running == 1)
    stub, channel = raw(stack, "inst-1", address)
    load = stub.Status(pb.StatusRequest(), timeout=5).load
    channel.close()
    sender.join()
    assert (load.running, load.capacity) == (1, 2)
    assert load.service_seconds > 0


def test_the_scheduler_never_changes_what_a_prediction_is(stack, live_release):
    address, _, _ = stack.node("node-a", Policy(capacity=2))
    client = stack.client("inst-1", [address])
    for request_class in RequestClass:
        image = live_release.images[2:3]
        served = client.predict({"image": image}, request_class=request_class).outputs["probabilities"]
        assert np.abs(served - live_release.direct_probabilities("inst-1", image)).max() < 1e-3
