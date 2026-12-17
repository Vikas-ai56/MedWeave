"""A client that ignores the rules: floods, huge deadlines, garbage fields, oversized messages, giving up
mid-request. The node's protections must hold whatever the client does, so each test talks to the node
with a bare gRPC stub instead of the well-behaved client."""

import threading
import time
import uuid

import grpc
import pytest

from serving.contract import RequestClass
from serving.node import Policy
from serving.node.scheduler import default_deadline_caps
from serving.wire import inference_pb2 as pb
from serving.wire import inference_pb2_grpc as rpc
from tests.unit.serving.live.test_node_scheduling import cut_payloads, raw, wait_for


def channel_credentials(stack, site):
    credentials = stack.credentials(site)
    return grpc.ssl_channel_credentials(
        root_certificates=credentials.authority.read_bytes(),
        private_key=credentials.key.read_bytes(),
        certificate_chain=credentials.certificate.read_bytes(),
    )


def forward_request(live_release, request_id=None, **fields):
    return pb.ForwardRequest(
        request_id=request_id or str(uuid.uuid4()),
        release_id=live_release.manifest.release_id,
        tensors=cut_payloads(live_release),
        **fields,
    )


class Flood:
    """Many simultaneous requests from one hospital, each on its own stub, recording how each ended."""

    def __init__(self, stack, live_release, address, site, count, timeout=10.0, request_class=pb.CLASS_ROUTINE):
        self.codes: list[str] = []
        self.lock = threading.Lock()
        credentials = channel_credentials(stack, site)  # built once: gRPC aborts if many threads build them at the same time
        self.threads = [
            threading.Thread(
                target=self.one, args=(credentials, live_release, address, site, index, timeout, request_class), daemon=True
            )
            for index in range(count)
        ]

    def one(self, credentials, live_release, address, site, index, timeout, request_class):
        channel = grpc.secure_channel(address, credentials)
        stub = rpc.InferenceStub(channel)
        try:
            stub.Forward(forward_request(live_release, str(uuid.uuid4()), request_class=request_class), timeout=timeout)
            code = "OK"
        except grpc.RpcError as error:
            code = error.code().name
        finally:
            channel.close()
        with self.lock:
            self.codes.append(code)

    def start(self):
        for thread in self.threads:
            thread.start()

    def join(self):
        for thread in self.threads:
            thread.join(timeout=30)


def test_a_hospital_flooding_the_node_does_not_keep_another_hospital_out(stack, live_release):
    address, recorder, _ = stack.node("node-a", Policy(capacity=2, max_queue=8, initial_service=0.1))
    recorder.delay = 0.1
    flood = Flood(stack, live_release, address, "inst-2", count=300)
    flood.start()
    wait_for(lambda: stack.schedulers["node-a"].load().running == 2)
    refusals: list[str] = []
    for _ in range(6):
        stub, channel = raw(stack, "inst-1", address)
        try:
            stub.Forward(forward_request(live_release), timeout=10)
        except grpc.RpcError as error:
            refusals.append(f"{error.code().name}: {error.details()}")
        finally:
            channel.close()
    flood.join()
    assert not refusals, f"inst-1 was refused {len(refusals)} of 6 times during the flood: {refusals}"


def test_a_flood_is_refused_quickly_rather_than_held_until_it_times_out(stack, live_release):
    address, recorder, _ = stack.node("node-a", Policy(capacity=1, max_queue=2, initial_service=0.1))
    recorder.delay = 0.1
    started = time.monotonic()
    flood = Flood(stack, live_release, address, "inst-2", count=40, timeout=20)
    flood.start()
    flood.join()
    assert "RESOURCE_EXHAUSTED" in flood.codes
    assert time.monotonic() - started < 10


def test_a_huge_deadline_does_not_hold_a_request_longer_than_its_class_allows(stack, live_release):
    caps = {**default_deadline_caps(), RequestClass.ROUTINE: 0.4}
    address, recorder, _ = stack.node("node-a", Policy(capacity=1, deadline_caps=caps))
    recorder.delay = 3.0
    stub, channel = raw(stack, "inst-2", address)
    started = time.monotonic()
    with pytest.raises(grpc.RpcError) as refused:
        stub.Forward(forward_request(live_release), timeout=3600)
    channel.close()
    assert time.monotonic() - started < 2.0
    assert refused.value.code() in (grpc.StatusCode.UNAVAILABLE, grpc.StatusCode.DEADLINE_EXCEEDED)


def test_an_unknown_class_number_is_served_as_routine(stack, live_release):
    address, _, _ = stack.node("node-a")
    stub, channel = raw(stack, "inst-1", address)
    _, call = stub.Forward.with_call(forward_request(live_release, request_class=99), timeout=5)
    channel.close()
    assert dict(call.trailing_metadata())["x-medweave-class"] == "routine"


def test_a_site_that_asks_for_urgent_without_the_right_is_never_served_as_urgent(stack, live_release):
    address, _, _ = stack.node("node-a")
    stub, channel = raw(stack, "inst-2", address)
    _, call = stub.Forward.with_call(forward_request(live_release, request_class=pb.CLASS_URGENT), timeout=5)
    channel.close()
    assert dict(call.trailing_metadata())["x-medweave-class"] == "routine"


def test_a_message_over_the_size_limit_is_refused_and_the_node_keeps_serving(stack, live_release):
    address, _, _ = stack.node("node-a")
    stub, channel = raw(stack, "inst-1", address)
    huge = pb.ForwardRequest(request_id="big", release_id=live_release.manifest.release_id, tensors=[b"\x00" * (9 * 1024 * 1024)])
    with pytest.raises(grpc.RpcError) as refused:
        stub.Forward(huge, timeout=10)
    assert refused.value.code() == grpc.StatusCode.RESOURCE_EXHAUSTED
    stub.Forward(forward_request(live_release), timeout=5)
    channel.close()


def test_a_request_given_up_on_while_waiting_never_reaches_the_worker(stack, live_release):
    address, recorder, _ = stack.node("node-a", Policy(capacity=1, max_queue=20, initial_service=0.3))
    recorder.delay = 0.3
    occupant_id = str(uuid.uuid4())
    occupant_stub, occupant_channel = raw(stack, "inst-2", address)
    occupant = threading.Thread(target=lambda: occupant_stub.Forward(forward_request(live_release, occupant_id), timeout=10), daemon=True)
    occupant.start()
    wait_for(lambda: stack.schedulers["node-a"].load().running == 1)
    abandoned = []
    for index in range(8):
        stub, channel = raw(stack, "inst-2", address)
        abandoned.append((channel, stub.Forward.future(forward_request(live_release, str(uuid.uuid4())), timeout=10)))
    wait_for(lambda: stack.schedulers["node-a"].load().queued[RequestClass.ROUTINE] >= 6)
    for channel, call in abandoned:
        call.cancel()
        channel.close()
    wait_for(lambda: stack.schedulers["node-a"].load().queued[RequestClass.ROUTINE] == 0, timeout=3)
    occupant.join(timeout=10)
    occupant_channel.close()
    time.sleep(0.5)
    assert [seen.request_id for seen in recorder.requests] == [occupant_id]
