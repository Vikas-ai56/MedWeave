"""Neighbouring nodes behind real certificates and sockets: a node that cannot serve a request hands it to
a neighbour and the hospital still gets the right answer, never more than one hop, only from configured
neighbours, and only as much as a neighbour agrees to take."""

import threading
import time

import grpc
import numpy as np
import pytest

from serving.client import NotAnswered
from serving.contract import RequestClass
from serving.node import Policy
from serving.pki import issue_device, issue_peer
from serving.wire import inference_pb2 as pb
from serving.wire import inference_pb2_grpc as rpc
from serving.wire.messages import make_request
from serving.wire.tensor_bytes import to_bytes

URGENT, ROUTINE = RequestClass.URGENT, RequestClass.ROUTINE
PAIR = {"node-a": ["node-b"], "node-b": ["node-a"]}


def wait_for(condition, timeout=5.0):
    end = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < end, "condition never became true"
        time.sleep(0.005)


def image(live_release, index=0):
    return {"image": live_release.images[index : index + 1]}


def test_a_node_with_no_working_workers_gets_its_neighbour_to_answer_and_the_answer_is_right(stack, live_release):
    nodes = stack.mesh(PAIR)
    nodes["node-a"].recorder.broken = True
    prediction = stack.client("inst-1", [nodes["node-a"].address]).predict(image(live_release))
    expected = live_release.direct_probabilities("inst-1", image(live_release)["image"])
    assert prediction.node == "node-a"
    assert prediction.served_by == "node-b"
    assert prediction.forwarded
    assert prediction.forward_ms is not None
    assert np.allclose(next(iter(prediction.outputs.values())), expected, atol=1e-4)
    assert len(nodes["node-b"].recorder.requests) == 1


def test_the_neighbour_receives_the_same_request_id_and_class_as_the_hospital_sent(stack, live_release):
    nodes = stack.mesh(PAIR)
    nodes["node-a"].recorder.broken = True
    client = stack.client("inst-1", [nodes["node-a"].address])
    client.predict(image(live_release), request_class=URGENT, request_id="ticket-1")
    [seen] = nodes["node-b"].recorder.requests
    assert seen.request_id == "ticket-1"
    assert seen.request_class == pb.CLASS_URGENT


def test_once_the_workers_are_known_to_be_down_requests_go_straight_to_the_neighbour(stack, live_release):
    nodes = stack.mesh(PAIR)
    nodes["node-a"].recorder.broken = True
    client = stack.client("inst-1", [nodes["node-a"].address])
    for _ in range(4):
        assert client.predict(image(live_release)).served_by == "node-b"
    assert len(nodes["node-a"].recorder.requests) == 1  # one probe; the rest never touched the dead workers


def test_a_node_whose_workers_come_back_serves_its_own_requests_again(stack, live_release):
    nodes = stack.mesh(PAIR, cooldown=0.2)
    nodes["node-a"].recorder.broken = True
    client = stack.client("inst-1", [nodes["node-a"].address])
    assert client.predict(image(live_release)).served_by == "node-b"
    nodes["node-a"].recorder.broken = False
    time.sleep(0.3)
    assert client.predict(image(live_release)).served_by == "node-a"


def test_a_busy_node_hands_the_overflow_to_its_neighbour_instead_of_refusing(stack, live_release):
    nodes = stack.mesh(PAIR, policies={"node-a": Policy(capacity=1, max_queue=0)})
    nodes["node-a"].recorder.delay = 0.4
    results = {}

    def ask(name):
        results[name] = stack.client("inst-2", [nodes["node-a"].address]).predict(image(live_release), deadline=5)

    first = threading.Thread(target=ask, args=("first",))
    first.start()
    wait_for(lambda: nodes["node-a"].recorder.requests)
    ask("second")
    first.join(timeout=10)
    assert results["first"].served_by == "node-a"
    assert results["second"].served_by == "node-b"


def test_without_a_neighbour_the_same_overflow_is_refused_as_busy(stack, live_release):
    [(address, recorder, _)] = [stack.node("node-a", Policy(capacity=1, max_queue=0))]
    recorder.delay = 0.4
    first = threading.Thread(
        target=lambda: stack.client("inst-2", [address]).predict(image(live_release), deadline=5), daemon=True
    )
    first.start()
    wait_for(lambda: recorder.requests)
    with pytest.raises(NotAnswered) as refused:
        stack.client("inst-2", [address]).predict(image(live_release), deadline=5)
    assert refused.value.retry_after is not None
    first.join(timeout=10)


def test_an_urgent_request_goes_to_an_idle_neighbour_when_its_own_node_would_make_it_wait(stack, live_release):
    nodes = stack.mesh(PAIR, policies={"node-a": Policy(capacity=1, max_queue=8)}, margin=0.005)
    nodes["node-a"].recorder.delay = 0.5
    blocker = threading.Thread(
        target=lambda: stack.client("inst-2", [nodes["node-a"].address]).predict(image(live_release), deadline=5),
        daemon=True,
    )
    blocker.start()
    wait_for(lambda: nodes["node-a"].recorder.requests)
    urgent = stack.client("inst-1", [nodes["node-a"].address]).predict(image(live_release), request_class=URGENT)
    assert urgent.served_by == "node-b"
    assert urgent.served_class == "urgent"
    blocker.join(timeout=10)


def test_a_routine_request_waits_for_its_own_node_rather_than_travelling_when_it_is_not_refused(stack, live_release):
    nodes = stack.mesh(PAIR, policies={"node-a": Policy(capacity=1, max_queue=8)}, margin=0.005)
    nodes["node-a"].recorder.delay = 0.3
    blocker = threading.Thread(
        target=lambda: stack.client("inst-2", [nodes["node-a"].address]).predict(image(live_release), deadline=5),
        daemon=True,
    )
    blocker.start()
    wait_for(lambda: nodes["node-a"].recorder.requests)
    routine = stack.client("inst-1", [nodes["node-a"].address]).predict(image(live_release), request_class=ROUTINE, deadline=5)
    assert routine.served_by == "node-a"
    blocker.join(timeout=10)


def test_an_idle_node_never_forwards_an_urgent_request(stack, live_release):
    nodes = stack.mesh(PAIR)
    prediction = stack.client("inst-1", [nodes["node-a"].address]).predict(image(live_release), request_class=URGENT)
    assert prediction.served_by == "node-a"
    assert not nodes["node-b"].recorder.requests


def test_work_moves_at_most_one_hop(stack, live_release):
    nodes = stack.mesh({"node-a": ["node-b"], "node-b": ["node-a", "node-c"], "node-c": ["node-b"]})
    nodes["node-a"].recorder.broken = True
    nodes["node-b"].recorder.broken = True
    with pytest.raises(NotAnswered):
        stack.client("inst-1", [nodes["node-a"].address]).predict(image(live_release), deadline=2)
    assert not nodes["node-c"].recorder.requests


def test_the_client_still_fails_over_to_another_node_when_no_neighbour_can_help(stack, live_release):
    nodes = stack.mesh({"node-a": [], "node-b": []})
    nodes["node-a"].recorder.broken = True
    prediction = stack.client("inst-1", [nodes["node-a"].address, nodes["node-b"].address]).predict(image(live_release))
    assert prediction.node == "node-b"
    assert not prediction.forwarded
    assert prediction.attempts == 2


def test_a_neighbour_that_is_down_is_skipped_and_the_next_one_answers(stack, live_release):
    nodes = stack.mesh({"node-a": ["node-b", "node-c"], "node-b": ["node-a"], "node-c": ["node-a"]})
    nodes["node-a"].recorder.broken = True
    nodes["node-b"].server.stop(grace=0)
    prediction = stack.client("inst-1", [nodes["node-a"].address]).predict(image(live_release))
    assert prediction.served_by == "node-c"


def relay_stub(stack, certificate_holder, target, folder=None):
    if folder is None and not certificate_holder.startswith("node"):
        hospital = stack.credentials(certificate_holder)
        certificate, key = hospital.certificate, hospital.key
    else:
        folder = stack.authority / (folder or "peers")
        certificate, key = folder / f"{certificate_holder}.crt", folder / f"{certificate_holder}.key"
    credentials = grpc.ssl_channel_credentials(
        root_certificates=(stack.authority / "ca.crt").read_bytes(),
        private_key=key.read_bytes(),
        certificate_chain=certificate.read_bytes(),
    )
    return rpc.PeeringStub(grpc.secure_channel(target, credentials))


def relay_request(stack, live_release, site="inst-1"):
    client = stack.client(site, [])
    cut = client.plugs.head.run(image(live_release))
    inner = make_request(client.release_id, to_bytes(cut, client.manifest.contract.inputs))
    return pb.RelayRequest(request=inner, site_id=site)


def test_a_configured_neighbour_may_relay_but_a_hospital_may_not(stack, live_release):
    nodes = stack.mesh(PAIR)
    request = relay_request(stack, live_release)
    reply = relay_stub(stack, "node-b", nodes["node-a"].address).Relay(request, timeout=5)
    assert reply.request_id == request.request.request_id
    with pytest.raises(grpc.RpcError) as refused:
        relay_stub(stack, "inst-1", nodes["node-a"].address).Relay(request, timeout=5)
    assert refused.value.code() == grpc.StatusCode.PERMISSION_DENIED


def test_a_node_nobody_configured_may_not_relay_or_read_load(stack, live_release):
    nodes = stack.mesh(PAIR)
    issue_peer(stack.authority, "node-x")
    stub = relay_stub(stack, "node-x", nodes["node-a"].address)
    with pytest.raises(grpc.RpcError) as relay:
        stub.Relay(relay_request(stack, live_release), timeout=5)
    with pytest.raises(grpc.RpcError) as report:
        stub.Report(pb.ReportRequest(), timeout=5)
    assert relay.value.code() == report.value.code() == grpc.StatusCode.PERMISSION_DENIED


def test_a_neighbour_checks_the_hospitals_entitlement_itself(stack, live_release):
    nodes = stack.mesh(PAIR)
    stack.credentials("inst-3")
    request = relay_request(stack, live_release)
    request.site_id = "inst-3"
    with pytest.raises(grpc.RpcError) as refused:
        relay_stub(stack, "node-b", nodes["node-a"].address).Relay(request, timeout=5)
    assert refused.value.code() == grpc.StatusCode.PERMISSION_DENIED


def test_a_neighbours_certificate_cannot_pass_as_a_hospital(stack, live_release):
    nodes = stack.mesh(PAIR)
    credentials = grpc.ssl_channel_credentials(
        root_certificates=(stack.authority / "ca.crt").read_bytes(),
        private_key=(stack.authority / "peers" / "node-b.key").read_bytes(),
        certificate_chain=(stack.authority / "peers" / "node-b.crt").read_bytes(),
    )
    client = stack.client("inst-1", [])
    inner = make_request(client.release_id, to_bytes(client.plugs.head.run(image(live_release)), client.manifest.contract.inputs))
    with pytest.raises(grpc.RpcError) as refused:
        rpc.InferenceStub(grpc.secure_channel(nodes["node-a"].address, credentials)).Forward(inner, timeout=5)
    assert refused.value.code() == grpc.StatusCode.UNAUTHENTICATED


def test_a_peer_certificate_named_like_an_entitled_site_cannot_pass_as_that_hospital(stack, live_release):
    nodes = stack.mesh(PAIR)
    certificate, key = issue_peer(stack.authority, "inst-1")
    credentials = grpc.ssl_channel_credentials(
        root_certificates=(stack.authority / "ca.crt").read_bytes(),
        private_key=key.read_bytes(),
        certificate_chain=certificate.read_bytes(),
    )
    client = stack.client("inst-1", [])
    inner = make_request(client.release_id, to_bytes(client.plugs.head.run(image(live_release)), client.manifest.contract.inputs))
    with pytest.raises(grpc.RpcError) as refused:
        rpc.InferenceStub(grpc.secure_channel(nodes["node-a"].address, credentials)).Forward(inner, timeout=5)
    assert refused.value.code() == grpc.StatusCode.UNAUTHENTICATED
    assert not nodes["node-a"].recorder.requests


def test_a_node_takes_only_as_much_forwarded_work_as_it_allows(stack, live_release):
    nodes = stack.mesh(PAIR, foreign_limit=1)
    nodes["node-a"].recorder.delay = 0.4
    stub = relay_stub(stack, "node-b", nodes["node-a"].address)
    codes = []

    def relay():
        try:
            stub.Relay(relay_request(stack, live_release), timeout=5)
            codes.append(grpc.StatusCode.OK)
        except grpc.RpcError as error:
            codes.append(error.code())

    threads = [threading.Thread(target=relay) for _ in range(3)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    assert sorted(code.name for code in codes) == ["OK", "RESOURCE_EXHAUSTED", "RESOURCE_EXHAUSTED"]


def test_forwarded_work_is_still_scheduled_under_the_hospitals_own_class_ceiling(stack, live_release):
    nodes = stack.mesh(PAIR)
    nodes["node-a"].recorder.broken = True
    prediction = stack.client("inst-2", [nodes["node-a"].address]).predict(image(live_release), request_class=URGENT)
    assert prediction.served_by == "node-b"
    assert prediction.served_class == "routine"  # inst-2 may not ask for urgent, here or anywhere


def test_a_hospital_certificate_that_carries_a_neighbours_name_is_still_refused(stack, live_release):
    nodes = stack.mesh(PAIR)
    issue_device(stack.authority, "inst-1", "node-b")
    stub = relay_stub(stack, "node-b", nodes["node-a"].address, folder="devices/inst-1")
    with pytest.raises(grpc.RpcError) as refused:
        stub.Relay(relay_request(stack, live_release), timeout=5)
    assert refused.value.code() == grpc.StatusCode.PERMISSION_DENIED


def test_a_node_whose_workers_are_down_refuses_forwarded_work_without_touching_them(stack, live_release):
    nodes = stack.mesh(PAIR)
    nodes["node-a"].health.failed(live_release.manifest.release_id)
    with pytest.raises(grpc.RpcError) as refused:
        relay_stub(stack, "node-b", nodes["node-a"].address).Relay(relay_request(stack, live_release), timeout=5)
    assert refused.value.code() == grpc.StatusCode.UNAVAILABLE
    assert not nodes["node-a"].recorder.requests
