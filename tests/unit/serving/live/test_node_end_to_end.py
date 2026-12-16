"""A real client, node and worker over real sockets and certificates: correct answers, refusals, outages."""

import time

import grpc
import numpy as np
import pytest

from serving.client import InvalidOutput, NotAnswered, Rejected
from serving.contract import ServedModel, ServedRelease, ServingManifest
from serving.node import NODE_HEADER, Catalog
from serving.wire import inference_pb2 as pb
from serving.wire import inference_pb2_grpc as rpc
from serving.wire.messages import make_request

SITES = ("inst-1", "inst-2")
STRANGER = "inst-3"


def raw_stub(stack, site, address):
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


@pytest.mark.parametrize("site", SITES)
def test_every_prediction_matches_the_unsplit_model(stack, live_release, site):
    address, _, _ = stack.node("node-a")
    client = stack.client(site, [address])
    for index in range(len(live_release.images)):
        image = live_release.images[index : index + 1]
        prediction = client.predict({"image": image})
        direct = live_release.direct_probabilities(site, image)
        served = prediction.outputs["probabilities"]
        assert np.abs(served - direct).max() < 1e-3
        assert served.argmax() == direct.argmax()
        assert prediction.release_id == live_release.manifest.release_id
        assert prediction.node == "node-a"
    assert prediction.labels["probabilities"][0] == "adipose"


def test_a_non_finite_tail_output_is_never_returned(stack, live_release, monkeypatch):
    address, _, _ = stack.node("node-a")
    client = stack.client("inst-1", [address])
    monkeypatch.setattr(client.plugs.tail, "run", lambda _: {"probabilities": np.full((1, 9), np.nan)})
    with pytest.raises(InvalidOutput, match="invalid output"):
        client.predict({"image": live_release.images[:1]})


def test_only_the_cut_tensor_crosses_to_the_worker(stack, live_release):
    address, recorder, _ = stack.node("node-a")
    image = live_release.images[3:4]
    prediction = stack.client("inst-1", [address]).predict({"image": image})
    [request], [reply] = recorder.requests, recorder.replies
    wire = request.SerializeToString() + reply.SerializeToString()
    assert [len(payload) for payload in request.tensors] == [25088]
    assert [len(payload) for payload in reply.tensors] == [25088]
    assert image.tobytes() not in wire
    assert prediction.outputs["probabilities"].astype("<f4").tobytes() not in wire


def valid_request(live_release, release_id=None):
    import torch

    contract = live_release.manifest.contract
    with torch.inference_mode():
        features = live_release.direct["inst-1/head"](torch.from_numpy(live_release.images[:1])).numpy()
    from serving.wire.tensor_bytes import to_bytes

    return make_request(release_id or live_release.manifest.release_id, to_bytes({contract.inputs[0].name: features}, contract.inputs))


def refused_code(call):
    with pytest.raises(grpc.RpcError) as error:
        call()
    return error.value.code()


def test_a_site_that_may_not_use_the_release_is_refused_before_the_worker_is_called(stack, live_release):
    address, recorder, _ = stack.node("node-a")
    stub, channel = raw_stub(stack, STRANGER, address)
    code = refused_code(lambda: stub.Forward(valid_request(live_release), timeout=5))
    channel.close()
    assert code == grpc.StatusCode.PERMISSION_DENIED
    assert recorder.requests == []


def test_an_unknown_release_is_refused_exactly_like_a_forbidden_one(stack, live_release):
    address, recorder, _ = stack.node("node-a")
    stub, channel = raw_stub(stack, "inst-1", address)
    code = refused_code(lambda: stub.Forward(valid_request(live_release, "0" * 64), timeout=5))
    channel.close()
    assert code == grpc.StatusCode.PERMISSION_DENIED
    assert recorder.requests == []


@pytest.mark.parametrize("payloads", [[], [b"\0" * 100], [b"\0" * 25088, b"\0" * 25088]])
def test_wrong_tensor_counts_or_sizes_are_refused_at_the_node(stack, live_release, payloads):
    address, recorder, _ = stack.node("node-a")
    stub, channel = raw_stub(stack, "inst-1", address)
    code = refused_code(lambda: stub.Forward(make_request(live_release.manifest.release_id, payloads), timeout=5))
    channel.close()
    assert code == grpc.StatusCode.INVALID_ARGUMENT
    assert recorder.requests == []


def test_the_client_reports_a_refusal_instead_of_trying_another_node(stack, live_release):
    first, first_recorder, _ = stack.node("node-a")
    second, second_recorder, _ = stack.node("node-b")
    client = stack.client("inst-1", [first, second])
    other = ServedRelease(
        release_id="1" * 64,
        contract=live_release.manifest.contract,
        site_ids=SITES,
        worker_url=stack.worker.url,
    )
    manifest = ServingManifest(
        version=1,
        models=(ServedModel(model_name="other", criticality=stack.catalog.offers()[0].criticality, latest=other),),
    )
    stack.catalog.manifest = manifest
    with pytest.raises(Rejected) as refused:
        client.predict({"image": live_release.images[:1]})
    assert refused.value.code == grpc.StatusCode.PERMISSION_DENIED
    assert first_recorder.requests == second_recorder.requests == []


def test_a_certificate_from_another_authority_cannot_connect(stack, live_release, tmp_path):
    from serving.pki import create_authority, issue_device

    address, recorder, _ = stack.node("node-a")
    rogue = tmp_path / "rogue"
    create_authority(rogue)
    certificate, key = issue_device(rogue, "inst-1")
    channel = grpc.secure_channel(
        address,
        grpc.ssl_channel_credentials(
            root_certificates=(stack.authority / "ca.crt").read_bytes(),
            private_key=key.read_bytes(),
            certificate_chain=certificate.read_bytes(),
        ),
    )
    stub = rpc.InferenceStub(channel)
    code = refused_code(lambda: stub.Forward(valid_request(live_release), timeout=3))
    channel.close()
    assert code == grpc.StatusCode.UNAVAILABLE
    assert recorder.requests == []


def test_a_connection_without_a_certificate_is_refused(stack, live_release):
    address, recorder, _ = stack.node("node-a")
    channel = grpc.secure_channel(address, grpc.ssl_channel_credentials(root_certificates=(stack.authority / "ca.crt").read_bytes()))
    stub = rpc.InferenceStub(channel)
    code = refused_code(lambda: stub.Forward(valid_request(live_release), timeout=3))
    channel.close()
    assert code == grpc.StatusCode.UNAVAILABLE
    assert recorder.requests == []


def test_a_nodes_own_certificate_cannot_pass_as_a_hospital_device(stack, live_release):
    from serving.pki import issue_node

    address, recorder, _ = stack.node("node-a")
    certificate, key = issue_node(stack.authority, "inst-1", ["127.0.0.1"])
    channel = grpc.secure_channel(
        address,
        grpc.ssl_channel_credentials(
            root_certificates=(stack.authority / "ca.crt").read_bytes(),
            private_key=key.read_bytes(),
            certificate_chain=certificate.read_bytes(),
        ),
    )
    stub = rpc.InferenceStub(channel)
    code = refused_code(lambda: stub.Forward(valid_request(live_release), timeout=3))
    channel.close()
    assert code == grpc.StatusCode.UNAVAILABLE
    assert recorder.requests == []


def test_status_lists_only_the_releases_the_caller_may_use(stack):
    address, _, _ = stack.node("node-a")
    allowed, channel = raw_stub(stack, "inst-1", address)
    reply, call = allowed.Status.with_call(pb.StatusRequest(), timeout=5)
    channel.close()
    assert [(item.model_name, item.latest) for item in reply.releases] == [("pathmnist", True)]
    assert dict(call.trailing_metadata())[NODE_HEADER] == "node-a"
    stranger, channel = raw_stub(stack, STRANGER, address)
    assert list(stranger.Status(pb.StatusRequest(), timeout=5).releases) == []
    channel.close()


def test_a_dead_worker_makes_the_node_say_unavailable_and_the_client_report_not_answered(stack, live_release):
    address, _, _ = stack.node("node-a")
    client = stack.client("inst-1", [address])
    stack.worker.stop()
    with pytest.raises(NotAnswered):
        client.predict({"image": live_release.images[:1]}, deadline=3)


def test_the_client_fails_over_to_the_next_node_with_the_same_request_id(stack, live_release):
    first, _, first_server = stack.node("node-a")
    second, second_recorder, _ = stack.node("node-b")
    client = stack.client("inst-1", [first, second])
    first_server.stop(grace=0).wait()
    image = live_release.images[5:6]
    prediction = client.predict({"image": image}, deadline=5)
    assert (prediction.node, prediction.attempts) == ("node-b", 2)
    assert np.abs(prediction.outputs["probabilities"] - live_release.direct_probabilities("inst-1", image)).max() < 1e-3
    assert len(second_recorder.requests) == 1


def test_a_node_whose_worker_is_broken_is_skipped_for_the_next_node(stack, live_release):
    first, first_recorder, _ = stack.node("node-a")
    second, _, _ = stack.node("node-b")
    first_recorder.broken = True
    prediction = stack.client("inst-1", [first, second]).predict({"image": live_release.images[:1]})
    assert (prediction.node, prediction.attempts) == ("node-b", 2)


def test_a_slow_worker_ends_at_the_deadline_not_later(stack, live_release):
    address, recorder, _ = stack.node("node-a")
    recorder.delay = 3.0
    client = stack.client("inst-1", [address])
    started = time.monotonic()
    with pytest.raises(NotAnswered):
        client.predict({"image": live_release.images[:1]}, deadline=0.6)
    assert time.monotonic() - started < 1.5


def test_the_previous_release_is_served_only_until_its_handover_window_ends(stack, live_release):
    from datetime import UTC, datetime, timedelta

    now = datetime(2026, 12, 7, tzinfo=UTC)
    latest = stack.catalog.offers()[0].release
    previous = latest.model_copy(update={"release_id": "2" * 64})
    model = ServedModel(
        model_name="pathmnist",
        criticality=stack.catalog.offers()[0].criticality,
        latest=latest,
        previous=previous,
        previous_until=now + timedelta(hours=24),
    )
    manifest = ServingManifest(version=2, models=(model,))
    assert [offer.latest for offer in Catalog(manifest, lambda: now).offers()] == [True, False]
    assert [offer.latest for offer in Catalog(manifest, lambda: now + timedelta(hours=25)).offers()] == [True]
