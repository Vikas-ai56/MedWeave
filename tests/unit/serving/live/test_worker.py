"""The Backbone worker serves exactly one release, refuses everything else, and computes what PyTorch computes."""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from serving.artifacts import ModelFileError, read_backbone, read_release
from serving.wire import inference_pb2 as pb
from serving.wire.messages import make_request
from serving.wire.tensor_bytes import from_bytes, to_bytes
from serving.worker import create_app


@pytest.fixture(scope="module")
def client(live_release):
    return TestClient(create_app(live_release.folder))


def cut_tensor(live_release, site="inst-1", index=0):
    contract = live_release.manifest.contract
    head = live_release.direct[f"{site}/head"]
    import torch

    with torch.inference_mode():
        features = head(torch.from_numpy(live_release.images[index : index + 1])).numpy()
    return features, to_bytes({contract.inputs[0].name: features}, contract.inputs)


def post(client, request):
    return client.post("/v1/forward", content=request.SerializeToString())


def test_a_request_for_the_served_release_gets_the_backbones_output(client, live_release):
    import torch

    features, payloads = cut_tensor(live_release)
    request = make_request(live_release.manifest.release_id, payloads)
    response = post(client, request)
    reply = pb.ForwardReply.FromString(response.content)
    served = from_bytes(reply.tensors, live_release.manifest.contract.outputs)["backbone_output"]
    with torch.inference_mode():
        direct = live_release.direct["backbone"](torch.from_numpy(features)).numpy()
    assert response.status_code == 200
    assert (reply.request_id, reply.release_id) == (request.request_id, request.release_id)
    assert np.abs(served - direct).max() < 1e-3


def test_a_request_for_another_release_is_refused(client, live_release):
    _, payloads = cut_tensor(live_release)
    response = post(client, make_request("0" * 64, payloads))
    assert response.status_code == 409


@pytest.mark.parametrize("payloads", [[], [b"\0" * 10], [b"\0" * 25088, b"\0" * 25088]])
def test_a_wrong_number_or_size_of_tensors_is_refused(client, live_release, payloads):
    response = post(client, make_request(live_release.manifest.release_id, payloads))
    assert response.status_code == 400


def test_bytes_that_are_not_a_request_are_refused(client):
    assert client.post("/v1/forward", content=b"\xff\xff\xff").status_code == 400


def test_status_reports_the_release_and_counts_served_requests(client, live_release):
    before = client.get("/v1/status").json()
    _, payloads = cut_tensor(live_release)
    post(client, make_request(live_release.manifest.release_id, payloads))
    after = client.get("/v1/status").json()
    assert after["ready"] is True
    assert after["release_id"] == live_release.manifest.release_id
    assert (after["served"], after["active"]) == (before["served"] + 1, 0)


def test_the_worker_does_not_start_with_a_backbone_that_does_not_match_its_card(live_release, tmp_path):
    folder = tmp_path / "release"
    folder.mkdir()
    for name in ("release.json",):
        (folder / name).write_bytes((live_release.folder / name).read_bytes())
    (folder / "backbone.onnx").write_bytes((live_release.folder / "backbone.onnx").read_bytes() + b"\0")
    with pytest.raises(ModelFileError, match="SHA-256"):
        create_app(folder)


def test_a_manifest_whose_cards_were_edited_is_refused(live_release, tmp_path):
    text = (live_release.folder / "release.json").read_text()
    edited = text.replace('"model_name": "pathmnist"', '"model_name": "other"', 1)
    (tmp_path / "release.json").write_text(edited)
    with pytest.raises(ModelFileError, match="its cards give"):
        read_release(tmp_path)


def test_reading_the_backbone_from_the_folder_gives_a_runner_of_the_contract(live_release):
    runner = read_backbone(live_release.folder, live_release.manifest)
    assert runner.inputs == live_release.manifest.contract.inputs


def test_status_says_how_many_requests_the_worker_may_run_at_once(client, live_release):
    status = client.get("/v1/status").json()
    assert status["max_batch"] == 8
    assert {"runs", "largest_batch"} <= set(status)


def test_a_worker_whose_grouped_answers_differ_from_one_by_one_does_not_start():
    from serving.contract import DType, TensorSpec
    from serving.worker.app import WorkerStartError, self_test

    spec = (TensorSpec(name="x", dtype=DType.FLOAT32, shape=(1, 3)),)

    class Mixes:
        inputs = outputs = spec

        def run(self, arrays):
            x = arrays["x"] * 2
            return {"x": x[::-1] if len(x) > 1 else x}  # a group's rows come back in the wrong order

    with pytest.raises(WorkerStartError, match="together give different numbers"):
        self_test(Mixes(), max_batch=4)
    self_test(Mixes(), max_batch=1)
