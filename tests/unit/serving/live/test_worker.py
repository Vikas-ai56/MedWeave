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


def test_worker_key_is_required_when_configured(live_release):
    protected = TestClient(create_app(live_release.folder, worker_key="secret"))
    _, payloads = cut_tensor(live_release)
    request = make_request(live_release.manifest.release_id, payloads)
    assert post(protected, request).status_code == 401
    assert protected.post(
        "/v1/forward",
        content=request.SerializeToString(),
        headers={"X-MedWeave-Worker-Key": "secret"},
    ).status_code == 200


def test_worker_refuses_oversized_http_body(client, live_release):
    body = b"x" * (sum(spec.nbytes for spec in live_release.manifest.contract.inputs) + 1025)
    assert client.post("/v1/forward", content=body).status_code == 400


def test_status_reports_the_release_and_counts_served_requests(client, live_release):
    before = client.get("/v1/status").json()
    _, payloads = cut_tensor(live_release)
    post(client, make_request(live_release.manifest.release_id, payloads))
    after = client.get("/v1/status").json()
    assert after["ready"] is True
    assert after["release_id"] == live_release.manifest.release_id
    assert (after["served"], after["active"]) == (before["served"] + 1, 0)


def test_healthz_reports_ready_only_for_the_loaded_release(client, live_release):
    response = client.get("/healthz")
    assert response.status_code == 200
    assert response.json() == {"ready": True, "release_id": live_release.manifest.release_id}


def test_one_ec2_worker_serves_current_and_outgoing_installed_releases(live_release, tmp_path):
    import shutil

    from serving.contract import release_id as make_release_id
    from serving.worker import create_multi_app

    store = tmp_path / "releases"
    first = store / live_release.manifest.release_id
    first.parent.mkdir()
    shutil.copytree(live_release.folder, first)
    model = live_release.manifest.model.model_copy(update={"model_name": "generic-model"})
    backbone = live_release.manifest.backbone.model_copy(update={"model_name": "generic-model"})
    second_id = make_release_id(model, live_release.manifest.contract, backbone, live_release.manifest.heads, live_release.manifest.tails)
    second = store / second_id
    shutil.copytree(live_release.folder, second)
    alternate = live_release.manifest.model_copy(update={"release_id": second_id, "model": model, "backbone": backbone})
    (second / "release.json").write_text(alternate.model_dump_json())

    with TestClient(create_multi_app(store, worker_key="shared-secret")) as client:
        health = client.get("/healthz").json()
        assert health["release_ids"] == sorted([live_release.manifest.release_id, second_id])
        _, payloads = cut_tensor(live_release)
        for release in (live_release.manifest.release_id, second_id):
            request = make_request(release, payloads)
            response = client.post(
                "/v1/forward",
                content=request.SerializeToString(),
                headers={"X-MedWeave-Worker-Key": "shared-secret"},
            )
            reply = pb.ForwardReply.FromString(response.content)
            assert response.status_code == 200
            assert reply.release_id == release


def test_release_smoke_verifier_runs_all_packaged_cases_against_the_live_worker(live_release, monkeypatch):
    from fastapi.testclient import TestClient

    from serving.release import verify as verify_module

    app_client = TestClient(create_app(live_release.folder, worker_key="secret"))

    class LocalHttpClient:
        def __init__(self, **_):
            self.headers = {"X-MedWeave-Worker-Key": "secret"}

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return None

        def get(self, path):
            return app_client.get(path, headers=self.headers)

        def post(self, path, **kwargs):
            return app_client.post(path, headers={**self.headers, **kwargs.pop("headers", {})}, **kwargs)

    monkeypatch.setattr(verify_module.httpx, "Client", LocalHttpClient)
    verify_module.verify_worker(live_release.folder, "http://local-worker", worker_key="secret")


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
