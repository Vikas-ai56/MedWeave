"""Requests that reach a worker together are run together, and every caller still gets its own answer."""

import threading
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import numpy as np
import pytest
import torch

from serving.artifacts.onnx_runner import OnnxRunner
from serving.node import Policy
from serving.wire import inference_pb2 as pb
from serving.wire.messages import make_request
from serving.wire.tensor_bytes import from_bytes, to_bytes

ROUNDS = 6


@pytest.fixture(autouse=True)
def slow_backbone(monkeypatch):
    """The real Backbone takes 0.1 ms, and here the worker and its callers share one interpreter, so requests
    rarely meet it busy. Making a grouped-capable Backbone take 20 ms makes them pile up, as they would behind
    a heavier model, so grouping is certain to happen and is what is being checked."""
    original = OnnxRunner.run

    def slow(self, arrays):
        if self.max_batch > 1:
            time.sleep(0.02)
        return original(self, arrays)

    monkeypatch.setattr(OnnxRunner, "run", slow)


def worker_status(stack):
    return httpx.get(f"{stack.worker.url}/v1/status").json()


def test_concurrent_cut_tensors_each_get_their_own_backbone_answer(stack, live_release):
    contract = live_release.manifest.contract
    head, backbone = live_release.direct["inst-1/head"], live_release.direct["backbone"]
    with torch.inference_mode():
        cuts = [head(torch.from_numpy(image[None])).numpy() for image in live_release.images[:12]]
        expected = [backbone(torch.from_numpy(cut)).numpy() for cut in cuts]

    def ask(index: int) -> np.ndarray:
        request = make_request(live_release.manifest.release_id, to_bytes({contract.inputs[0].name: cuts[index]}, contract.inputs))
        response = httpx.post(f"{stack.worker.url}/v1/forward", content=request.SerializeToString(), timeout=10)
        reply = pb.ForwardReply.FromString(response.content)
        assert reply.request_id == request.request_id
        return from_bytes(reply.tensors, contract.outputs)["backbone_output"]

    grouped = False
    for _ in range(ROUNDS):
        barrier = threading.Barrier(12)
        with ThreadPoolExecutor(12) as pool:
            answers = list(pool.map(lambda index, barrier=barrier: (barrier.wait(), ask(index))[1], range(12)))
        for index, answer in enumerate(answers):
            assert np.abs(answer - expected[index]).max() < 1e-3, f"request {index} got another request's answer"
        grouped = worker_status(stack)["largest_batch"] > 1
        if grouped:
            break

    assert grouped, "twelve simultaneous requests were never run together"
    assert worker_status(stack)["largest_batch"] <= 8


def test_predictions_through_a_node_stay_correct_when_the_worker_groups_them(stack, live_release):
    address, _, _ = stack.node("grouping-node", Policy(capacity=12, max_queue=32))
    client = stack.client("inst-1", [address])
    inputs = [{"image": live_release.images[index : index + 1]} for index in range(12)]
    input_name = client.plugs.head_card.inputs[0].name

    def predict(index: int):
        return client.predict({input_name: inputs[index]["image"]})

    grouped = False
    for _ in range(ROUNDS):
        with ThreadPoolExecutor(12) as pool:
            predictions = list(pool.map(predict, range(12)))
        for index, prediction in enumerate(predictions):
            direct = live_release.direct_probabilities("inst-1", live_release.images[index : index + 1])
            served = next(iter(prediction.outputs.values()))
            assert np.abs(served - direct).max() < 1e-3, f"image {index}"
        grouped = worker_status(stack)["largest_batch"] > 1
        if grouped:
            break

    assert grouped, "twelve simultaneous predictions never shared a model run"
