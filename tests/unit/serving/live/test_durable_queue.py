"""The durable queue against real nodes: a request accepted while nothing can answer is answered when something
can, whether the outage was a node, a worker, or the client's own process dying; nothing is sent twice under a
different id; a refusal ends the request; the queue file holds references, not inputs."""

import json
import os
import socket
import stat
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from serving.client import DurableClient, QueuePolicy, RequestFailed
from serving.client.store import Store
from serving.contract import (
    RequestClass,
    ServedModel,
    ServedRelease,
    ServingManifest,
)

REPO = Path(__file__).resolve().parents[4]
FAST = QueuePolicy(
    backoff_start={RequestClass.URGENT: 0.05, RequestClass.ROUTINE: 0.05, RequestClass.BATCH: 0.05},
    backoff_cap={RequestClass.URGENT: 0.2, RequestClass.ROUTINE: 0.2, RequestClass.BATCH: 0.2},
    attempt_deadline=1.0,
    senders=2,
)


@pytest.fixture
def durable(stack, tmp_path):
    opened = []

    def build(nodes, policy=FAST, alerts=None):
        client = stack.client("inst-1", nodes)
        queue = DurableClient(
            client,
            tmp_path / "queue.sqlite",
            policy,
            on_alert=(lambda *event: alerts.append(event)) if alerts is not None else None,
        )
        opened.append(queue)
        return queue

    yield build
    for queue in opened:
        queue.close()


@pytest.fixture
def files(live_release, tmp_path):
    folder = tmp_path / "hospital-storage"
    folder.mkdir()

    def save(count: int) -> list[dict[str, Path]]:
        found = []
        for index in range(count):
            path = folder / f"image-{index}.npy"
            np.save(path, live_release.images[index : index + 1])
            found.append({"image": path})
        return found

    return save


def direct(live_release, index):
    return live_release.direct_probabilities("inst-1", live_release.images[index : index + 1])


def served(prediction):
    return next(iter(prediction.outputs.values()))


def wait_until(condition, timeout=15.0):
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.02)


def test_requests_accepted_while_every_node_is_down_are_answered_when_one_returns(stack, live_release, durable, files, tmp_path):
    address, _, server = stack.node("node-a")
    server.stop(grace=0).wait()
    queue = durable([address])

    started = time.monotonic()
    tickets = [queue.submit(refs) for refs in files(4)]
    accepted_in = time.monotonic() - started
    wait_until(lambda: all(queue.status(ticket).attempts >= 2 for ticket in tickets))

    assert accepted_in < 1.0, "accepting a request must not wait for a node"
    assert queue.waiting() == 4
    assert all(queue.status(ticket).state in ("pending", "sending") for ticket in tickets)

    _, recorder, _ = stack.node("node-a-again", address=address)
    predictions = [queue.result(ticket, wait=20) for ticket in tickets]

    for index, prediction in enumerate(predictions):
        assert prediction is not None, f"request {index} never finished"
        assert np.abs(served(prediction) - direct(live_release, index)).max() < 1e-3
        assert prediction.queued_for > 0
    assert {request.request_id for request in recorder.requests} == set(tickets)
    assert queue.waiting() == 0


def test_every_attempt_for_a_request_carries_the_same_id_even_when_the_worker_is_what_failed(
    stack, live_release, durable, files
):
    address, recorder, _ = stack.node("node-a")
    recorder.broken = True
    queue = durable([address])
    ticket = queue.submit(files(1)[0])

    wait_until(lambda: len(recorder.requests) >= 3)
    recorder.broken = False
    prediction = queue.result(ticket, wait=20)

    assert prediction is not None
    assert np.abs(served(prediction) - direct(live_release, 0)).max() < 1e-3
    assert {request.request_id for request in recorder.requests} == {ticket}
    assert len(recorder.requests) >= 4


def test_a_client_process_that_dies_after_accepting_requests_loses_none_of_them(stack, live_release, files, tmp_path):
    dead = f"127.0.0.1:{free_port()}"  # nothing is listening
    queue_file = tmp_path / "queue.sqlite"
    refs = files(3)
    credentials = stack.credentials("inst-1")
    script = """
import json, os, sys, time
from pathlib import Path
from serving.client import DurableClient, InferenceClient, QueuePolicy, Credentials
from serving.contract import RequestClass
spec = json.loads(sys.argv[1])
client = InferenceClient(Path(spec["release"]), "inst-1", "tile", "tissue-class", [spec["node"]],
                         Credentials(Path(spec["ca"]), Path(spec["cert"]), Path(spec["key"])))
queue = DurableClient(client, Path(spec["queue"]), QueuePolicy(attempt_deadline=0.3, senders=2))
tickets = [queue.submit({"image": Path(p)}) for p in spec["images"]]
time.sleep(0.8)  # senders have tried and failed at least once
print(json.dumps(tickets), flush=True)
os._exit(9)  # no close, no cleanup: the process just stops
"""
    spec = {
        "release": str(live_release.folder),
        "node": dead,
        "ca": str(credentials.authority),
        "cert": str(credentials.certificate),
        "key": str(credentials.key),
        "queue": str(queue_file),
        "images": [str(ref["image"]) for ref in refs],
    }
    crashed = subprocess.run(
        [sys.executable, "-c", script, json.dumps(spec)],
        cwd=REPO,
        env={**os.environ, "PYTHONPATH": str(REPO)},
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert crashed.returncode == 9, crashed.stderr
    tickets = json.loads(crashed.stdout.strip().splitlines()[-1])
    left_behind = Store(queue_file)
    assert sorted(left_behind.tickets("inst-1", live_release.manifest.release_id)) == sorted(tickets)
    left_behind.close()

    address, recorder, _ = stack.node("node-a")
    revived = DurableClient(stack.client("inst-1", [address]), queue_file, FAST)
    try:
        predictions = [revived.result(ticket, wait=30) for ticket in tickets]
    finally:
        revived.close()

    for index, prediction in enumerate(predictions):
        assert prediction is not None, f"request {index} was lost"
        assert np.abs(served(prediction) - direct(live_release, index)).max() < 1e-3
    assert {request.request_id for request in recorder.requests} == set(tickets)


def test_a_request_the_node_refuses_ends_at_once_is_reported_and_is_not_retried(stack, live_release, durable, files):
    address, recorder, _ = stack.node("node-a")
    other = ServedRelease(
        release_id="1" * 64,
        contract=live_release.manifest.contract,
        site_ids=("inst-1", "inst-2"),
        worker_url=stack.worker.url,
    )
    stack.catalog.manifest = ServingManifest(
        version=1,
        models=(ServedModel(model_name="other", criticality=stack.catalog.offers()[0].criticality, latest=other),),
    )
    alerts: list = []
    queue = durable([address], alerts=alerts)
    ticket = queue.submit(files(1)[0], RequestClass.URGENT)

    with pytest.raises(RequestFailed, match="PERMISSION_DENIED"):
        while queue.result(ticket, wait=0.2) is None:
            pass

    assert recorder.requests == []
    assert [(event[0], event[1]) for event in alerts] == [(ticket, RequestClass.URGENT)]
    assert "PERMISSION_DENIED" in alerts[0][2]


def test_the_queue_file_holds_references_and_nothing_of_the_input_or_the_cut(stack, live_release, durable, files, tmp_path):
    address, _, server = stack.node("node-a")
    server.stop(grace=0).wait()
    queue = durable([address])
    refs = files(2)
    for ref in refs:
        queue.submit(ref)
    wait_until(lambda: queue.waiting() == 2)

    # SQLite locks the shared-memory index on Windows. Rows live in the database and WAL.
    contents = b"".join(
        path.read_bytes() for path in tmp_path.glob("queue.sqlite*") if path.name != "queue.sqlite-shm"
    )

    assert live_release.images[0].tobytes() not in contents
    assert live_release.images[1].tobytes() not in contents
    assert json.dumps(str(refs[0]["image"].resolve())).encode() in contents
    if os.name == "posix":
        modes = [stat.S_IMODE(path.stat().st_mode) for path in tmp_path.glob("queue.sqlite*")]
        assert all(mode & 0o077 == 0 for mode in modes)


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]
