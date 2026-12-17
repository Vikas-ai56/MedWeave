"""Batch inference in the control plane, run against a live node and worker: every image gets a row whose answer
matches the unsplit model, the metrics agree with the rows, refusals, unreachable nodes and cancellation end a
job cleanly, and the inputs (PathMNIST-style `.npz`, uploaded images with a label CSV) are read as documented."""

import base64
import io
import time

import numpy as np
import pytest
from PIL import Image

from control_plane.batch_inference import BatchInputError, BatchJobs, load_batch
from serving.contract import ServedModel, ServedRelease, ServingManifest
from tests.unit.serving.live.conftest import free_port


def wait(jobs: BatchJobs, job_id: str, seconds: float = 30.0) -> dict:
    give_up = time.monotonic() + seconds
    while (snapshot := jobs.snapshot(job_id, with_rows=True))["status"] == "running":
        assert time.monotonic() < give_up, "batch job never finished"
        time.sleep(0.05)
    return snapshot


def npz_of(images: np.ndarray, labels: np.ndarray | None = None) -> str:
    stream = io.BytesIO()
    if labels is None:
        np.savez(stream, images=images)
    else:
        np.savez(stream, test_images=images, test_labels=labels.reshape(-1, 1))
    return base64.b64encode(stream.getvalue()).decode()


def png_of(image: np.ndarray) -> str:
    stream = io.BytesIO()
    Image.fromarray(image).save(stream, format="PNG")
    return "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode()


@pytest.fixture
def events() -> list[tuple[str, dict]]:
    return []


@pytest.fixture
def jobs(events) -> BatchJobs:
    return BatchJobs(lambda kind, payload: events.append((kind, payload)))


def test_every_image_is_answered_as_the_unsplit_model_answers_and_the_metrics_agree(stack, jobs, events):
    address, _, _ = stack.node("node-a")
    client = stack.client("inst-1", [address])
    images = stack.release.images
    labels = np.arange(len(images)) % 9
    batch = load_batch(client, source="npz", npz_base64=npz_of(images, labels), count=len(images))
    started = jobs.start(client, batch, site_id="inst-1", model_name="pathmnist", request_class="batch", concurrency=4)
    job = wait(jobs, started["job_id"])

    assert job["status"] == "done"
    rows, metrics = job["rows"], job["metrics"]
    assert [row["index"] for row in rows] == list(range(len(images)))
    assert all(row["outcome"] == "answered" for row in rows)
    for row, image in zip(rows, images, strict=True):
        direct = stack.release.direct_probabilities("inst-1", image[None])[0]
        assert row["prediction"] == job["class_names"][int(direct.argmax())]
        assert row["confidence"] == pytest.approx(float(direct.max()), abs=1e-3)
    assert metrics["answered"] == metrics["total"] == len(images)
    assert sum(metrics["predictions"].values()) == len(images)
    assert metrics["by_class"]["batch"]["answered"] == len(images)
    quality = metrics["quality"]
    assert quality["labelled"] == len(images)
    expected = np.zeros((9, 9), dtype=int)
    for row in rows:
        expected[job["class_names"].index(row["truth"]), job["class_names"].index(row["prediction"])] += 1
    assert quality["confusion"] == expected.tolist()
    assert quality["correct"] == sum(row["correct"] for row in rows)
    assert quality["accuracy"] == pytest.approx(quality["correct"] / len(images), abs=1e-4)
    assert metrics["tensor_bytes_sent"] == len(images) * sum(spec.nbytes for spec in client.manifest.contract.inputs)
    kinds = [kind for kind, _ in events]
    assert kinds[0] == "batch_started" and kinds[-1] == "batch_complete" and "batch_progress" in kinds


def test_a_hospital_without_access_gets_every_image_refused_and_no_quality(stack, jobs):
    address, _, _ = stack.node("node-a")
    served = stack.catalog.offers()[0]
    stack.catalog.manifest = ServingManifest(
        version=2,
        models=(
            ServedModel(
                model_name="pathmnist",
                criticality=served.criticality,
                latest=ServedRelease(
                    release_id=stack.release.manifest.release_id,
                    contract=stack.release.manifest.contract,
                    site_ids=("inst-1",),
                    worker_url=stack.worker.url,
                ),
            ),
        ),
    )
    client = stack.client("inst-2", [address])
    batch = load_batch(client, source="npz", npz_base64=npz_of(stack.release.images[:4], np.zeros(4)), count=4)
    job = wait(jobs, jobs.start(client, batch, site_id="inst-2", model_name="pathmnist", request_class="batch", concurrency=2)["job_id"])

    assert job["status"] == "done"
    assert {row["outcome"] for row in job["rows"]} == {"refused"}
    assert job["metrics"]["refused"] == 4 and job["metrics"]["answered"] == 0
    assert job["metrics"]["quality"] is None
    assert job["metrics"]["tensor_bytes_sent"] == job["metrics"]["tensor_bytes_received"] == 0


def test_an_unreachable_node_leaves_images_unanswered_without_failing_the_job(stack, jobs):
    client = stack.client("inst-1", [f"127.0.0.1:{free_port()}"])
    batch = load_batch(client, source="npz", npz_base64=npz_of(stack.release.images[:3]), count=3)
    started = jobs.start(
        client, batch, site_id="inst-1", model_name="pathmnist", request_class="routine", concurrency=3, deadline=0.5
    )
    job = wait(jobs, started["job_id"])

    assert job["status"] == "done"
    assert job["metrics"]["unanswered"] == 3
    assert all(row["truth"] is None for row in job["rows"])


def test_a_mixed_batch_asks_every_class_and_a_hospital_capped_at_routine_is_served_as_routine(stack, jobs):
    address, _, _ = stack.node("node-a")
    client = stack.client("inst-2", [address])
    images = np.concatenate([stack.release.images] * 2)
    batch = load_batch(client, source="npz", npz_base64=npz_of(images), count=len(images))
    job = wait(jobs, jobs.start(client, batch, site_id="inst-2", model_name="pathmnist", request_class="mixed", concurrency=4)["job_id"])

    assert set(job["metrics"]["by_class"]) == {"urgent", "routine", "batch"}
    urgent = [row for row in job["rows"] if row["asked_class"] == "urgent"]
    assert urgent and all(row["served_class"] == "routine" for row in urgent)


def test_cancelling_stops_the_job_and_the_rest_are_skipped(stack, jobs):
    address, _, _ = stack.node("node-a")
    client = stack.client("inst-1", [address])
    images = np.concatenate([stack.release.images] * 20)
    batch = load_batch(client, source="npz", npz_base64=npz_of(images), count=len(images))
    started = jobs.start(client, batch, site_id="inst-1", model_name="pathmnist", request_class="batch", concurrency=1)
    jobs.cancel(started["job_id"])
    job = wait(jobs, started["job_id"])

    assert job["status"] == "cancelled"
    metrics = job["metrics"]
    assert metrics["skipped"] > 0
    assert metrics["answered"] + metrics["skipped"] == len(images)


def test_uploaded_images_are_resized_and_labelled_by_class_name_or_number(stack):
    address, _, _ = stack.node("node-a")
    client = stack.client("inst-1", [address])
    big = np.full((56, 40, 3), 200, dtype=np.uint8)
    uploads = [("a.png", png_of(big)), ("b.png", png_of(stack.release.images[0])), ("c.png", png_of(big))]
    names = client.plugs.tail_card.labels["probabilities"]
    batch = load_batch(client, source="upload", uploads=uploads, labels_csv=f"file,label\na.png,{names[4]}\nb.png,7\n")

    assert batch.images.shape == (3, 28, 28, 3)
    assert batch.truths == (4, 7, None)
    with pytest.raises(BatchInputError, match="not one of the model's classes"):
        load_batch(client, source="upload", uploads=uploads, labels_csv="a.png,kidney stone\n")
    with pytest.raises(BatchInputError, match="not a readable image"):
        load_batch(client, source="upload", uploads=[("x.png", "bm90IGFuIGltYWdl")])
    with pytest.raises(BatchInputError, match="class numbers from 0 to 8"):
        load_batch(client, source="npz", npz_base64=npz_of(stack.release.images[:2], np.array([0, 9])), count=2)
