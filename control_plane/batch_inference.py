"""Batch inference for the control plane. A job runs many images through the split chain on the machine that acts as
the hospital PC: each image is resized to the Head's input and sent as its own request in the job's request class
(or a fixed mix of urgent, routine and batch), several in flight at once, and every prediction is kept. Only cut
tensors leave the machine.

A job's report has one row per image and the batch metrics: answered, refused, unanswered and failed counts,
images per second, end-to-end latency percentiles overall and per asked class, which node served how many, the
predicted-class counts and low-confidence answers, the image bytes that stayed and the tensor bytes of answered
images, and, when true labels are given, accuracy, balanced accuracy, precision and recall per class and the
confusion matrix (rows are the true class). Quality is measured over answered, labelled images only.

Inputs come from the PathMNIST test set (with its labels), uploaded image files with an optional `file,label`
CSV (a row counts only when its first cell names an uploaded file, so a header row is skipped and every other row
must carry a class number or name), or an uploaded `.npz` with `test_images` or `images` and optional
`test_labels` or `labels`. Jobs live in memory, the newest `KEPT_JOBS` are kept, and a job can be cancelled
between images."""

from __future__ import annotations

import base64
import binascii
import csv
import io
import threading
import time
import uuid
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

import grpc
import numpy as np
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

from institution_data.provision import dataset_dir, default_data_dir
from serving.client import InferenceClient, NotAnswered, Rejected
from serving.client.client import InvalidOutput
from serving.contract import RequestClass

MAX_IMAGES = 1000
MAX_CONCURRENCY = 16
LOW_CONFIDENCE = 0.5
KEPT_JOBS = 8
PROGRESS_STEPS = 20
MIXED_SHARES = ((RequestClass.URGENT, 20), (RequestClass.ROUTINE, 30), (RequestClass.BATCH, 50))
PATHMNIST_FILES = (
    Path("/opt/medweave/site/data/pathmnist/pathmnist.npz"),
    Path("/opt/medweave/control-plane/sample_test.npz"),
)
IMAGE_KEYS = ("test_images", "images")
LABEL_KEYS = ("test_labels", "labels")
JOB_ERRORS = (RuntimeError, ValueError, OSError, KeyError, TypeError, grpc.RpcError)

ClassChoice = Literal["urgent", "routine", "batch", "mixed"]
Outcome = Literal["answered", "refused", "unanswered", "failed", "skipped"]


class BatchInputError(ValueError):
    """The images or labels given for a batch cannot be used."""


class BatchInput(BaseModel):
    model_config = {"arbitrary_types_allowed": True}

    images: np.ndarray
    names: tuple[str, ...]
    truths: tuple[int | None, ...]
    source: str


class Latency(BaseModel):
    count: int
    p50_ms: float | None = None
    p95_ms: float | None = None
    p99_ms: float | None = None
    mean_ms: float | None = None
    min_ms: float | None = None
    max_ms: float | None = None


class ClassTiming(BaseModel):
    asked: int
    answered: int
    latency: Latency


class ClassScore(BaseModel):
    name: str
    support: int
    predicted: int
    correct: int
    precision: float | None
    recall: float | None


class Quality(BaseModel):
    labelled: int
    correct: int
    accuracy: float
    balanced_accuracy: float
    classes: list[ClassScore]
    confusion: list[list[int]]


class BatchMetrics(BaseModel):
    total: int
    answered: int
    refused: int
    unanswered: int
    failed: int
    skipped: int
    elapsed_s: float
    images_per_s: float
    latency: Latency
    by_class: dict[str, ClassTiming]
    served_by: dict[str, int]
    forwarded: int
    predictions: dict[str, int]
    mean_confidence: float | None
    low_confidence: int
    image_bytes_kept: int
    tensor_bytes_sent: int
    tensor_bytes_received: int
    quality: Quality | None


class BatchRow(BaseModel):
    index: int
    name: str
    asked_class: str
    outcome: Outcome
    thumbnail: str
    prediction: str | None = None
    confidence: float | None = None
    truth: str | None = None
    correct: bool | None = None
    latency_ms: float | None = None
    served_class: str | None = None
    node: str | None = None
    served_by: str | None = None
    forwarded: bool = False
    attempts: int = 0
    reason: str | None = None


class BatchProgress(BaseModel):
    done: int
    answered: int
    not_answered: int
    labelled: int
    correct: int


class BatchJob(BaseModel):
    job_id: str
    site_id: str
    model_name: str
    release_id: str
    source: str
    request_class: ClassChoice
    concurrency: int
    status: Literal["running", "done", "cancelled", "failed"]
    total: int
    progress: BatchProgress
    class_names: list[str]
    started_at: float
    finished_at: float | None = None
    error: str | None = None
    metrics: BatchMetrics | None = None
    rows: list[BatchRow] | None = None


def decode_image(data: str, height: int, width: int) -> np.ndarray:
    try:
        raw = base64.b64decode(data.split(",", 1)[-1].strip(), validate=True)
        picture = Image.open(io.BytesIO(raw)).convert("RGB").resize((width, height), Image.Resampling.BILINEAR)
    except (binascii.Error, UnidentifiedImageError, OSError) as error:
        raise BatchInputError(f"not a readable image: {error}") from error
    return np.asarray(picture, dtype=np.uint8)


def read_archive(archive: np.lib.npyio.NpzFile, start: int, count: int) -> tuple[np.ndarray, np.ndarray | None]:
    image_key = next((key for key in IMAGE_KEYS if key in archive.files), None)
    if image_key is None:
        raise BatchInputError(f"the .npz has none of {IMAGE_KEYS}")
    images = archive[image_key]
    if start >= len(images):
        raise BatchInputError(f"start {start} is past the {len(images)} images in the file")
    chosen = slice(start, min(start + count, len(images)))
    label_key = next((key for key in LABEL_KEYS if key in archive.files), None)
    labels = np.asarray(archive[label_key]).reshape(len(images), -1)[chosen, 0] if label_key else None
    return np.asarray(images[chosen]), labels


def pathmnist_file() -> Path:
    candidates = (*PATHMNIST_FILES, dataset_dir(default_data_dir()) / "pathmnist.npz")
    found = next((path for path in candidates if path.is_file()), None)
    if found is None:
        raise BatchInputError("the PathMNIST test set is not on this machine")
    return found


def match_class(label: str, class_names: Sequence[str]) -> int:
    text = label.strip()
    if text.isdigit() and int(text) < len(class_names):
        return int(text)
    lowered = [name.lower() for name in class_names]
    if text.lower() in lowered:
        return lowered.index(text.lower())
    raise BatchInputError(f"label {text!r} is not one of the model's classes")


def parse_labels(text: str, names: Sequence[str], class_names: Sequence[str]) -> tuple[int | None, ...]:
    uploaded = set(names)
    labels = {
        row[0].strip(): match_class(row[1], class_names)
        for row in csv.reader(io.StringIO(text))
        if len(row) >= 2 and row[0].strip() in uploaded
    }
    return tuple(labels.get(name) for name in names)


def fit_images(images: np.ndarray, height: int, width: int) -> np.ndarray:
    if images.ndim == 3:
        images = np.repeat(images[..., None], 3, axis=-1)
    if images.ndim != 4 or images.shape[-1] != 3:
        raise BatchInputError(f"images must be [N, H, W, 3] or [N, H, W], got {list(images.shape)}")
    if images.shape[1:3] == (height, width):
        return images.astype(np.uint8)
    return np.stack(
        [
            np.asarray(Image.fromarray(image.astype(np.uint8)).resize((width, height), Image.Resampling.BILINEAR))
            for image in images
        ]
    )


def checked_truths(labels: np.ndarray | None, count: int, classes: int) -> tuple[int | None, ...]:
    if labels is None:
        return (None,) * count
    values = [int(value) for value in labels]
    if any(not 0 <= value < classes for value in values):
        raise BatchInputError(f"labels must be class numbers from 0 to {classes - 1}")
    return tuple(values)


def head_size(client: InferenceClient) -> tuple[str, int, int]:
    spec = client.plugs.head_card.inputs[0]
    if len(spec.shape) != 4 or spec.shape[-1] != 3 or spec.dtype != "uint8":
        raise BatchInputError("this model's Head does not take RGB images")
    return spec.name, spec.shape[1], spec.shape[2]


def class_names_of(client: InferenceClient) -> tuple[str, ...]:
    output = client.plugs.tail_card.outputs[0]
    return client.plugs.tail_card.labels.get(output.name) or tuple(str(index) for index in range(output.shape[-1]))


def load_batch(
    client: InferenceClient,
    *,
    source: Literal["pathmnist", "upload", "npz"],
    start: int = 0,
    count: int = 100,
    uploads: Sequence[tuple[str, str]] = (),
    labels_csv: str | None = None,
    npz_base64: str | None = None,
) -> BatchInput:
    _, height, width = head_size(client)
    classes = len(class_names_of(client))
    count = max(1, min(count, MAX_IMAGES))
    if source == "upload":
        if not uploads:
            raise BatchInputError("no images were uploaded")
        if len(uploads) > MAX_IMAGES:
            raise BatchInputError(f"at most {MAX_IMAGES} images per batch")
        names = tuple(name for name, _ in uploads)
        images = np.stack([decode_image(data, height, width) for _, data in uploads])
        truths = parse_labels(labels_csv, names, class_names_of(client)) if labels_csv else (None,) * len(names)
        return BatchInput(images=images, names=names, truths=truths, source="upload")
    if source == "npz":
        if not npz_base64:
            raise BatchInputError("no .npz was uploaded")
        try:
            raw = base64.b64decode(npz_base64.split(",", 1)[-1].strip(), validate=True)
            with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
                images, labels = read_archive(archive, start, count)
        except (binascii.Error, ValueError, OSError) as error:
            raise BatchInputError(f"not a readable .npz: {error}") from error
        label = "uploaded .npz"
    else:
        with np.load(pathmnist_file(), allow_pickle=False) as archive:
            images, labels = read_archive(archive, start, count)
        label = "PathMNIST test set"
    fitted = fit_images(images, height, width)
    names = tuple(f"#{start + offset}" for offset in range(len(fitted)))
    return BatchInput(images=fitted, names=names, truths=checked_truths(labels, len(fitted), classes), source=label)


def thumbnail(image: np.ndarray) -> str:
    stream = io.BytesIO()
    Image.fromarray(image).save(stream, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode()


def asked_class(choice: ClassChoice, index: int) -> RequestClass:
    if choice != "mixed":
        return RequestClass(choice)
    slot = (index * 37) % 100
    bound = 0
    for request_class, share in MIXED_SHARES:
        bound += share
        if slot < bound:
            return request_class
    return RequestClass.BATCH


def latency_of(values: Sequence[float]) -> Latency:
    if not values:
        return Latency(count=0)
    array = np.asarray(values, dtype=float)
    return Latency(
        count=len(values),
        p50_ms=round(float(np.percentile(array, 50)), 2),
        p95_ms=round(float(np.percentile(array, 95)), 2),
        p99_ms=round(float(np.percentile(array, 99)), 2),
        mean_ms=round(float(array.mean()), 2),
        min_ms=round(float(array.min()), 2),
        max_ms=round(float(array.max()), 2),
    )


def quality_of(rows: Sequence[BatchRow], class_names: Sequence[str]) -> Quality | None:
    index = {name: position for position, name in enumerate(class_names)}
    scored = [row for row in rows if row.outcome == "answered" and row.truth is not None]
    if not scored:
        return None
    confusion = np.zeros((len(class_names), len(class_names)), dtype=int)
    for row in scored:
        confusion[index[row.truth], index[row.prediction]] += 1
    support = confusion.sum(axis=1)
    predicted = confusion.sum(axis=0)
    correct = np.diag(confusion)
    recalls = [float(correct[c] / support[c]) for c in range(len(class_names)) if support[c]]
    return Quality(
        labelled=len(scored),
        correct=int(correct.sum()),
        accuracy=round(float(correct.sum() / len(scored)), 4),
        balanced_accuracy=round(float(np.mean(recalls)), 4),
        classes=[
            ClassScore(
                name=name,
                support=int(support[c]),
                predicted=int(predicted[c]),
                correct=int(correct[c]),
                precision=round(float(correct[c] / predicted[c]), 4) if predicted[c] else None,
                recall=round(float(correct[c] / support[c]), 4) if support[c] else None,
            )
            for c, name in enumerate(class_names)
        ],
        confusion=confusion.tolist(),
    )


def metrics_of(
    rows: Sequence[BatchRow], class_names: Sequence[str], elapsed: float, client: InferenceClient
) -> BatchMetrics:
    outcomes = Counter(row.outcome for row in rows)
    answered = [row for row in rows if row.outcome == "answered"]
    confidences = [row.confidence for row in answered if row.confidence is not None]
    by_class = {
        request_class.value: ClassTiming(
            asked=sum(1 for row in rows if row.asked_class == request_class.value),
            answered=sum(1 for row in answered if row.asked_class == request_class.value),
            latency=latency_of([row.latency_ms for row in answered if row.asked_class == request_class.value]),
        )
        for request_class in RequestClass
        if any(row.asked_class == request_class.value for row in rows)
    }
    predicted = Counter(row.prediction for row in answered)
    sent = sum(spec.nbytes for spec in client.manifest.contract.inputs)
    received = sum(spec.nbytes for spec in client.manifest.contract.outputs)
    image_bytes = sum(spec.nbytes for spec in client.plugs.head_card.inputs)
    return BatchMetrics(
        total=len(rows),
        answered=len(answered),
        refused=outcomes["refused"],
        unanswered=outcomes["unanswered"],
        failed=outcomes["failed"],
        skipped=outcomes["skipped"],
        elapsed_s=round(elapsed, 3),
        images_per_s=round(len(answered) / elapsed, 2) if elapsed > 0 else 0.0,
        latency=latency_of([row.latency_ms for row in answered]),
        by_class=by_class,
        served_by=dict(Counter(row.served_by for row in answered)),
        forwarded=sum(1 for row in answered if row.forwarded),
        predictions={name: predicted.get(name, 0) for name in class_names},
        mean_confidence=round(float(np.mean(confidences)), 4) if confidences else None,
        low_confidence=sum(1 for value in confidences if value < LOW_CONFIDENCE),
        image_bytes_kept=image_bytes * len(rows),
        tensor_bytes_sent=sent * len(answered),
        tensor_bytes_received=received * len(answered),
        quality=quality_of(rows, class_names),
    )


class RunningJob:
    def __init__(
        self,
        client: InferenceClient,
        batch: BatchInput,
        *,
        site_id: str,
        model_name: str,
        request_class: ClassChoice,
        concurrency: int,
        deadline: float,
        emit: Callable[[str, dict], None],
    ) -> None:
        self.client = client
        self.batch = batch
        self.request_class = request_class
        self.deadline = deadline
        self.emit = emit
        self.input_name = head_size(client)[0]
        self.class_names = class_names_of(client)
        self.cancelled = threading.Event()
        self.lock = threading.Lock()
        self.rows: list[BatchRow | None] = [None] * len(batch.names)
        self.job = BatchJob(
            job_id=uuid.uuid4().hex[:12],
            site_id=site_id,
            model_name=model_name,
            release_id=client.release_id,
            source=batch.source,
            request_class=request_class,
            concurrency=max(1, min(concurrency, MAX_CONCURRENCY)),
            status="running",
            total=len(batch.names),
            progress=BatchProgress(done=0, answered=0, not_answered=0, labelled=0, correct=0),
            class_names=list(self.class_names),
            started_at=time.time(),
        )

    def run(self) -> None:
        started = time.perf_counter()
        try:
            with ThreadPoolExecutor(max_workers=self.job.concurrency) as pool:
                list(pool.map(self.infer, range(self.job.total)))
            rows = [row for row in self.rows if row is not None]
            metrics = metrics_of(rows, self.class_names, time.perf_counter() - started, self.client)
            with self.lock:
                self.job.metrics = metrics
                self.job.rows = rows
                self.job.status = "cancelled" if self.cancelled.is_set() else "done"
        except JOB_ERRORS as error:
            with self.lock:
                self.job.status = "failed"
                self.job.error = str(error)
        finally:
            self.client.close()
            with self.lock:
                self.job.finished_at = time.time()
            self.emit("batch_complete", self.summary())

    def infer(self, index: int) -> None:
        image = self.batch.images[index]
        request_class = asked_class(self.request_class, index)
        truth_index = self.batch.truths[index]
        row = BatchRow(
            index=index,
            name=self.batch.names[index],
            asked_class=request_class.value,
            outcome="skipped",
            thumbnail=thumbnail(image),
            truth=self.class_names[truth_index] if truth_index is not None else None,
        )
        if not self.cancelled.is_set():
            row = self.answer(row, image, request_class)
        with self.lock:
            self.rows[index] = row
            progress = self.job.progress
            progress.done += 1
            progress.answered += row.outcome == "answered"
            progress.not_answered += row.outcome in ("refused", "unanswered", "failed")
            progress.labelled += row.correct is not None
            progress.correct += bool(row.correct)
            step = max(1, self.job.total // PROGRESS_STEPS)
            report = progress.done % step == 0 or progress.done == self.job.total
        if report:
            self.emit("batch_progress", self.summary())

    def answer(self, row: BatchRow, image: np.ndarray, request_class: RequestClass) -> BatchRow:
        started = time.perf_counter()
        try:
            prediction = self.client.predict({self.input_name: image[None]}, self.deadline, request_class)
        except Rejected as error:
            return row.model_copy(update={"outcome": "refused", "node": error.node, "reason": error.details})
        except NotAnswered as error:
            reason = "busy" if error.retry_after is not None else "no node answered in time"
            return row.model_copy(update={"outcome": "unanswered", "reason": reason})
        except (InvalidOutput, ValueError) as error:
            return row.model_copy(update={"outcome": "failed", "reason": str(error)})
        latency = (time.perf_counter() - started) * 1000
        name, values = next(iter(prediction.outputs.items()))
        probabilities = np.asarray(values).reshape(-1)
        top = int(probabilities.argmax())
        names = prediction.labels.get(name) or self.class_names
        return row.model_copy(
            update={
                "outcome": "answered",
                "prediction": names[top],
                "confidence": round(float(probabilities[top]), 4),
                "correct": (names[top] == row.truth) if row.truth is not None else None,
                "latency_ms": round(latency, 2),
                "served_class": prediction.served_class,
                "node": prediction.node,
                "served_by": prediction.served_by or prediction.node,
                "forwarded": prediction.forwarded,
                "attempts": prediction.attempts,
            }
        )

    def summary(self) -> dict:
        with self.lock:
            return self.job.model_dump(exclude={"rows", "metrics"}) | {
                "accuracy": self.job.metrics.quality.accuracy if self.job.metrics and self.job.metrics.quality else None
            }

    def snapshot(self, with_rows: bool) -> dict:
        with self.lock:
            return self.job.model_dump(exclude=None if with_rows else {"rows"})


class BatchJobs:
    def __init__(self, emit: Callable[[str, dict], None]) -> None:
        self.emit = emit
        self.jobs: dict[str, RunningJob] = {}
        self.lock = threading.Lock()

    def start(
        self,
        client: InferenceClient,
        batch: BatchInput,
        *,
        site_id: str,
        model_name: str,
        request_class: ClassChoice,
        concurrency: int,
        deadline: float = 5.0,
    ) -> dict:
        job = RunningJob(
            client,
            batch,
            site_id=site_id,
            model_name=model_name,
            request_class=request_class,
            concurrency=concurrency,
            deadline=deadline,
            emit=self.emit,
        )
        with self.lock:
            self.jobs[job.job.job_id] = job
            for stale in list(self.jobs)[:-KEPT_JOBS]:
                if self.jobs[stale].job.status != "running":
                    del self.jobs[stale]
        self.emit("batch_started", job.summary())
        threading.Thread(target=job.run, name=f"batch-{job.job.job_id}", daemon=True).start()
        return job.snapshot(with_rows=False)

    def find(self, job_id: str) -> RunningJob:
        with self.lock:
            job = self.jobs.get(job_id)
        if job is None:
            raise KeyError(job_id)
        return job

    def snapshot(self, job_id: str, with_rows: bool) -> dict:
        return self.find(job_id).snapshot(with_rows)

    def cancel(self, job_id: str) -> dict:
        job = self.find(job_id)
        job.cancelled.set()
        return job.snapshot(with_rows=False)

    def latest(self) -> dict | None:
        with self.lock:
            newest = next(reversed(self.jobs.values()), None)
        return newest.snapshot(with_rows=False) if newest else None
