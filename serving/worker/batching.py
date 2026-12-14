"""Request grouping: concurrent requests for the worker's one release run through the Backbone together.

A caller hands over its tensors (batch of 1) and waits for its own rows back. One thread runs the model.
While it is busy, newly arrived requests queue up; when it is free it takes up to `max_batch` of them,
oldest first, stacks them along the batch dim, runs once and gives every caller its own row. There is no
timer: a request that arrives at an idle worker runs at once, alone, so grouping adds no latency when the
worker is not busy, and the groups grow by themselves as load grows. A Backbone file fixed at one request
(`max_batch` 1) is not grouped; callers run it directly on their own threads.

If a group fails as a whole, each member is run alone, so one bad request fails only itself. The stacked
run and the alone run give the same numbers (checked when the Backbone was imported and again when the
worker starts). Nothing is kept after a caller has its answer. Design: docs/inference/03-deployed-path.md.
"""

import threading
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from serving.artifacts import Runner


class Closed(RuntimeError):
    """The batcher was closed while a request was waiting or arriving."""


@dataclass
class Job:
    arrays: Mapping[str, np.ndarray]
    done: threading.Event = field(default_factory=threading.Event)
    outputs: dict[str, np.ndarray] | None = None
    error: BaseException | None = None


@dataclass(frozen=True)
class BatchStats:
    runs: int
    requests: int
    largest: int


class Batcher:
    def __init__(self, runner: Runner, max_batch: int) -> None:
        self.runner = runner
        self.max_batch = max_batch
        self.condition = threading.Condition()
        self.queue: deque[Job] = deque()
        self.thread: threading.Thread | None = None
        self.closed = False
        self.runs = 0
        self.requests = 0
        self.largest = 0

    def run(self, arrays: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        if self.max_batch == 1:
            outputs = self.runner.run(arrays)
            self.count(1)
            return outputs
        job = Job(arrays)
        with self.condition:
            if self.closed:
                raise Closed("the worker is shutting down")
            self.queue.append(job)
            if self.thread is None:
                self.thread = threading.Thread(target=self.loop, name="backbone-batcher", daemon=True)
                self.thread.start()
            self.condition.notify()
        job.done.wait()
        if job.error is not None:
            raise job.error
        assert job.outputs is not None
        return job.outputs

    def loop(self) -> None:
        while True:
            with self.condition:
                while not self.queue and not self.closed:
                    self.condition.wait()
                if not self.queue:
                    return
                group = [self.queue.popleft() for _ in range(min(self.max_batch, len(self.queue)))]
            self.execute(group)

    def execute(self, group: list[Job]) -> None:
        try:
            if len(group) == 1:
                self.finish_alone(group[0])
                return
            try:
                outputs = self.runner.run(
                    {spec.name: np.concatenate([job.arrays[spec.name] for job in group]) for spec in self.runner.inputs}
                )
            except Exception:  # noqa: BLE001 - any runtime error: run each member alone so one bad one fails only itself
                for job in group:
                    self.finish_alone(job)
                return
            for row, job in enumerate(group):
                job.outputs = {name: values[row : row + 1].copy() for name, values in outputs.items()}
            self.count(len(group))
        finally:
            for job in group:
                job.done.set()

    def finish_alone(self, job: Job) -> None:
        try:
            job.outputs = self.runner.run(job.arrays)
            self.count(1)
        except Exception as error:  # noqa: BLE001 - any runtime error is the caller's to see
            job.error = error

    def count(self, size: int) -> None:
        with self.condition:
            self.runs += 1
            self.requests += size
            self.largest = max(self.largest, size)

    def stats(self) -> BatchStats:
        with self.condition:
            return BatchStats(self.runs, self.requests, self.largest)

    def close(self) -> None:
        with self.condition:
            self.closed = True
            waiting = list(self.queue)
            self.queue.clear()
            self.condition.notify_all()
        for job in waiting:
            job.error = Closed("the worker is shutting down")
            job.done.set()
