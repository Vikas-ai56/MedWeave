"""Request grouping, with a stand-in runner that can be held shut so exactly which requests meet is certain."""

import threading
import time

import numpy as np
import pytest

from serving.contract import DType, TensorSpec
from serving.worker.batching import Batcher, Closed

SPEC = (TensorSpec(name="x", dtype=DType.FLOAT32, shape=(1, 2)),)


class Gate:
    """Doubles its input. The first call can be held shut; every call's batch size is recorded."""

    inputs = SPEC
    outputs = SPEC

    def __init__(self, hold_first: bool = False) -> None:
        self.sizes: list[int] = []
        self.rows: list[list[float]] = []
        self.open = threading.Event()
        self.entered = threading.Event()
        self.inside = 0
        self.most_inside = 0
        self.hold_first = hold_first
        self.lock = threading.Lock()
        if not hold_first:
            self.open.set()

    def run(self, arrays):
        x = arrays["x"]
        with self.lock:
            self.sizes.append(len(x))
            self.rows.append([float(value) for value in x[:, 0]])
            first = len(self.sizes) == 1
            self.inside += 1
            self.most_inside = max(self.most_inside, self.inside)
        self.entered.set()
        if first and self.hold_first:
            assert self.open.wait(10)
        if (x == -1).any():
            with self.lock:
                self.inside -= 1
            raise ValueError("poison")
        time.sleep(0.01)
        with self.lock:
            self.inside -= 1
        return {"x": x * 2}


def until(condition, timeout=5.0):
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.002)


def row(value: float) -> dict[str, np.ndarray]:
    return {"x": np.full((1, 2), value, np.float32)}


def call_in_threads(batcher: Batcher, values: list[float], waiting: bool = True):
    """Start one caller per value, in order. With `waiting`, each is in the queue before the next starts
    (use it for callers that arrive while the model is busy); without, the caller is meant to be taken at once."""
    results: dict[float, object] = {}
    threads = []

    def call(value: float) -> None:
        try:
            results[value] = batcher.run(row(value))["x"]
        except Exception as error:  # noqa: BLE001 - the test inspects whatever came back
            results[value] = error

    for position, value in enumerate(values, start=1):
        thread = threading.Thread(target=call, args=(value,))
        thread.start()
        threads.append(thread)
        if waiting:
            until(lambda position=position: len(batcher.queue) >= position)
    return results, threads


def test_a_request_at_an_idle_worker_runs_at_once_and_alone():
    runner = Gate()
    batcher = Batcher(runner, max_batch=8)

    started = time.monotonic()
    outputs = batcher.run(row(3.0))

    assert time.monotonic() - started < 0.5
    assert runner.sizes == [1]
    assert np.array_equal(outputs["x"], np.full((1, 2), 6.0))
    batcher.close()


def test_requests_that_arrive_while_the_model_is_busy_run_together_and_each_gets_its_own_answer():
    runner = Gate(hold_first=True)
    batcher = Batcher(runner, max_batch=8)
    first, first_threads = call_in_threads(batcher, [1.0], waiting=False)
    assert runner.entered.wait(5)
    later, later_threads = call_in_threads(batcher, [10.0, 20.0, 30.0, 40.0, 50.0])
    until(lambda: len(batcher.queue) == 5)

    runner.open.set()
    for thread in first_threads + later_threads:
        thread.join(5)

    assert runner.sizes == [1, 5]
    assert runner.rows[1] == [10.0, 20.0, 30.0, 40.0, 50.0]  # oldest first
    for value, answer in {**first, **later}.items():
        assert np.array_equal(answer, np.full((1, 2), 2 * value)), value
    assert batcher.stats().largest == 5
    batcher.close()


def test_a_group_never_exceeds_the_cards_size_and_the_rest_follow():
    runner = Gate(hold_first=True)
    batcher = Batcher(runner, max_batch=4)
    _, first_threads = call_in_threads(batcher, [1.0], waiting=False)
    assert runner.entered.wait(5)
    results, threads = call_in_threads(batcher, [float(value) for value in range(10, 20)])
    until(lambda: len(batcher.queue) == 10)

    runner.open.set()
    for thread in first_threads + threads:
        thread.join(5)

    assert runner.sizes == [1, 4, 4, 2]
    assert [value for group in runner.rows[1:] for value in group] == [float(value) for value in range(10, 20)]
    assert all(np.array_equal(results[float(value)], np.full((1, 2), 2.0 * value)) for value in range(10, 20))
    batcher.close()


def test_one_bad_request_fails_only_itself():
    runner = Gate(hold_first=True)
    batcher = Batcher(runner, max_batch=8)
    _, first_threads = call_in_threads(batcher, [1.0], waiting=False)
    assert runner.entered.wait(5)
    results, threads = call_in_threads(batcher, [10.0, -1.0, 30.0])
    until(lambda: len(batcher.queue) == 3)

    runner.open.set()
    for thread in first_threads + threads:
        thread.join(5)

    assert isinstance(results[-1.0], ValueError)
    assert np.array_equal(results[10.0], np.full((1, 2), 20.0))
    assert np.array_equal(results[30.0], np.full((1, 2), 60.0))
    assert runner.sizes == [1, 3, 1, 1, 1]  # the group failed, then each member ran alone
    batcher.close()


def test_a_file_fixed_at_one_request_is_never_stacked_and_callers_still_run_side_by_side():
    runner = Gate()
    inside = threading.Barrier(3, timeout=5)
    plain = runner.run

    def meet(arrays):
        inside.wait()
        return plain(arrays)

    runner.run = meet
    batcher = Batcher(runner, max_batch=1)
    threads = [threading.Thread(target=batcher.run, args=(row(float(i)),)) for i in range(3)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(5)

    assert runner.sizes == [1, 1, 1]
    assert runner.most_inside == 3  # all three were inside the model at the same moment
    assert batcher.stats().requests == 3


def test_closing_fails_the_waiting_and_refuses_the_new():
    runner = Gate(hold_first=True)
    batcher = Batcher(runner, max_batch=8)
    _, first_threads = call_in_threads(batcher, [1.0], waiting=False)
    assert runner.entered.wait(5)
    results, threads = call_in_threads(batcher, [10.0, 20.0])
    until(lambda: len(batcher.queue) == 2)

    batcher.close()
    runner.open.set()
    for thread in first_threads + threads:
        thread.join(5)

    assert all(isinstance(answer, Closed) for answer in results.values())
    with pytest.raises(Closed):
        batcher.run(row(5.0))
