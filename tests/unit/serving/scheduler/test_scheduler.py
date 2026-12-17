"""The scheduler's rules, with real threads that hold their slots until the test lets them go."""

import threading
import time
from collections import Counter

import pytest

from serving.contract import RequestClass
from serving.node.scheduler import Busy, Cancelled, Expired, Policy, Scheduler

URGENT, ROUTINE, BATCH = RequestClass.URGENT, RequestClass.ROUTINE, RequestClass.BATCH


def wait_for(condition, timeout=3.0):
    end = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < end, "condition never became true"
        time.sleep(0.005)


class Harness:
    """Submits requests from threads; each, once granted, holds its slot until `finish(name)`."""

    def __init__(self, scheduler: Scheduler) -> None:
        self.scheduler = scheduler
        self.granted: list[str] = []
        self.tiers: dict[str, RequestClass] = {}
        self.demoted: dict[str, bool] = {}
        self.refused: dict[str, str] = {}
        self.gates: dict[str, threading.Event] = {}
        self.threads: list[threading.Thread] = []

    def submit(self, name, *, site="a", effective=ROUTINE, key="m", deadline=10.0, until=None):
        before = len(self.scheduler.waiting)
        self.gates[name] = threading.Event()
        deadline_at = self.scheduler.clock() + deadline

        def run():
            try:
                with self.scheduler.slot(site=site, key=key, effective=effective, deadline_at=deadline_at) as granted:
                    self.granted.append(name)
                    self.tiers[name], self.demoted[name] = granted.tier, granted.demoted
                    self.gates[name].wait(timeout=10)
            except Busy as busy:
                self.refused[name] = f"busy:{busy.reason}"
            except Expired:
                self.refused[name] = "expired"

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        self.threads.append(thread)
        settled = until or (lambda: name in self.granted or name in self.refused or len(self.scheduler.waiting) > before)
        wait_for(settled)

    def finish(self, name):
        self.gates[name].set()

    def finish_all(self):
        for gate in self.gates.values():
            gate.set()
        for thread in self.threads:
            thread.join(timeout=5)


@pytest.fixture
def harness_for():
    made = []

    def make(**policy):
        harness = Harness(Scheduler(Policy(**policy)))
        made.append(harness)
        return harness

    yield make
    for harness in made:
        harness.finish_all()


def test_urgent_runs_before_routine_and_routine_before_batch(harness_for):
    harness = harness_for(capacity=1)
    harness.submit("running")
    harness.submit("batch", effective=BATCH)
    harness.submit("routine")
    harness.submit("urgent", effective=URGENT)
    for name in ("running", "urgent", "routine", "batch"):
        harness.finish(name)
        wait_for(lambda name=name: name in harness.granted)
    harness.finish_all()
    assert harness.granted == ["running", "urgent", "routine", "batch"]


def test_within_a_class_the_smallest_slack_goes_first(harness_for):
    harness = harness_for(capacity=1)
    harness.submit("running")
    harness.submit("late", deadline=8.0)
    harness.submit("soon", deadline=3.0)
    harness.finish("running")
    wait_for(lambda: len(harness.granted) == 2)
    harness.finish_all()
    assert harness.granted[1] == "soon"


def test_a_slower_release_counts_against_slack(harness_for):
    harness = harness_for(capacity=1)
    harness.scheduler.service["slow-model"] = 2.0
    harness.submit("running")
    harness.submit("fast-model", key="fast-model", deadline=3.0)
    harness.submit("slow-model", key="slow-model", deadline=4.0)
    harness.finish("running")
    wait_for(lambda: len(harness.granted) == 2)
    assert harness.granted[1] == "slow-model"


def test_urgent_beyond_its_cap_is_served_as_routine_with_its_own_deadline(harness_for):
    harness = harness_for(capacity=2, urgent_cap=1)
    harness.submit("run-1")
    harness.submit("run-2")
    harness.submit("urgent-1", effective=URGENT)
    harness.submit("urgent-2", effective=URGENT, deadline=0.9)
    harness.submit("routine", deadline=5.0)
    harness.finish("run-1")
    wait_for(lambda: "urgent-1" in harness.granted)
    harness.finish("run-2")
    wait_for(lambda: "urgent-2" in harness.granted)
    assert harness.tiers["urgent-1"] is URGENT and harness.demoted["urgent-1"] is False
    assert harness.tiers["urgent-2"] is ROUTINE and harness.demoted["urgent-2"] is True
    assert harness.granted.index("urgent-2") < len(harness.granted)
    harness.finish_all()
    assert harness.granted.index("urgent-2") < harness.granted.index("routine")


def test_a_request_that_cannot_make_its_deadline_is_refused_at_once_with_a_retry_after(harness_for):
    harness = harness_for(capacity=1, initial_service=1.0)
    harness.submit("running")
    deadline_at = harness.scheduler.clock() + 0.5
    with pytest.raises(Busy) as busy, harness.scheduler.slot(site="a", key="m", effective=ROUTINE, deadline_at=deadline_at):
        pass
    assert busy.value.retry_after == pytest.approx(1.0)
    assert harness.scheduler.waiting == []


def test_a_hospital_below_its_share_goes_before_a_hospital_with_a_backlog(harness_for):
    harness = harness_for(capacity=2)
    harness.submit("a-1", site="a")
    harness.submit("a-2", site="a")
    for index in (3, 4, 5):
        harness.submit(f"a-{index}", site="a")
    harness.submit("b-1", site="b")
    harness.finish("a-1")
    wait_for(lambda: len(harness.granted) == 3)
    assert harness.granted[2] == "b-1"


def test_weights_change_the_share(harness_for):
    harness = harness_for(capacity=4)
    harness.scheduler.weight = lambda site: {"heavy": 3, "light": 1}[site]
    for index in range(3):
        harness.submit(f"heavy-{index}", site="heavy")
    harness.submit("light-0", site="light")
    harness.submit("heavy-3", site="heavy")
    harness.submit("light-1", site="light")
    harness.finish("light-0")
    wait_for(lambda: len(harness.granted) == 5)
    assert harness.scheduler.shares()["heavy"] == 3.0
    assert harness.scheduler.shares()["light"] == 1.0


def test_batch_never_takes_the_last_slot_so_urgent_starts_at_once(harness_for):
    harness = harness_for(capacity=2, reserve_slots=1)
    harness.submit("batch-1", effective=BATCH)
    harness.submit("batch-2", effective=BATCH)
    assert harness.granted == ["batch-1"]
    harness.submit("urgent", effective=URGENT)
    assert harness.granted == ["batch-1", "urgent"]


def test_critical_reserve_keeps_a_slot_open_for_urgent_work(harness_for):
    harness = harness_for(capacity=2, max_queue=8, reserve_slots=0, reserve_critical_slots=1)
    harness.submit("routine-1")
    harness.submit("routine-2")
    assert harness.granted == ["routine-1"]
    harness.submit("urgent", effective=URGENT)
    assert harness.granted == ["routine-1", "urgent"]


def test_a_full_queue_displaces_batch_for_urgent_and_refuses_batch_for_routine(harness_for):
    harness = harness_for(capacity=1, max_queue=2)
    harness.submit("running")
    harness.submit("batch-1", effective=BATCH, deadline=10.0)
    harness.submit("batch-2", effective=BATCH, deadline=20.0)
    harness.submit("urgent", effective=URGENT, until=lambda: "batch-2" in harness.refused)
    assert harness.refused["batch-2"].startswith("busy:displaced")
    assert "batch-1" not in harness.refused
    harness.submit("late-batch", effective=BATCH)
    assert harness.refused["late-batch"].startswith("busy:the queue is full")


def test_a_request_whose_deadline_passes_while_waiting_leaves_the_queue(harness_for):
    harness = harness_for(capacity=1)
    harness.submit("running")
    harness.submit("hurried", deadline=0.15, effective=URGENT)
    wait_for(lambda: "hurried" in harness.refused)
    assert harness.refused["hurried"] == "expired"
    assert harness.scheduler.waiting == []
    assert harness.scheduler.urgent_open == 0


def test_measured_service_time_moves_toward_what_was_measured():
    now = [0.0]
    scheduler = Scheduler(Policy(capacity=1, initial_service=0.05, smoothing=0.3), clock=lambda: now[0])
    with scheduler.slot(site="a", key="m", effective=ROUTINE, deadline_at=10.0):
        now[0] += 0.1
    assert scheduler.service["m"] == pytest.approx(0.7 * 0.05 + 0.3 * 0.1)
    assert scheduler.service_of("other") == 0.05


def test_a_slot_is_released_even_when_the_work_fails():
    scheduler = Scheduler(Policy(capacity=1))
    with pytest.raises(RuntimeError), scheduler.slot(site="a", key="m", effective=URGENT, deadline_at=time.monotonic() + 5):
        raise RuntimeError("worker crashed")
    load = scheduler.load()
    assert (load.running, scheduler.urgent_open) == (0, 0)
    with scheduler.slot(site="a", key="m", effective=ROUTINE, deadline_at=time.monotonic() + 5):
        pass


def test_load_reports_running_and_queued_work_by_class(harness_for):
    harness = harness_for(capacity=1)
    harness.submit("running")
    harness.submit("r", effective=ROUTINE)
    harness.submit("b", effective=BATCH)
    load = harness.scheduler.load()
    assert (load.running, load.capacity) == (1, 1)
    assert load.queued == {URGENT: 0, ROUTINE: 1, BATCH: 1}


def test_a_site_routine_cap_does_not_block_its_urgent_requests(harness_for):
    harness = harness_for(capacity=2, reserve_slots=0, site_caps={ROUTINE: 1, URGENT: 2})
    harness.submit("routine", site="a", effective=ROUTINE)
    harness.submit("routine-over-cap", site="a", effective=ROUTINE)
    harness.submit("urgent-same-site", site="a", effective=URGENT)
    harness.finish_all()
    assert harness.refused["routine-over-cap"].startswith("busy:the site's class limit is full")
    assert "urgent-same-site" in harness.granted


def test_a_measured_deadline_floor_refuses_before_queueing(harness_for):
    harness = harness_for(capacity=1, deadline_floor={"m": 0.4}, deadline_margin=0.2)
    with (
        pytest.raises(Busy, match="measured forward-time floor"),
        harness.scheduler.slot(site="a", key="m", effective=ROUTINE, deadline_at=harness.scheduler.clock() + 0.5),
    ):
        pass
    assert harness.scheduler.waiting == []


def test_many_threads_never_exceed_capacity_and_all_finish():
    scheduler = Scheduler(Policy(capacity=3, max_queue=100))
    active, peak, done = [0], [0], Counter()
    lock = threading.Lock()

    def work(index):
        effective = (URGENT, ROUTINE, BATCH)[index % 3]
        with scheduler.slot(site=f"s{index % 4}", key="m", effective=effective, deadline_at=time.monotonic() + 30):
            with lock:
                active[0] += 1
                peak[0] = max(peak[0], active[0])
            time.sleep(0.003)
            with lock:
                active[0] -= 1
                done[effective] += 1

    threads = [threading.Thread(target=work, args=(index,)) for index in range(60)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=20)
    assert peak[0] <= 3
    assert sum(done.values()) == 60
    assert (scheduler.running, scheduler.urgent_open, scheduler.waiting) == (0, 0, [])


@pytest.mark.parametrize(
    "bad",
    [
        {"capacity": 0},
        {"min_slots": 0},
        {"smoothing": 0},
        {"initial_service": 0},
        {"max_queue": -1},
        {"capacity": 1, "reserve_critical_slots": 1},
    ],
)
def test_nonsense_policies_are_refused(bad):
    with pytest.raises(ValueError):
        Policy(**bad)


def test_a_request_whose_caller_left_while_waiting_leaves_the_queue_without_running():
    scheduler = Scheduler(Policy(capacity=1, max_queue=8, urgent_cap=1))
    holder = Harness(scheduler)
    holder.submit("occupant")
    wait_for(lambda: holder.granted == ["occupant"])
    gone = threading.Event()
    outcome = []

    def waiter():
        try:
            with scheduler.slot(
                site="b", key="m", effective=URGENT, deadline_at=scheduler.clock() + 10, cancelled=gone.is_set
            ):
                outcome.append("ran")
        except Cancelled:
            outcome.append("cancelled")

    thread = threading.Thread(target=waiter, daemon=True)
    thread.start()
    wait_for(lambda: scheduler.load().queued[URGENT] == 1)
    gone.set()
    thread.join(timeout=3)
    assert outcome == ["cancelled"]
    assert scheduler.load().queued[URGENT] == 0
    assert scheduler.urgent_open == 0  # the urgent tier is free again for the next urgent request
    holder.finish("occupant")


def test_a_request_cancelled_just_as_it_is_granted_gives_the_slot_back_and_teaches_the_scheduler_nothing():
    scheduler = Scheduler(Policy(capacity=1, initial_service=0.5))
    with (
        pytest.raises(Cancelled),
        scheduler.slot(site="a", key="m", effective=ROUTINE, deadline_at=scheduler.clock() + 5, cancelled=lambda: True),
    ):
        pytest.fail("work must not start for a caller that has gone")
    assert scheduler.load().running == 0
    assert scheduler.service_of("m") == 0.5
