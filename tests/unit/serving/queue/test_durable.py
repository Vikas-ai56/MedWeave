"""The durable client's delivery rules, with a stand-in for the inference client and a clock the test moves."""

import json
import types
from pathlib import Path

import grpc
import numpy as np
import pytest

from serving.client import (
    DurableClient,
    NotAnswered,
    Prediction,
    QueuePolicy,
    Rejected,
    RequestFailed,
    UnknownTicket,
)
from serving.client.durable import decode, encode
from serving.contract import DType, RequestClass, TensorSpec

RELEASE = "r" * 64


class Clock:
    def __init__(self) -> None:
        self.now = 5000.0

    def __call__(self) -> float:
        return self.now


class StandIn:
    """What the durable client needs of an inference client; `script` decides each call's outcome."""

    def __init__(self, release: str = RELEASE) -> None:
        self.site_id = "inst-1"
        self.release_id = release
        self.model_name = "pathmnist"
        self.plugs = types.SimpleNamespace(
            head_card=types.SimpleNamespace(inputs=(TensorSpec(name="image", dtype=DType.FLOAT32, shape=(1, 2)),))
        )
        self.calls: list[dict] = []
        self.script: list[object] = []

    def close(self):
        pass

    def predict(self, inputs, deadline, request_class, request_id):
        self.calls.append(
            {"id": request_id, "class": request_class, "deadline": deadline, "image": inputs["image"].copy()}
        )
        outcome = self.script.pop(0) if self.script else answer(inputs, self.release_id)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


def answer(inputs, release: str = RELEASE) -> Prediction:
    return Prediction(
        outputs={"classes": inputs["image"] * 2},
        labels={"classes": ("low", "high")},
        release_id=release,
        node="node-a",
        attempts=1,
        served_class="routine",
    )


def nobody() -> NotAnswered:
    return NotAnswered(["node-a", "node-b"])


POLICY = QueuePolicy(
    valid_for={RequestClass.URGENT: 60, RequestClass.ROUTINE: 3600, RequestClass.BATCH: 86400},
    backoff_start={RequestClass.URGENT: 1, RequestClass.ROUTINE: 2, RequestClass.BATCH: 4},
    backoff_cap={RequestClass.URGENT: 4, RequestClass.ROUTINE: 16, RequestClass.BATCH: 64},
    jitter=0.0,
    attempt_deadline=5.0,
    senders=1,
)


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def alerts():
    return []


@pytest.fixture
def inbox(tmp_path):
    def save(name: str, value: float = 1.0) -> dict[str, Path]:
        path = tmp_path / f"{name}.npy"
        np.save(path, np.full((1, 2), value, np.float32))
        return {"image": path}

    return save


@pytest.fixture
def make(tmp_path, clock, alerts):
    opened = []

    def build(stand_in=None, policy=POLICY) -> tuple[DurableClient, StandIn]:
        stand_in = stand_in or StandIn()
        durable = DurableClient(
            stand_in,
            tmp_path / "queue.sqlite",
            policy,
            on_alert=lambda ticket, request_class, reason: alerts.append((ticket, request_class, reason)),
            clock=clock,
            start=False,
        )
        opened.append(durable)
        return durable, stand_in

    yield build
    for durable in opened:
        durable.close()


def test_a_request_is_answered_and_the_answer_is_handed_over_once(make, inbox):
    durable, stand_in = make()
    ticket = durable.submit(inbox("a", 3.0))

    assert durable.result(ticket) is None
    assert durable.step()
    prediction = durable.result(ticket)

    assert np.array_equal(prediction.outputs["classes"], np.full((1, 2), 6.0))
    assert prediction.labels == {"classes": ("low", "high")}
    assert stand_in.calls[0]["id"] == ticket
    with pytest.raises(UnknownTicket):
        durable.result(ticket)


def test_when_no_node_answers_the_request_waits_and_is_tried_again_under_the_same_id(make, inbox, clock):
    durable, stand_in = make()
    stand_in.script = [nobody(), nobody()]
    ticket = durable.submit(inbox("a"))

    assert durable.step()
    assert durable.status(ticket).state == "pending"
    assert not durable.step()  # not yet time
    clock.now += 2.0
    assert durable.step()  # second failure
    clock.now += 4.0
    assert durable.step()  # the third attempt is answered

    assert [call["id"] for call in stand_in.calls] == [ticket] * 3
    assert durable.result(ticket) is not None


def test_queued_request_switches_to_the_new_release_and_runs_its_new_client(make, inbox):
    durable, old = make()
    old.script = [nobody()]
    ticket = durable.submit(inbox("switch"))
    assert durable.step()
    assert durable.store.get(ticket).release_id == RELEASE

    latest = StandIn("new-release")
    assert durable.switch_client(latest) == 1
    assert durable.store.get(ticket).release_id == "new-release"
    assert durable.step()
    prediction = durable.result(ticket)

    assert [call["id"] for call in old.calls] == [ticket]
    assert [call["id"] for call in latest.calls] == [ticket]
    assert prediction.release_id == "new-release"


def test_each_failure_waits_longer_up_to_the_class_cap_and_never_less_than_a_busy_nodes_retry_after(
    make, inbox, clock
):
    durable, stand_in = make()
    stand_in.script = [nobody()] * 6 + [NotAnswered(["node-a"], retry_after=30.0)]
    ticket = durable.submit(inbox("a"))
    waits = []
    for _ in range(7):
        before = clock.now
        assert durable.step()
        waits.append(durable.store.get(ticket).next_try - before)
        clock.now = durable.store.get(ticket).next_try

    assert waits == [2, 4, 8, 16, 16, 16, 30]  # routine: start 2 s, doubling, cap 16 s; then a node said 30 s


def test_a_refusal_ends_the_request_at_once_and_is_reported(make, inbox, alerts):
    durable, stand_in = make()
    stand_in.script = [Rejected("node-a", grpc.StatusCode.PERMISSION_DENIED, "this release is not available")]
    ticket = durable.submit(inbox("a"), RequestClass.URGENT)

    durable.step()

    assert not durable.step()
    assert len(stand_in.calls) == 1
    with pytest.raises(RequestFailed, match="PERMISSION_DENIED") as failed:
        durable.result(ticket)
    assert failed.value.ticket == ticket
    assert alerts == [(ticket, RequestClass.URGENT, "refused: PERMISSION_DENIED: this release is not available")]


def test_a_request_nobody_answered_in_time_expires_and_is_reported(make, inbox, clock, alerts):
    durable, stand_in = make()
    stand_in.script = [nobody()] * 20
    ticket = durable.submit(inbox("a"), RequestClass.URGENT)  # worth answering for 60 s

    while clock.now < 5000.0 + 59:
        durable.step()
        clock.now += 1.0
    assert durable.status(ticket).state == "pending"
    clock.now += 2.0
    durable.step()

    with pytest.raises(RequestFailed, match="expired"):
        durable.result(ticket)
    assert len(alerts) == 1
    assert alerts[0][:2] == (ticket, RequestClass.URGENT)
    assert "expired" in alerts[0][2]
    calls_when_it_ended = len(stand_in.calls)
    clock.now += 100
    durable.step()
    assert len(stand_in.calls) == calls_when_it_ended


def test_an_attempt_never_runs_past_the_time_the_request_has_left(make, inbox, clock):
    durable, stand_in = make()
    ticket = durable.submit(inbox("a"), RequestClass.URGENT, valid_for=3.0)

    durable.step()

    assert stand_in.calls[0]["deadline"] == 3.0
    assert durable.result(ticket) is not None


def test_the_most_urgent_class_is_sent_first_whatever_the_arrival_order(make, inbox):
    durable, stand_in = make()
    batch = durable.submit(inbox("b"), RequestClass.BATCH)
    routine = durable.submit(inbox("r"), RequestClass.ROUTINE)
    urgent = durable.submit(inbox("u"), RequestClass.URGENT)

    for _ in range(3):
        durable.step()

    assert [call["id"] for call in stand_in.calls] == [urgent, routine, batch]
    assert [call["class"] for call in stand_in.calls] == [RequestClass.URGENT, RequestClass.ROUTINE, RequestClass.BATCH]


def test_the_input_file_is_read_again_for_every_attempt_and_never_copied_into_the_queue(make, inbox, clock, tmp_path):
    durable, stand_in = make()
    stand_in.script = [nobody()]
    refs = inbox("a", 1.0)
    ticket = durable.submit(refs)
    durable.step()
    np.save(refs["image"], np.full((1, 2), 9.0, np.float32))  # the hospital's file changes meanwhile
    clock.now += 2.0
    durable.step()

    assert [float(call["image"][0, 0]) for call in stand_in.calls] == [1.0, 9.0]
    # SQLite locks the shared-memory index on Windows. Rows live in the database and WAL.
    queue_bytes = b"".join(
        path.read_bytes() for path in tmp_path.glob("queue.sqlite*") if path.name != "queue.sqlite-shm"
    )
    assert np.full((1, 2), 1.0, np.float32).tobytes() not in queue_bytes
    assert json.dumps(str(refs["image"].resolve())).encode() in queue_bytes
    assert durable.result(ticket) is not None


def test_an_unreadable_input_ends_the_request_without_blocking_the_rest(make, inbox, alerts):
    durable, _ = make()
    broken = inbox("broken")
    healthy = durable.submit(inbox("ok"), RequestClass.ROUTINE)
    ticket = durable.submit(broken, RequestClass.URGENT)
    broken["image"].unlink()

    durable.step()
    durable.step()

    with pytest.raises(RequestFailed, match="input unreadable"):
        durable.result(ticket)
    assert durable.result(healthy) is not None
    assert len(alerts) == 1


def test_whatever_goes_wrong_with_one_request_the_sender_carries_on(make, inbox):
    durable, stand_in = make()
    stand_in.script = [RuntimeError("the Head does not like this input")]
    bad = durable.submit(inbox("bad"), RequestClass.URGENT)
    good = durable.submit(inbox("good"))

    durable.step()
    durable.step()

    with pytest.raises(RequestFailed, match="RuntimeError"):
        durable.result(bad)
    assert durable.result(good) is not None


def test_a_request_survives_the_client_restarting(make, inbox, clock, tmp_path):
    durable, stand_in = make()
    stand_in.script = [nobody()]
    ticket = durable.submit(inbox("a"), RequestClass.ROUTINE)
    durable.step()
    durable.close()

    revived, new_stand_in = make()
    clock.now += 2.0
    revived.step()

    assert revived.tickets() == [ticket]
    assert new_stand_in.calls[0]["id"] == ticket
    assert revived.result(ticket) is not None


def test_a_request_whose_sender_crashed_mid_attempt_is_sent_again_after_the_lease(make, inbox, clock):
    durable, stand_in = make()
    ticket = durable.submit(inbox("a"))
    durable.store.claim("inst-1", RELEASE, lease=7)  # a sender claimed it, then the whole process died

    assert not durable.step()
    clock.now += 7.0
    assert durable.step()

    assert stand_in.calls[0]["id"] == ticket
    assert durable.result(ticket) is not None


def test_a_client_for_another_release_leaves_the_request_alone(make, inbox, clock):
    durable, _ = make(StandIn(RELEASE))
    ticket = durable.submit(inbox("a"))
    durable.close()

    other, other_stand_in = make(StandIn("x" * 64))

    assert not other.step()
    assert other_stand_in.calls == []
    assert other.tickets() == []
    assert ticket not in other.tickets()


@pytest.mark.parametrize("inputs", [{"wrong": "x.npy"}, {"image": "x.npy", "extra": "y.npy"}, {}])
def test_input_names_must_be_the_heads(make, inputs):
    durable, _ = make()
    with pytest.raises(ValueError, match="this Head takes inputs"):
        durable.submit({name: Path(path) for name, path in inputs.items()})


def test_a_missing_input_file_is_refused_at_submit_and_nothing_is_queued(make, tmp_path):
    durable, _ = make()
    with pytest.raises(FileNotFoundError):
        durable.submit({"image": tmp_path / "nope.npy"})
    assert durable.tickets() == []


def test_a_prediction_survives_the_queue_file_exactly():
    original = Prediction(
        outputs={"classes": np.array([[0.1, 0.2, 0.7]], np.float32), "score": np.array([[np.float32(1e-8)]], np.float32)},
        labels={"classes": ("a", "b", "c")},
        release_id=RELEASE,
        node="node-a",
        attempts=2,
        served_class="urgent",
        queued_for=12.5,
    )

    restored = decode(encode(original))

    assert restored.labels == original.labels
    assert (restored.release_id, restored.node, restored.attempts, restored.served_class, restored.queued_for) == (
        RELEASE,
        "node-a",
        2,
        "urgent",
        12.5,
    )
    for name, values in original.outputs.items():
        assert restored.outputs[name].dtype == values.dtype
        assert np.array_equal(restored.outputs[name], values)


def test_how_long_a_request_waited_is_reported(make, inbox, clock):
    durable, stand_in = make()
    stand_in.script = [nobody()]
    ticket = durable.submit(inbox("a"))
    durable.step()
    clock.now += 9.0
    durable.step()

    assert durable.result(ticket).queued_for == 9.0
