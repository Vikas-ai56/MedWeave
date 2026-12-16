"""A request that is never lost: accepted onto disk first, then delivered, however long that takes.

`submit` records the request in the PC's queue file (see store.py) and returns its ticket only after the
record is on disk. From then on background senders deliver it through the `InferenceClient`: they run the
Head on the input again for each attempt, try the nodes in order, and when no node can answer they wait
and try again, with a longer wait after each failure (never shorter than a busy node's retry-after), until
the request is answered, refused for good, or stops being worth answering. Every attempt carries the
ticket as its request id. The queue survives the client, the PC and a crash: a restarted client picks up
what is left, and a sender that died mid-attempt leaves its row to be claimed again once its lease runs out.

What is stored is a reference to each input file in the hospital's own storage, never the input or a
tensor, so the Head is always run on the file as it is when the attempt is made. The answer is kept in the
queue file until the caller takes it, once; a finished row nobody takes is deleted after
`QueuePolicy.keep_finished`. Rows are sent most urgent class first, then oldest first. A request that
ends without an answer (refused, expired, unreadable) is reported to `on_alert`. Nothing here sends an
input or a prediction anywhere. Design: docs/inference/05-client-queue.md.
"""

import json
import random
import threading
import time
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from serving.client.client import (
    InferenceClient,
    InvalidOutput,
    MissingReleasePlugs,
    NotAnswered,
    Prediction,
    Rejected,
)
from serving.client.store import DONE, FINISHED, PENDING, SENDING, Row, Store
from serving.contract import RequestClass

Alert = Callable[[str, RequestClass, str], None]


def per_class(urgent: float, routine: float, batch: float) -> Mapping[RequestClass, float]:
    return {RequestClass.URGENT: urgent, RequestClass.ROUTINE: routine, RequestClass.BATCH: batch}


@dataclass(frozen=True)
class QueuePolicy:
    """How long each class stays worth answering, and how it waits between attempts (seconds)."""

    valid_for: Mapping[RequestClass, float] = field(default_factory=lambda: per_class(60, 3600, 86400))
    backoff_start: Mapping[RequestClass, float] = field(default_factory=lambda: per_class(0.5, 2, 5))
    backoff_cap: Mapping[RequestClass, float] = field(default_factory=lambda: per_class(5, 60, 300))
    jitter: float = 0.2
    attempt_deadline: float = 5.0
    senders: int = 4
    idle_check: float = 0.25
    keep_finished: float = 3600.0


class RequestFailed(Exception):
    def __init__(self, ticket: str, reason: str) -> None:
        super().__init__(f"request {ticket} ended without an answer: {reason}")
        self.ticket, self.reason = ticket, reason


class UnknownTicket(KeyError):
    pass


@dataclass(frozen=True)
class TicketStatus:
    state: str
    attempts: int
    queued_for: float
    reason: str | None


class DurableClient:
    def __init__(
        self,
        client: InferenceClient,
        queue: Path,
        policy: QueuePolicy | None = None,
        on_alert: Alert | None = None,
        clock: Callable[[], float] = time.time,
        start: bool = True,
        plug_store: Path | None = None,
    ) -> None:
        self.client = client
        self.model_name = client.model_name
        self.release_ids = {client.release_id}
        self.clients = [client]
        self.client_lock = threading.RLock()
        self.plug_store = plug_store
        self.policy = policy or QueuePolicy()
        self.on_alert = on_alert
        self.clock = clock
        self.store = Store(queue, clock)
        self.condition = threading.Condition()
        self.stopping = False
        self.threads: list[threading.Thread] = []
        self.jitter = random.Random()
        if start:
            self.start()

    def start(self) -> None:
        for number in range(self.policy.senders):
            thread = threading.Thread(target=self.run_sender, name=f"queue-sender-{number}", daemon=True)
            thread.start()
            self.threads.append(thread)

    def submit(
        self,
        inputs: Mapping[str, Path],
        request_class: RequestClass = RequestClass.ROUTINE,
        valid_for: float | None = None,
    ) -> str:
        with self.client_lock:
            client = self.client
        expected = {spec.name for spec in client.plugs.head_card.inputs}
        if set(inputs) != expected:
            raise ValueError(f"this Head takes inputs {sorted(expected)}, got {sorted(inputs)}")
        missing = [str(path) for path in inputs.values() if not Path(path).is_file()]
        if missing:
            raise FileNotFoundError(f"input files not found: {missing}")
        ticket = str(uuid.uuid4())
        self.store.add(
            ticket,
            client.site_id,
            client.release_id,
            request_class,
            {name: str(Path(path).resolve()) for name, path in inputs.items()},
            self.policy.valid_for[request_class] if valid_for is None else valid_for,
        )
        self.poke()
        return ticket

    def result(self, ticket: str, wait: float = 0.0) -> Prediction | None:
        """The prediction, handed over once; None if it is still waiting after `wait` seconds."""
        give_up = time.monotonic() + wait
        while True:
            row = self.store.get(ticket)
            if row is None:
                raise UnknownTicket(ticket)
            if row.state in FINISHED:
                taken = self.store.take(ticket)
                if taken is None:
                    raise UnknownTicket(ticket)
                if taken.state == DONE and taken.result is not None:
                    return decode(taken.result)
                raise RequestFailed(ticket, taken.reason or "unknown")
            left = give_up - time.monotonic()
            if left <= 0:
                return None
            with self.condition:
                self.condition.wait(min(left, 0.05))

    def predict(
        self,
        inputs: Mapping[str, Path],
        request_class: RequestClass = RequestClass.ROUTINE,
        valid_for: float | None = None,
    ) -> Prediction:
        """Submit and wait for the answer, however long the queue takes (raises `RequestFailed` if it never comes)."""
        ticket = self.submit(inputs, request_class, valid_for)
        while True:
            prediction = self.result(ticket, wait=0.25)
            if prediction is not None:
                return prediction

    def status(self, ticket: str) -> TicketStatus:
        row = self.store.get(ticket)
        if row is None:
            raise UnknownTicket(ticket)
        end = row.finished_at if row.finished_at is not None else self.clock()
        return TicketStatus(row.state, row.attempts, end - row.created_at, row.reason)

    def tickets(self) -> list[str]:
        with self.client_lock:
            client = self.client
            releases = set(self.release_ids)
        return self.store.tickets(client.site_id, releases)

    def switch_client(self, client: InferenceClient) -> int:
        """Move queued attempts to another installed release of this model and site."""
        with self.client_lock:
            current = self.client
            if client.site_id != current.site_id or client.model_name != self.model_name:
                raise ValueError("a queue can switch only to another release of the same model and site")
            if client.release_id == current.release_id:
                return 0
            if client.plugs.head_card.inputs != current.plugs.head_card.inputs:
                raise ValueError("queued input references do not match the new release's Head contract")
            changed = self.store.switch_release(current.site_id, current.release_id, client.release_id)
            self.release_ids.add(client.release_id)
            self.clients.append(client)
            self.client = client
        self.poke()
        return changed

    def refresh_release(self, plug_store: Path, timeout: float = 5.0) -> int:
        """Use Status to select the latest installed release and rebind queued work to its client."""
        with self.client_lock:
            current = self.client
        selected = current.refresh_release(plug_store, timeout=timeout)
        return 0 if selected is current else self.switch_client(selected)

    def waiting(self) -> int:
        counts = self.store.counts()
        return counts.get(PENDING, 0) + counts.get(SENDING, 0)

    def run_sender(self) -> None:
        while not self.stopping:
            if not self.step():
                with self.condition:
                    if not self.stopping:
                        self.condition.wait(self.pause())

    def pause(self) -> float:
        with self.client_lock:
            client = self.client
        due = self.store.next_due(client.site_id, client.release_id)
        if due is None:
            return self.policy.idle_check
        return min(max(due - self.clock(), 0.005), self.policy.idle_check)

    def step(self) -> bool:
        """One round for one sender: end what has expired, then take and attempt the most urgent due request."""
        if self.plug_store is not None:
            try:
                self.refresh_release(self.plug_store, timeout=min(1.0, self.policy.attempt_deadline))
            except (NotAnswered, Rejected, MissingReleasePlugs):
                pass
        for late in self.store.expire():
            self.alert(late, "expired")
        self.store.purge(self.policy.keep_finished)
        with self.client_lock:
            client = self.client
        row = self.store.claim(client.site_id, client.release_id, self.policy.attempt_deadline + 2)
        if row is None:
            return False
        self.attempt(row)
        return True

    def attempt(self, row: Row) -> None:
        remaining = row.valid_until - self.clock()
        if remaining <= 0:
            self.end(row, "expired")
            return
        try:
            inputs = {name: np.load(path, allow_pickle=False) for name, path in row.inputs.items()}
        except (OSError, ValueError) as error:
            self.end(row, f"input unreadable: {error}")
            return
        try:
            with self.client_lock:
                client = self.client
            prediction = client.predict(
                inputs,
                deadline=min(self.policy.attempt_deadline, remaining),
                request_class=row.request_class,
                request_id=row.ticket,
            )
        except Rejected as error:
            self.end(row, f"refused: {error.code.name}: {error.details}")
        except InvalidOutput:
            self.end(row, "invalid output")
        except NotAnswered as error:
            self.store.retry(row.ticket, self.clock() + self.delay(row, error.retry_after), "no node answered")
            self.poke()
        except Exception as error:  # noqa: BLE001 - whatever stopped this request must not stop the sender
            self.end(row, f"could not be run: {type(error).__name__}: {error}")
        else:
            self.store.finish(row.ticket, encode(replace(prediction, queued_for=self.clock() - row.created_at)))
            self.poke()

    def delay(self, row: Row, retry_after: float | None) -> float:
        base = min(
            self.policy.backoff_start[row.request_class] * 2 ** (row.attempts - 1),
            self.policy.backoff_cap[row.request_class],
        )
        spread = 1 + self.jitter.uniform(-self.policy.jitter, self.policy.jitter)
        return max(base * spread, retry_after or 0.0)

    def end(self, row: Row, reason: str) -> None:
        if self.store.fail(row.ticket, reason):
            self.alert(row, reason)
        self.poke()

    def alert(self, row: Row, reason: str) -> None:
        if self.on_alert is not None:
            self.on_alert(row.ticket, row.request_class, reason)

    def poke(self) -> None:
        with self.condition:
            self.condition.notify_all()

    def close(self) -> None:
        self.stopping = True
        self.poke()
        for thread in self.threads:
            thread.join(self.policy.attempt_deadline + 2)
        self.threads.clear()
        self.store.close()
        for client in self.clients:
            client.close()


def encode(prediction: Prediction) -> str:
    return json.dumps(
        {
            "outputs": {
                name: {"dtype": str(values.dtype), "shape": list(values.shape), "values": values.ravel().tolist()}
                for name, values in prediction.outputs.items()
            },
            "labels": {name: list(labels) for name, labels in prediction.labels.items()},
            "release_id": prediction.release_id,
            "node": prediction.node,
            "attempts": prediction.attempts,
            "served_class": prediction.served_class,
            "queued_for": prediction.queued_for,
            "served_by": prediction.served_by,
            "forward_ms": prediction.forward_ms,
        }
    )


def decode(text: str) -> Prediction:
    found = json.loads(text)
    return Prediction(
        outputs={
            name: np.array(part["values"], dtype=np.dtype(part["dtype"])).reshape(part["shape"])
            for name, part in found["outputs"].items()
        },
        labels={name: tuple(labels) for name, labels in found["labels"].items()},
        release_id=found["release_id"],
        node=found["node"],
        attempts=found["attempts"],
        served_class=found["served_class"],
        queued_for=found["queued_for"],
        served_by=found.get("served_by"),
        forward_ms=found.get("forward_ms"),
    )
