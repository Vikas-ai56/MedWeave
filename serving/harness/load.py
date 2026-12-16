"""An open-loop load generator: requests arrive on a schedule whether or not earlier ones have finished.

Closed-loop generators (send, wait, send) slow down exactly when the system does and hide the queueing a
real hospital would feel. Here each request has a due time drawn up front (Poisson arrivals at the given
rate), and its latency is measured from that due time, not from when a thread got round to it.
"""

import random
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from serving.harness.stats import Outcome


@dataclass(frozen=True)
class Arrival:
    due: float
    site: str
    request_class: str


@dataclass(frozen=True)
class Answer:
    result: str
    node: str | None = None
    served_by: str | None = None
    served_class: str | None = None
    attempts: int = 0


Ask = Callable[[Arrival], Answer]


def schedule(rate: float, duration: float, mix: Sequence[tuple[str, str, float]], seed: int = 0) -> list[Arrival]:
    """Poisson arrivals at `rate` per second for `duration` seconds; `mix` is (site, class, weight) triples."""
    generator = random.Random(seed)
    weights = [weight for _, _, weight in mix]
    arrivals, moment = [], 0.0
    while True:
        moment += generator.expovariate(rate)
        if moment >= duration:
            return arrivals
        site, request_class, _ = generator.choices(mix, weights)[0]
        arrivals.append(Arrival(moment, site, request_class))


class Load:
    """Each request holds a thread until it is answered or gives up, so the pool must cover rate x deadline
    (a few hundred) or the generator itself becomes the queue; `generator_lag` in the report shows when it did."""

    def __init__(self, ask: Ask, arrivals: Sequence[Arrival], threads: int = 512) -> None:
        self.ask = ask
        self.arrivals = list(arrivals)
        self.pool = ThreadPoolExecutor(max_workers=threads, thread_name_prefix="load")
        self.outcomes: list[Outcome] = []
        self.lock = threading.Lock()
        self.begun = 0.0
        self.dispatcher = threading.Thread(target=self.dispatch, daemon=True)

    def now(self) -> float:
        return time.monotonic() - self.begun

    def start(self) -> "Load":
        self.begun = time.monotonic()
        self.dispatcher.start()
        return self

    def dispatch(self) -> None:
        for arrival in self.arrivals:
            pause = arrival.due - self.now()
            if pause > 0:
                time.sleep(pause)
            self.pool.submit(self.one, arrival)

    def one(self, arrival: Arrival) -> None:
        begun = self.now()
        try:
            answer = self.ask(arrival)
        except Exception:  # noqa: BLE001 - a failure of the harness itself must show up as a failed request, not vanish
            answer = Answer("error")
        outcome = Outcome(
            started=arrival.due,
            finished=self.now(),
            site=arrival.site,
            request_class=arrival.request_class,
            result=answer.result,
            node=answer.node,
            served_by=answer.served_by,
            served_class=answer.served_class,
            attempts=answer.attempts,
            begun=begun,
        )
        with self.lock:
            self.outcomes.append(outcome)

    def finish(self) -> list[Outcome]:
        self.dispatcher.join()
        self.pool.shutdown(wait=True)
        return sorted(self.outcomes, key=lambda item: item.started)
