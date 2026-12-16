"""Run a load against a cluster while faults happen on a timeline, and cut the result into phases."""

import itertools
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from serving.client import NotAnswered, Rejected
from serving.contract import RequestClass
from serving.harness.cluster import Cluster
from serving.harness.load import Answer, Arrival, Ask, Load, schedule
from serving.harness.stats import (
    Outcome,
    by_class,
    longest_outage,
    per_second,
    summarize,
    window,
)


@dataclass(frozen=True)
class Event:
    at: float
    label: str
    action: Callable[[], None]


def make_ask(
    cluster: Cluster, deadline: float, order: dict[str, Sequence[str]] | None = None, images: int = 16
) -> Ask:
    """A function that answers one arrival through a real client of the arrival's hospital."""
    pictures = np.load(cluster.images)["test_images"][:images]
    by_site = {site: region for region, site in cluster.sites.items()}
    clients = {site: cluster.client(region, (order or {}).get(region)) for site, region in by_site.items()}
    counter = itertools.count()
    lock = threading.Lock()

    def ask(arrival: Arrival) -> Answer:
        with lock:
            index = next(counter) % len(pictures)
        try:
            prediction = clients[arrival.site].predict(
                {"image": pictures[index : index + 1]},
                deadline=deadline,
                request_class=RequestClass(arrival.request_class),
            )
        except NotAnswered as unanswered:
            return Answer("busy" if unanswered.retry_after is not None else "unanswered", attempts=len(unanswered.attempts))
        except Rejected:
            return Answer("rejected")
        return Answer(
            "ok",
            node=prediction.node,
            served_by=prediction.served_by or prediction.node,
            served_class=prediction.served_class,
            attempts=prediction.attempts,
        )

    return ask


def drive(ask: Ask, arrivals: Sequence[Arrival], events: Sequence[Event] = ()) -> tuple[list[Outcome], list[dict]]:
    """Play the arrivals and fire each event at its time; return the outcomes and when each event really fired."""
    load = Load(ask, arrivals).start()
    fired = []
    for event in sorted(events, key=lambda item: item.at):
        pause = event.at - load.now()
        if pause > 0:
            time.sleep(pause)
        started = load.now()
        event.action()
        fired.append({"label": event.label, "at": round(started, 2), "took_s": round(load.now() - started, 2)})
    return load.finish(), fired


def phases(outcomes: Sequence[Outcome], bounds: Sequence[tuple[str, float, float]]) -> dict[str, dict]:
    return {name: summarize(window(outcomes, start, end), end - start) | {"outage_s": round(longest_outage(window(outcomes, start, end)), 2)} for name, start, end in bounds}


def uniform_mix(cluster: Cluster, request_class: str = "routine") -> list[tuple[str, str, float]]:
    return [(site, request_class, 1.0) for site in cluster.sites.values()]


def full_report(outcomes: Sequence[Outcome], horizon: float) -> dict:
    return {"overall": summarize(outcomes, horizon), "by_class": by_class(outcomes, horizon), "timeline": per_second(outcomes, horizon)}


__all__ = ["Event", "drive", "full_report", "make_ask", "phases", "schedule", "uniform_mix"]
