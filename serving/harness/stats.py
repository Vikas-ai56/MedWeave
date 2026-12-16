"""What a run measured: one `Outcome` per request and the numbers worth reporting from a list of them."""

import math
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Outcome:
    started: float  # seconds since the run began, when the request was due (not when a thread picked it up)
    finished: float
    site: str
    request_class: str
    result: str  # ok | busy | unanswered | rejected | error
    node: str | None = None
    served_by: str | None = None
    served_class: str | None = None
    attempts: int = 0
    begun: float = 0.0  # when the load generator actually started it

    @property
    def lag(self) -> float:
        return max(0.0, self.begun - self.started)

    @property
    def latency(self) -> float:
        return self.finished - self.started

    @property
    def ok(self) -> bool:
        return self.result == "ok"


def percentile(values: Sequence[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, math.ceil(fraction * len(ordered)) - 1))]


def summarize(outcomes: Iterable[Outcome], span: float | None = None) -> dict:
    """Counts, availability (answered / asked), throughput (answers per second) and latency of the answered ones."""
    items = list(outcomes)
    answered = [item for item in items if item.ok]
    latencies = [item.latency for item in answered]
    if span is None:
        span = (max(item.finished for item in items) - min(item.started for item in items)) if items else 0.0
    return {
        "requests": len(items),
        "answered": len(answered),
        "availability": len(answered) / len(items) if items else None,
        "throughput_per_s": len(answered) / span if span > 0 else None,
        "p50_ms": scaled(percentile(latencies, 0.50)),
        "p95_ms": scaled(percentile(latencies, 0.95)),
        "p99_ms": scaled(percentile(latencies, 0.99)),
        "max_ms": scaled(max(latencies) if latencies else None),
        "generator_lag_p95_ms": scaled(percentile([item.lag for item in items], 0.95)),
        "refused_as_busy": sum(item.result == "busy" for item in items),
        "not_answered": sum(item.result == "unanswered" for item in items),
        "forwarded_share": (sum(bool(item.served_by and item.node and item.served_by != item.node) for item in answered) / len(answered))
        if answered
        else None,
        "served_by": dict(Counter(item.served_by for item in answered if item.served_by)),
        "served_class": dict(Counter(item.served_class for item in answered if item.served_class)),
    }


def by_class(outcomes: Iterable[Outcome], span: float | None = None) -> dict[str, dict]:
    items = list(outcomes)
    return {name: summarize([item for item in items if item.request_class == name], span) for name in sorted({item.request_class for item in items})}


def window(outcomes: Iterable[Outcome], start: float, end: float) -> list[Outcome]:
    """The requests due in [start, end)."""
    return [item for item in outcomes if start <= item.started < end]


def longest_outage(outcomes: Iterable[Outcome]) -> float:
    """The longest stretch, in seconds, during which every request due failed (0 if there was never a failure).

    A stretch runs from the first failed request to the next answered one, so it measures what a hospital that
    kept asking would have experienced."""
    ordered = sorted(outcomes, key=lambda item: item.started)
    worst, since = 0.0, None
    for item in ordered:
        if item.ok:
            if since is not None:
                worst = max(worst, item.started - since)
                since = None
        elif since is None:
            since = item.started
    if since is not None and ordered:
        worst = max(worst, ordered[-1].finished - since)
    return worst


def per_second(outcomes: Iterable[Outcome], horizon: float) -> list[dict]:
    """One row per second: requests due, answered, and the median latency of the answered."""
    rows = []
    items = list(outcomes)
    for second in range(math.ceil(horizon)):
        inside = window(items, second, second + 1)
        answered = [item.latency for item in inside if item.ok]
        rows.append({"t": second, "requests": len(inside), "answered": len(answered), "p50_ms": scaled(percentile(answered, 0.5))})
    return rows


def scaled(seconds: float | None) -> float | None:
    return None if seconds is None else round(seconds * 1000, 1)


def as_rows(outcomes: Iterable[Outcome]) -> list[dict]:
    return [asdict(item) for item in outcomes]
