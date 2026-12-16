"""The experiments. Each starts its own cluster, applies a load and a fault timeline, and returns a report
(plain dicts) that says what happened phase by phase. What each one is meant to show is in its docstring."""

from collections.abc import Callable
from pathlib import Path

from serving.harness.cluster import Cluster
from serving.harness.runner import (
    Event,
    drive,
    full_report,
    make_ask,
    phases,
    schedule,
    uniform_mix,
)
from serving.harness.stats import summarize, window

Scenario = Callable[[Path, dict], dict]


def baseline(folder: Path, options: dict) -> dict:
    """Healthy cluster, steady load: the reference latency and throughput everything else is compared to."""
    rate, duration = options.get("rate", 30.0), options.get("duration", 15.0)
    with Cluster(folder, service_ms=options.get("service_ms", 0.0)) as cluster:
        outcomes, _ = drive(make_ask(cluster, 3.0), schedule(rate, duration, uniform_mix(cluster)))
    return {"scenario": "baseline", "offered_per_s": rate, "duration_s": duration, **full_report(outcomes, duration)}


def worker_failure(folder: Path, options: dict) -> dict:
    """One region's workers die for a while. Three ways to meet it, same fault, same load:
    `alone` (hospital sees only its own node and nobody helps), `failover` (the hospital's client tries other
    nodes), `neighbours` (the node itself hands the request to a neighbour)."""
    rate, duration = options.get("rate", 20.0), options.get("duration", 24.0)
    down, up = options.get("down_at", 6.0), options.get("up_at", 16.0)
    report = {"scenario": "worker-failure", "offered_per_s": rate, "fault": f"mumbai workers killed at {down}s, restarted at {up}s", "variants": {}}
    for variant in ("alone", "failover", "neighbours"):
        with Cluster(folder / variant, peering=variant == "neighbours") as cluster:
            order = {region: [region] for region in cluster.regions} if variant == "alone" else None
            mix = [(cluster.sites["mumbai"], "routine", 1.0)]
            events = [Event(down, "kill mumbai worker", lambda: cluster.kill_worker("mumbai")), Event(up, "restart mumbai worker", lambda: cluster.start_worker("mumbai"))]
            outcomes, fired = drive(make_ask(cluster, 3.0, order), schedule(rate, duration, mix), events)
        bounds = [("before", 0, down), ("during", down, up), ("after", up + 1, duration)]
        report["variants"][variant] = {"events": fired, "phases": phases(outcomes, bounds), "timeline": full_report(outcomes, duration)["timeline"]}
    return report


def node_failure(folder: Path, options: dict) -> dict:
    """A whole regional node dies. Hospitals in that region must fail over to another node; others never notice."""
    rate, duration = options.get("rate", 20.0), options.get("duration", 24.0)
    down, up = options.get("down_at", 6.0), options.get("up_at", 16.0)
    with Cluster(folder) as cluster:
        mix = [(cluster.sites["mumbai"], "routine", 1.0), (cluster.sites["tokyo"], "routine", 1.0)]
        events = [Event(down, "kill mumbai node", lambda: cluster.kill_node("mumbai")), Event(up, "restart mumbai node", lambda: cluster.start_node("mumbai"))]
        outcomes, fired = drive(make_ask(cluster, 3.0), schedule(rate, duration, mix), events)
    bounds = [("before", 0, down), ("during", down, up), ("after", up + 2, duration)]
    mumbai, tokyo = cluster.sites["mumbai"], cluster.sites["tokyo"]
    return {
        "scenario": "node-failure",
        "offered_per_s": rate,
        "events": fired,
        "mumbai hospital": phases([o for o in outcomes if o.site == mumbai], bounds),
        "tokyo hospital": phases([o for o in outcomes if o.site == tokyo], bounds),
    }


def worker_hang(folder: Path, options: dict) -> dict:
    """A worker that is alive but answers nothing (frozen process). Slower to notice than a dead one: the node
    must give up at the deadline, and later requests skip it."""
    rate, duration = options.get("rate", 20.0), options.get("duration", 20.0)
    down, up = options.get("down_at", 5.0), options.get("up_at", 14.0)
    with Cluster(folder) as cluster:
        mix = [(cluster.sites["mumbai"], "routine", 1.0)]
        events = [Event(down, "freeze mumbai worker", lambda: cluster.freeze_worker("mumbai")), Event(up, "thaw mumbai worker", lambda: cluster.thaw_worker("mumbai"))]
        outcomes, fired = drive(make_ask(cluster, 3.0), schedule(rate, duration, mix), events)
    return {"scenario": "worker-hang", "events": fired, "phases": phases(outcomes, [("before", 0, down), ("during", down, up), ("after", up + 1, duration)]), "timeline": full_report(outcomes, duration)["timeline"]}


def priority_flood(folder: Path, options: dict) -> dict:
    """Batch work floods the cluster far beyond its capacity while Mumbai sends a few urgent requests.
    Urgent should keep its latency; batch pays."""
    duration = options.get("duration", 20.0)
    with Cluster(folder, capacity=2, max_queue=16, service_ms=options.get("service_ms", 60.0), peering=options.get("peering", True)) as cluster:
        sites = cluster.sites
        arrivals = sorted(
            [*schedule(options.get("flood_rate", 120.0), duration, [(sites[r], "batch", 1.0) for r in ("singapore", "tokyo", "sydney")], seed=1),
             *schedule(options.get("urgent_rate", 5.0), duration, [(sites["mumbai"], "urgent", 1.0)], seed=2)],
            key=lambda arrival: arrival.due,
        )
        order = {region: [region] for region in cluster.regions}
        order["singapore"] = ["mumbai", "singapore"]  # the flood is aimed at Mumbai's node
        order["tokyo"] = ["mumbai", "tokyo"]
        order["sydney"] = ["mumbai", "sydney"]
        outcomes, _ = drive(make_ask(cluster, 2.0, order), arrivals)
    return {"scenario": "priority-flood", "offered_batch_per_s": options.get("flood_rate", 120.0), **full_report(outcomes, duration)}


def scale_out(folder: Path, options: dict) -> dict:
    """Horizontal scalability: the same per-node load on 1, 2, 3 and 4 nodes. Goodput (answers per second)
    should grow with the number of nodes while each node stays saturated. Each hospital uses only its own node."""
    per_node = options.get("per_node_rate", 45.0)
    duration = options.get("duration", 12.0)
    rows = []
    for count in (1, 2, 3, 4):
        regions = ("mumbai", "singapore", "tokyo", "sydney")[:count]
        with Cluster(folder / f"n{count}", regions=regions, capacity=4, max_queue=16, service_ms=options.get("service_ms", 60.0), peering=False) as cluster:
            order = {region: [region] for region in cluster.regions}
            outcomes, _ = drive(make_ask(cluster, 2.0, order), schedule(per_node * count, duration, uniform_mix(cluster)))
        steady = window(outcomes, 2.0, duration)
        rows.append({"nodes": count, "offered_per_s": per_node * count, **summarize(steady, duration - 2.0)})
    return {"scenario": "scale-out", "rows": rows}


def scale_up(folder: Path, options: dict) -> dict:
    """Vertical scalability: one node, more slots per node (`capacity`). Goodput should grow with it."""
    duration = options.get("duration", 12.0)
    rows = []
    for capacity in (1, 2, 4, 8):
        with Cluster(folder / f"c{capacity}", regions=("mumbai",), capacity=capacity, max_queue=16, service_ms=options.get("service_ms", 40.0), peering=False) as cluster:
            outcomes, _ = drive(make_ask(cluster, 2.0), schedule(options.get("rate", 400.0), duration, uniform_mix(cluster)))
        rows.append({"capacity": capacity, **summarize(window(outcomes, 2.0, duration), duration - 2.0)})
    return {"scenario": "scale-up", "rows": rows}


SCENARIOS: dict[str, Scenario] = {
    "baseline": baseline,
    "worker-failure": worker_failure,
    "worker-hang": worker_hang,
    "node-failure": node_failure,
    "priority-flood": priority_flood,
    "scale-out": scale_out,
    "scale-up": scale_up,
}

# One load-generating process can drive roughly 200 requests per second (each request runs a Head and a Tail
# and a gRPC call); above that the generator, not the cluster, is what is measured. Reports flag it ("gen lag").
