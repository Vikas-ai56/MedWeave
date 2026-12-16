"""The harness against a real two-region cluster of processes: faults are real kills and the numbers are measured."""

import pytest

from serving.harness import Cluster
from serving.harness.runner import Event, drive, make_ask, phases, schedule
from serving.harness.stats import longest_outage


@pytest.fixture(scope="module")
def cluster(tmp_path_factory):
    with Cluster(tmp_path_factory.mktemp("cluster"), regions=("mumbai", "singapore"), wan_ms={("mumbai", "singapore"): 20}) as running:
        yield running


def test_a_killed_worker_is_covered_by_the_neighbour_and_comes_back(cluster):
    mumbai = cluster.sites["mumbai"]
    arrivals = schedule(15, 9.0, [(mumbai, "routine", 1.0)], seed=3)
    events = [
        Event(2.0, "kill", lambda: cluster.kill_worker("mumbai")),
        Event(5.0, "restart", lambda: cluster.start_worker("mumbai")),
    ]
    outcomes, fired = drive(make_ask(cluster, 3.0), arrivals, events)
    during = phases(outcomes, [("during", 2.5, 5.0)])["during"]
    assert [event["label"] for event in fired] == ["kill", "restart"]
    assert during["availability"] == 1.0
    assert during["forwarded_share"] == 1.0
    assert longest_outage(outcomes) == 0.0
    assert not cluster.members["mumbai"].worker.poll()  # running again


def test_a_hospital_that_only_knows_its_own_node_is_still_answered_through_that_nodes_neighbour(cluster):
    mumbai = cluster.sites["mumbai"]
    cluster.kill_worker("mumbai")
    try:
        alone = {region: [region] for region in cluster.regions}
        outcomes, _ = drive(make_ask(cluster, 1.0, alone), schedule(8, 2.0, [(mumbai, "routine", 1.0)], seed=4))
        assert outcomes
        assert all(outcome.ok for outcome in outcomes)
        assert all(outcome.served_by != outcome.node for outcome in outcomes)
    finally:
        cluster.start_worker("mumbai")


def test_distance_shows_up_in_the_latency_of_forwarded_answers(cluster):
    mumbai = cluster.sites["mumbai"]
    cluster.slow_link("mumbai", "singapore", 120)
    cluster.kill_worker("mumbai")
    try:
        outcomes, _ = drive(make_ask(cluster, 3.0), schedule(8, 2.0, [(mumbai, "routine", 1.0)], seed=5))
        slow = [outcome.latency for outcome in outcomes if outcome.ok]
        assert slow
        assert min(slow) > 0.24  # a round trip over the 120 ms link
    finally:
        cluster.slow_link("mumbai", "singapore", 20)
        cluster.start_worker("mumbai")
