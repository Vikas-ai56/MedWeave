"""Choosing a neighbour: which reports count, what the wait is worth, who is nearest in time, and when a
neighbour is "faster" than this node. No sockets are used; reports are recorded by hand."""

import pytest

from serving.contract import RequestClass
from serving.node import Health, Peers, PeerSpec, Tls, parse_peer
from serving.node.peering import expected_wait
from serving.node.scheduler import Policy, Scheduler
from serving.pki import create_authority, issue_peer
from serving.wire import inference_pb2 as pb

URGENT, ROUTINE, BATCH = RequestClass.URGENT, RequestClass.ROUTINE, RequestClass.BATCH
KEY = "release-1"


def report(running=0, capacity=4, urgent=0, routine=0, batch=0, service=0.05, serving=(KEY,)):
    load = pb.NodeLoad(
        running=running,
        capacity=capacity,
        queued_urgent=urgent,
        queued_routine=routine,
        queued_batch=batch,
        service_seconds=service,
    )
    return pb.PeerReport(load=load, serving=list(serving))


class Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


@pytest.fixture
def peers(tmp_path):
    create_authority(tmp_path)
    certificate, key = issue_peer(tmp_path, "node-a")
    clock = Clock()
    found = Peers(
        [PeerSpec("near", "127.0.0.1:1"), PeerSpec("far", "127.0.0.1:2")],
        Tls(tmp_path / "ca.crt", certificate, key),
        interval=1.0,
        margin=0.02,
        clock=clock,
        poll=False,
    )
    found.clock_control = clock
    yield found
    found.close()


def names(candidates):
    return [candidate.peer.name for candidate in candidates]


def test_an_idle_neighbour_expects_no_wait():
    assert expected_wait(report(), URGENT) == 0.0


def test_a_full_neighbour_expects_to_wait_for_one_run_to_finish_and_then_the_queue_ahead():
    assert expected_wait(report(running=4, capacity=4, service=0.2), ROUTINE) == pytest.approx(0.05)
    assert expected_wait(report(running=4, capacity=4, routine=4, service=0.2), ROUTINE) == pytest.approx(0.25)


def test_urgent_does_not_wait_behind_routine_and_routine_does_not_wait_behind_batch():
    busy = report(running=4, capacity=4, urgent=0, routine=8, batch=8, service=0.2)
    assert expected_wait(busy, URGENT) == pytest.approx(0.05)
    assert expected_wait(busy, ROUTINE) == pytest.approx(0.45)
    assert expected_wait(busy, BATCH) == pytest.approx(0.85)


def test_it_matches_the_wait_the_scheduler_would_quote_itself():
    scheduler = Scheduler(Policy(capacity=1, max_queue=8))
    assert scheduler.quote(ROUTINE, KEY) == 0.0
    with scheduler.slot(site="s", key=KEY, effective=ROUTINE, deadline_at=scheduler.clock() + 5):
        load = scheduler.load()
        mine = pb.PeerReport(
            load=pb.NodeLoad(running=load.running, capacity=load.capacity, service_seconds=load.service), serving=[KEY]
        )
        assert scheduler.quote(ROUTINE, KEY) == pytest.approx(expected_wait(mine, ROUTINE))
        assert scheduler.quote(ROUTINE, KEY) > 0


def test_nearest_in_time_comes_first_and_distance_counts_as_much_as_wait(peers):
    peers.record("near", report(running=4, service=0.2), rtt=0.01)  # wait 0.05, cost 0.06
    peers.record("far", report(), rtt=0.03)  # wait 0, cost 0.03
    assert names(peers.candidates(KEY, ROUTINE, remaining=1.0)) == ["far", "near"]


def test_a_neighbour_that_cannot_serve_this_release_is_not_a_candidate(peers):
    peers.record("near", report(serving=()), rtt=0.01)
    peers.record("far", report(serving=("other",)), rtt=0.01)
    assert peers.candidates(KEY, ROUTINE, remaining=1.0) == []


def test_a_report_that_has_gone_stale_is_not_trusted(peers):
    peers.record("near", report(), rtt=0.01)
    peers.clock_control.now += 3.5
    assert peers.candidates(KEY, ROUTINE, remaining=1.0) == []


def test_a_neighbour_that_cannot_answer_inside_the_time_left_is_not_a_candidate(peers):
    peers.record("near", report(running=4, service=0.4), rtt=0.05)  # 0.1 wait + 0.05 rtt + 0.4 service = 0.55
    peers.record("far", report(service=0.05), rtt=0.2)  # 0 wait + 0.2 rtt + 0.05 service
    assert names(peers.candidates(KEY, ROUTINE, remaining=0.3)) == ["far"]
    assert peers.candidates(KEY, ROUTINE, remaining=0.2) == []
    assert names(peers.candidates(KEY, ROUTINE, remaining=1.0)) == ["near", "far"]


def test_a_neighbour_is_faster_only_if_it_beats_this_node_by_the_margin(peers):
    peers.record("near", report(), rtt=0.01)
    assert names(peers.candidates(KEY, URGENT, remaining=1.0, beat=0.05)) == ["near"]
    assert peers.candidates(KEY, URGENT, remaining=1.0, beat=0.03) == []  # 0.01 + margin 0.02 is not less than 0.03
    assert peers.candidates(KEY, URGENT, remaining=1.0, beat=0.0) == []


def test_a_neighbour_that_did_not_answer_is_left_alone_for_the_cooldown(peers):
    peers.record("near", report(), rtt=0.01)
    peers.cooling["near"] = peers.clock() + 2.0
    assert peers.candidates(KEY, ROUTINE, remaining=1.0) == []
    peers.clock_control.now += 2.1
    peers.record("near", report(), rtt=0.01)
    assert names(peers.candidates(KEY, ROUTINE, remaining=1.0)) == ["near"]


def test_round_trip_times_are_smoothed(peers):
    peers.record("near", report(), rtt=0.10)
    peers.record("near", report(), rtt=0.20)
    assert peers.seen["near"].rtt == pytest.approx(0.13)


def test_a_neighbour_is_written_name_equals_address():
    assert parse_peer("frankfurt=10.0.0.4:7001") == PeerSpec("frankfurt", "10.0.0.4:7001")
    for bad in ("frankfurt", "=10.0.0.4:7001", "frankfurt="):
        with pytest.raises(ValueError):
            parse_peer(bad)


def test_the_workers_are_marked_down_for_the_cooldown_and_a_success_clears_the_mark():
    clock = Clock()
    health = Health(cooldown=3.0, clock=clock)
    assert not health.is_down(KEY)
    health.failed(KEY)
    assert health.is_down(KEY)
    clock.now += 3.1
    assert not health.is_down(KEY)
    health.failed(KEY)
    health.worked(KEY)
    assert not health.is_down(KEY)
