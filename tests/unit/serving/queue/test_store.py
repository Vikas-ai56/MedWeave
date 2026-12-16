"""The queue file: what is written is on disk before the call returns, claiming is atomic, order is by class
then age, a sender that dies loses nothing, and finished rows are handed over once."""

import os
import stat
import threading

import pytest

from serving.client.store import DONE, FAILED, PENDING, SENDING, Store
from serving.contract import RequestClass

SITE, RELEASE = "inst-1", "r" * 64


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def store(tmp_path, clock):
    opened = Store(tmp_path / "queue.sqlite", clock)
    yield opened
    opened.close()


def add(store, ticket, request_class=RequestClass.ROUTINE, valid_for=3600.0, site=SITE, release=RELEASE):
    store.add(ticket, site, release, request_class, {"image": f"/data/{ticket}.npy"}, valid_for)


def test_a_request_is_on_disk_the_moment_add_returns(tmp_path, clock):
    first = Store(tmp_path / "q.sqlite", clock)
    add(first, "t1")

    second = Store(tmp_path / "q.sqlite", clock)  # another connection, as after a crash and restart
    row = second.get("t1")

    assert (row.state, row.attempts, row.inputs) == (PENDING, 0, {"image": "/data/t1.npy"})
    assert row.valid_until == 1000.0 + 3600.0


@pytest.mark.skipif(os.name != "posix", reason="Unix mode bits do not describe Windows ACLs")
def test_the_queue_files_can_be_read_by_their_owner_only(tmp_path, clock):
    store = Store(tmp_path / "q.sqlite", clock)
    add(store, "t1")

    modes = {path.name: stat.S_IMODE(path.stat().st_mode) for path in tmp_path.glob("q.sqlite*")}

    assert "q.sqlite" in modes
    assert all(mode & 0o077 == 0 for mode in modes.values()), modes


def test_the_most_urgent_class_goes_first_then_the_oldest(store, clock):
    for ticket, request_class in (
        ("batch-old", RequestClass.BATCH),
        ("routine-old", RequestClass.ROUTINE),
        ("routine-new", RequestClass.ROUTINE),
        ("urgent-new", RequestClass.URGENT),
    ):
        add(store, ticket, request_class)
        clock.now += 1

    order = [store.claim(SITE, RELEASE, 10).ticket for _ in range(4)]

    assert order == ["urgent-new", "routine-old", "routine-new", "batch-old"]
    assert store.claim(SITE, RELEASE, 10) is None


def test_a_request_waits_for_its_next_attempt_time(store, clock):
    add(store, "t1")
    store.claim(SITE, RELEASE, 10)
    store.retry("t1", clock.now + 30, "no node answered")

    assert store.claim(SITE, RELEASE, 10) is None
    assert store.next_due(SITE, RELEASE) == clock.now + 30
    clock.now += 30
    assert store.claim(SITE, RELEASE, 10).attempts == 2


def test_a_request_is_only_for_its_own_site_and_release(store):
    add(store, "other-release", release="x" * 64)
    add(store, "other-site", site="inst-2")

    assert store.claim(SITE, RELEASE, 10) is None
    assert store.claim("inst-2", RELEASE, 10).ticket == "other-site"


def test_two_senders_never_take_the_same_request(tmp_path, clock):
    path = tmp_path / "q.sqlite"
    Store(path, clock)
    for number in range(40):
        add(Store(path, clock), f"t{number}")
    taken: list[str] = []
    lock = threading.Lock()

    def sender():
        mine = Store(path, clock)
        while (row := mine.claim(SITE, RELEASE, 600)) is not None:
            with lock:
                taken.append(row.ticket)

    threads = [threading.Thread(target=sender) for _ in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(30)

    assert sorted(taken) == sorted(f"t{number}" for number in range(40))


def test_a_sender_that_dies_leaves_its_request_to_be_taken_again_when_the_lease_ends(store, clock):
    add(store, "t1")
    store.claim(SITE, RELEASE, lease=7)  # the sender dies here and never reports back

    assert store.claim(SITE, RELEASE, 7) is None
    assert store.get("t1").state == SENDING
    clock.now += 7
    again = store.claim(SITE, RELEASE, 7)

    assert (again.ticket, again.attempts) == ("t1", 2)


def test_a_request_that_stopped_being_worth_answering_is_ended_and_reported_once(store, clock):
    add(store, "short", RequestClass.URGENT, valid_for=60)
    add(store, "long", valid_for=3600)
    clock.now += 61

    late = store.expire()

    assert [row.ticket for row in late] == ["short"]
    assert store.get("short").state == FAILED
    assert "expired" in store.get("short").reason
    assert store.get("long").state == PENDING
    assert store.expire() == []
    assert store.claim(SITE, RELEASE, 10).ticket == "long"


def test_a_request_being_sent_is_not_expired_under_its_sender(store, clock):
    add(store, "t1", valid_for=5)
    store.claim(SITE, RELEASE, lease=20)
    clock.now += 6

    assert store.expire() == []
    store.finish("t1", '{"answer": 1}')
    assert store.get("t1").state == DONE


def test_a_request_whose_sender_died_expires_once_its_lease_is_gone(store, clock):
    add(store, "t1", valid_for=5)
    store.claim(SITE, RELEASE, lease=10)
    clock.now += 11

    assert [row.ticket for row in store.expire()] == ["t1"]


def test_a_finished_request_cannot_be_changed_by_a_late_sender(store):
    add(store, "t1")
    store.claim(SITE, RELEASE, 10)
    store.finish("t1", '{"answer": 1}')

    assert not store.fail("t1", "too late")
    store.finish("t1", '{"answer": 2}')
    store.retry("t1", 0)

    row = store.get("t1")
    assert (row.state, row.result) == (DONE, '{"answer": 1}')


def test_a_finished_request_is_handed_over_once_and_an_unfinished_one_is_not_handed_over(store):
    add(store, "done")
    add(store, "waiting")
    store.claim(SITE, RELEASE, 10)
    store.finish("done", '{"answer": 1}')

    assert store.take("waiting") is None
    assert store.get("waiting") is not None
    assert store.take("done").result == '{"answer": 1}'
    assert store.take("done") is None
    assert store.get("done") is None


def test_finished_requests_nobody_took_are_deleted_after_their_keep_time(store, clock):
    add(store, "answered")
    add(store, "refused")
    add(store, "waiting")
    store.claim(SITE, RELEASE, 10)
    store.finish("answered", "{}")
    store.fail("refused", "PERMISSION_DENIED")
    clock.now += 100

    assert store.purge(keep=3600) == 0
    clock.now += 3600
    assert store.purge(keep=3600) == 2
    assert store.counts() == {PENDING: 1}
