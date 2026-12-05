"""The durable aggregation window (T5.3), written once for every backend.

A backend fixture provides, besides `connect()` and `expire_leader()`, `expire_window_deadline(run,
parent)`: the window's deadline passes now (in memory: its clock; in etcd: the deadline lease is
revoked, as its expiry would delete the key).
"""

import pytest
from contract import (
    HOSPITALS,
    MANIFEST,
    RUN,
    admitted,
    artifact,
    assignment,
    contribution,
    evidence,
    publication,
    stale,
    unchanged,
)

from coordinator.control.records import AttemptRef, AttemptStatus, Verdict, WindowRecord

DEADLINE = 120.0


def pinned(owners=HOSPITALS, base: int = 0) -> tuple[tuple[str, str], ...]:
    return tuple((owner, f"{RUN}/v{base}-{owner}/1") for owner in sorted(owners))


def window(owners=HOSPITALS, floor: int = 3, base: int = 0, deadline: float = DEADLINE) -> WindowRecord:
    return WindowRecord(RUN, base, pinned(owners, base), 4, floor, deadline)


class WindowContract:
    @pytest.fixture
    def store(self, backend):
        return backend.connect()

    @pytest.fixture
    def opened(self, store):
        fence = store.acquire_leadership(HOSPITALS[0])
        assert store.open_run(fence, MANIFEST, artifact("v0")).verdict is Verdict.RECORDED
        return fence

    def test_a_window_opens_once_on_the_head_with_its_terms_pinned(self, backend, store, opened):
        first = store.open_window(opened, window())
        assert (first.verdict, first.window) == (Verdict.RECORDED, window())
        assert backend.connect().window(RUN, 0) == window()  # another client reads the same record
        assert 0 < store.window_remaining(RUN, 0) <= DEADLINE
        again = unchanged(store, lambda: store.open_window(opened, window()))
        assert (again.verdict, again.window) == (Verdict.ALREADY, window())  # no reset: same record, same deadline
        assert unchanged(store, lambda: store.open_window(opened, window(floor=2))).verdict is Verdict.CONFLICT
        assert store.window(RUN, 1) is None and store.window_remaining(RUN, 1) is None

    @pytest.mark.parametrize(
        "terms, verdict",
        [
            (window(base=1), Verdict.PARENT_MOVED),
            (window(floor=5), Verdict.REJECTED),
            (WindowRecord(RUN, 0, (("witness-w", f"{RUN}/v0-witness-w/1"),), 4, 1, DEADLINE), Verdict.REJECTED),
            (WindowRecord(RUN, 0, tuple(reversed(pinned())), 4, 3, DEADLINE), Verdict.REJECTED),
            (WindowRecord(RUN, 0, (("hospital-a", "other-run/v0-hospital-a/1"),), 4, 1, DEADLINE), Verdict.REJECTED),
            (WindowRecord(RUN, 0, pinned(), 4, 3, DEADLINE, "complete", ()), Verdict.REJECTED),
        ],
        ids=["not-the-head", "floor-above-owners", "not-a-participant", "owners-out-of-order", "other-run", "born-frozen"],
    )
    def test_a_window_that_could_not_be_honoured_is_not_opened(self, store, opened, terms, verdict):
        assert unchanged(store, lambda: store.open_window(opened, terms)).verdict is verdict

    def test_a_complete_cohort_freezes_once_and_is_exactly_what_publishes(self, backend, store, opened):
        store.open_window(opened, window())
        made = [admitted(store, opened, owner) for owner in HOSPITALS]
        cohort = tuple(c.contribution_id for c in made)
        assert unchanged(store, lambda: store.publish(opened, publication(0, made))).verdict is Verdict.REJECTED  # not frozen yet
        frozen = store.freeze_window(opened, RUN, 0, "complete", cohort)
        assert (frozen.verdict, frozen.window.frozen, frozen.window.closure) == (Verdict.RECORDED, cohort, "complete")
        assert backend.connect().window(RUN, 0).frozen == cohort  # what a replacement leader reads
        assert unchanged(store, lambda: store.freeze_window(opened, RUN, 0, "complete", cohort)).verdict is Verdict.ALREADY
        assert unchanged(store, lambda: store.freeze_window(opened, RUN, 0, "deadline", cohort[:3])).verdict is Verdict.CONFLICT
        assert unchanged(store, lambda: store.publish(opened, publication(0, made[:3]))).verdict is Verdict.REJECTED
        assert store.publish(opened, publication(0, made)).verdict is Verdict.RECORDED
        assert store.publish(opened, publication(0, made)).verdict is Verdict.ALREADY  # a replay

    def test_the_cohort_is_the_pinned_attempts_admitted_when_it_freezes(self, store, opened):
        store.open_window(opened, window())
        made = [admitted(store, opened, owner) for owner in HOSPITALS[:3]]
        cohort = tuple(c.contribution_id for c in made)
        for closure, frozen in [("complete", cohort), ("deadline", cohort[:2]), ("deadline", (*cohort, f"{RUN}/v0-hospital-d/1"))]:
            assert unchanged(store, lambda c=closure, f=frozen: store.freeze_window(opened, RUN, 0, c, f)).verdict is Verdict.REJECTED

    def test_a_deadline_closure_needs_the_store_clock_past_the_deadline(self, backend, store, opened):
        store.open_window(opened, window())
        made = [admitted(store, opened, owner) for owner in HOSPITALS[:3]]
        cohort = tuple(c.contribution_id for c in made)
        assert unchanged(store, lambda: store.freeze_window(opened, RUN, 0, "deadline", cohort)).verdict is Verdict.REJECTED
        backend.expire_window_deadline(RUN, 0)
        assert store.window_remaining(RUN, 0) == 0
        assert store.freeze_window(opened, RUN, 0, "deadline", cohort).verdict is Verdict.RECORDED
        assert store.publish(opened, publication(0, made)).verdict is Verdict.RECORDED
        head = store.head(RUN)
        assert head.consumed == cohort and store.cursor(RUN, HOSPITALS[3]) == 0

    def test_below_the_floor_the_window_freezes_with_nothing_to_publish(self, backend, store, opened):
        store.open_window(opened, window())
        made = [admitted(store, opened, owner) for owner in HOSPITALS[:2]]
        cohort = tuple(c.contribution_id for c in made)
        assert unchanged(store, lambda: store.freeze_window(opened, RUN, 0, "below_floor", cohort)).verdict is Verdict.REJECTED
        backend.expire_window_deadline(RUN, 0)
        assert unchanged(store, lambda: store.freeze_window(opened, RUN, 0, "deadline", cohort)).verdict is Verdict.REJECTED
        assert store.freeze_window(opened, RUN, 0, "below_floor", cohort).verdict is Verdict.RECORDED
        assert unchanged(store, lambda: store.publish(opened, publication(0, made))).verdict is Verdict.REJECTED
        assert store.head(RUN).version == 0

    def test_nothing_more_is_admitted_to_a_frozen_window(self, backend, store, opened):
        store.open_window(opened, window())
        made = [admitted(store, opened, owner) for owner in HOSPITALS[:3]]
        late = assignment(opened, HOSPITALS[3])
        store.assign(opened, late)
        backend.expire_window_deadline(RUN, 0)
        store.freeze_window(opened, RUN, 0, "deadline", tuple(c.contribution_id for c in made))
        late_made = contribution(late)
        refused = unchanged(store, lambda: store.admit(opened, late_made, evidence(late_made)))
        assert refused.verdict is Verdict.SUPERSEDED and "frozen" in refused.reason
        again = unchanged(store, lambda: store.admit(opened, made[0], evidence(made[0])))
        assert again.verdict is Verdict.ALREADY  # an identical redelivery still gets its recorded outcome
        assert store.attempt(RUN, AttemptRef(late.task_id, 1)).status is AttemptStatus.OPEN

    def test_window_writes_are_fenced(self, backend, store, opened):
        store.open_window(opened, window())
        made = [admitted(store, opened, owner) for owner in HOSPITALS]
        backend.expire_leader()
        successor = backend.connect()
        fresh = successor.acquire_leadership(HOSPITALS[1])
        cohort = tuple(c.contribution_id for c in made)
        stale(store, lambda: store.freeze_window(opened, RUN, 0, "complete", cohort))
        stale(store, lambda: store.open_window(opened, window(floor=2)))
        assert successor.freeze_window(fresh, RUN, 0, "complete", cohort).verdict is Verdict.RECORDED
