"""The aggregation window on a controllable clock: pinned terms, closing rules, frozen ids, late arrivals."""

import itertools
from dataclasses import replace

import pytest
from policy_cases import BUDGET, FakeClock, assignment, contribution

from coordinator.policy.spec import PolicyError, SyncFedAvgPolicy
from coordinator.policy.window import AggregationWindow, Closure, Screen, WindowState

OWNERS = ("inst-1", "inst-2", "inst-3", "inst-4")
POLICY = SyncFedAvgPolicy("samples", floor=3, deadline=60.0)


def window(clock: FakeClock, owners=OWNERS, policy=POLICY) -> AggregationWindow:
    return AggregationWindow.open([assignment(owner) for owner in owners], policy, clock)


def test_opening_pins_the_terms():
    clock = FakeClock(100.0)
    terms = window(clock).terms
    assert (terms.run_id, terms.parent_version, terms.work_budget, terms.floor) == ("run-1", 0, BUDGET, 3)
    assert terms.eligible == tuple((owner, f"run-1/r1-{owner}/1") for owner in OWNERS)
    assert (terms.opened_at, terms.deadline) == (100.0, 160.0)


@pytest.mark.parametrize(
    "assignments, message",
    [
        ([assignment("inst-1"), assignment("inst-2", base="1")], "base_version"),
        ([assignment("inst-1"), assignment("inst-2", budget=BUDGET + 1)], "work_budget"),
        ([assignment("inst-1"), assignment("inst-1", attempt=2)], "one pinned attempt per owner"),
        ([assignment("inst-1"), assignment("inst-2")], "floor 3 exceeds"),
        ([], "at least one"),
    ],
    ids=["mixed-parents", "mixed-budgets", "two-attempts-one-owner", "floor-above-owners", "empty"],
)
def test_a_window_that_could_not_be_merged_is_not_opened(assignments, message):
    with pytest.raises(PolicyError, match=message):
        AggregationWindow.open(assignments, POLICY, FakeClock())


def test_it_closes_complete_as_soon_as_every_owner_is_in_and_freezes_them_in_owner_order():
    for order in itertools.permutations(OWNERS):
        w = window(FakeClock())
        verdicts = [w.accept(contribution(owner)).verdict for owner in order]
        assert verdicts == [Screen.ACCEPTED] * 4
        assert (w.state, w.closure) == (WindowState.CLOSED, Closure.COMPLETE)
        assert [c.assignment.owner_id for c in w.frozen] == list(OWNERS)
        assert w.excluded == ()


def test_at_the_deadline_a_partial_cohort_at_the_floor_is_frozen_and_later_arrivals_are_late():
    clock = FakeClock()
    w = window(clock)
    for owner in ("inst-3", "inst-1", "inst-2"):
        assert w.accept(contribution(owner)).verdict is Screen.ACCEPTED
    clock.advance(59.999)
    assert w.close_if_due() is None and w.state is WindowState.OPEN
    clock.advance(0.001)  # the deadline itself closes the window
    assert w.close_if_due() is Closure.DEADLINE and w.state is WindowState.CLOSED
    frozen = w.frozen
    assert [c.assignment.owner_id for c in frozen] == ["inst-1", "inst-2", "inst-3"] and w.excluded == ("inst-4",)

    late = w.accept(contribution("inst-4"))
    assert late.verdict is Screen.LATE and w.frozen == frozen
    w.published(1)
    assert w.accept(contribution("inst-4")).verdict is Screen.LATE and w.frozen == frozen


def test_below_the_floor_at_the_deadline_the_window_is_abandoned():
    clock = FakeClock()
    w = window(clock)
    w.accept(contribution("inst-1"))
    w.accept(contribution("inst-2"))
    clock.advance(60.0)
    assert w.close_if_due() is Closure.BELOW_FLOOR
    assert w.state is WindowState.ABANDONED and w.excluded == OWNERS
    assert w.accept(contribution("inst-3")).verdict is Screen.LATE
    with pytest.raises(PolicyError):
        w.published(1)


def test_an_arrival_at_the_deadline_is_late_and_closes_the_window():
    clock = FakeClock()
    w = window(clock)
    for owner in ("inst-1", "inst-2", "inst-3"):
        w.accept(contribution(owner))
    clock.advance(60.0)
    assert w.accept(contribution("inst-4")).verdict is Screen.LATE
    assert w.closure is Closure.DEADLINE and len(w.frozen) == 3


def test_an_identical_redelivery_returns_the_recorded_outcome():
    w = window(FakeClock())
    first = contribution("inst-1")
    w.accept(first)
    again = w.accept(contribution("inst-1"))
    assert (again.verdict, again.state, again.committed_in) == (Screen.ALREADY, WindowState.OPEN, None)
    for owner in OWNERS[1:]:
        w.accept(contribution(owner))
    w.published(1)
    after = w.accept(contribution("inst-1"))
    assert (after.verdict, after.state, after.committed_in) == (Screen.ALREADY, WindowState.PUBLISHED, 1)
    assert after.counted and w.frozen[0] == first


def test_conflicting_content_and_a_second_attempt_are_never_counted():
    w = window(FakeClock())
    w.accept(contribution("inst-1"))
    conflicting = w.accept(contribution("inst-1", shared="another-update"))
    second = w.accept(contribution("inst-1", attempt=2))
    stranger = w.accept(contribution("inst-9"))
    assert [conflicting.verdict, second.verdict, stranger.verdict] == [Screen.CONFLICT, Screen.NOT_ELIGIBLE, Screen.NOT_ELIGIBLE]
    assert w.accepted_ids == ("run-1/r1-inst-1/1",)


@pytest.mark.parametrize(
    "offered",
    [contribution("inst-2", base="1"), contribution("inst-2", steps=BUDGET - 1)],
    ids=["another-parent", "short-of-the-budget"],
)
def test_work_from_another_parent_or_another_budget_is_rejected(offered):
    w = window(FakeClock())
    assert w.accept(offered).verdict is Screen.REJECTED and w.accepted_ids == ()


def test_a_window_publishes_at_most_once():
    w = window(FakeClock(), owners=("inst-1",), policy=replace(POLICY, floor=1))
    w.accept(contribution("inst-1"))
    w.published(1)
    with pytest.raises(PolicyError):
        w.published(2)
    with pytest.raises(PolicyError):
        w.abandon("too late")
    assert (w.state, w.version) == (WindowState.PUBLISHED, 1)
