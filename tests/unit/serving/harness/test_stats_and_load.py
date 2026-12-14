"""The numbers a report is made of, and the open-loop load that produces them."""

import time

import pytest

from serving.harness import Answer, Load, Outcome, schedule, summarize
from serving.harness.report import render
from serving.harness.stats import longest_outage, percentile, window


def outcome(started, latency=0.01, result="ok", **fields):
    return Outcome(started, started + latency, "inst-1", "routine", result, **fields)


def test_a_percentile_is_a_value_that_was_measured():
    values = [0.1 * n for n in range(1, 11)]
    assert percentile(values, 0.5) == pytest.approx(0.5)
    assert percentile(values, 0.95) == pytest.approx(1.0)
    assert percentile([], 0.5) is None


def test_availability_counts_answers_over_requests_and_latency_only_the_answered():
    items = [outcome(0, 0.1), outcome(1, 0.3), outcome(2, 5.0, "unanswered"), outcome(3, 0.0, "busy")]
    result = summarize(items, span=4.0)
    assert result["availability"] == 0.5
    assert result["throughput_per_s"] == 0.5
    assert result["max_ms"] == 300.0
    assert (result["refused_as_busy"], result["not_answered"]) == (1, 1)


def test_the_forwarded_share_counts_answers_run_by_another_node():
    items = [
        outcome(0, node="a", served_by="a"),
        outcome(1, node="a", served_by="b"),
        outcome(2, node="a", served_by="b"),
        outcome(3, node="a", served_by="a"),
    ]
    assert summarize(items)["forwarded_share"] == 0.5


def test_an_outage_runs_from_the_first_failure_to_the_next_answer():
    items = [outcome(0), outcome(1, result="unanswered"), outcome(2, result="unanswered"), outcome(4), outcome(5)]
    assert longest_outage(items) == pytest.approx(3.0)
    assert longest_outage([outcome(0), outcome(1)]) == 0.0


def test_an_outage_that_never_ends_lasts_until_the_last_request_finished():
    items = [outcome(0), outcome(1, 0.5, "unanswered"), outcome(2, 0.5, "unanswered")]
    assert longest_outage(items) == pytest.approx(1.5)


def test_a_window_holds_the_requests_due_in_it():
    items = [outcome(t) for t in (0, 1, 2, 3)]
    assert [item.started for item in window(items, 1, 3)] == [1, 2]


def test_arrivals_are_reproducible_and_near_the_requested_rate():
    mix = [("a", "routine", 3.0), ("b", "urgent", 1.0)]
    first, second = schedule(100, 20, mix, seed=7), schedule(100, 20, mix, seed=7)
    assert first == second
    assert 1800 < len(first) < 2200
    assert 0.7 < sum(item.site == "a" for item in first) / len(first) < 0.8
    assert all(0 <= item.due < 20 for item in first)


def test_a_slow_request_does_not_delay_the_ones_behind_it():
    arrivals = schedule(50, 1.0, [("a", "routine", 1.0)], seed=1)
    seen = []

    def ask(arrival):
        seen.append(time.monotonic())
        time.sleep(0.4 if not seen[1:] else 0.0)  # only the first request is slow
        return Answer("ok")

    Load(ask, arrivals).start().finish()
    assert len(seen) == len(arrivals)
    assert seen[1] - seen[0] < 0.2  # the next request started on schedule, not after the slow one finished


def test_latency_counts_from_when_a_request_was_due():
    arrivals = schedule(20, 0.5, [("a", "routine", 1.0)], seed=2)
    outcomes = Load(lambda arrival: (time.sleep(0.05), Answer("ok"))[1], arrivals).start().finish()
    assert all(item.latency >= 0.05 for item in outcomes)


def test_a_failure_of_the_asking_code_is_recorded_as_a_failed_request():
    def broken(arrival):
        raise RuntimeError

    [only] = Load(broken, schedule(50, 0.1, [("a", "routine", 1.0)], seed=3)[:1]).start().finish()
    assert only.result == "error"
    assert not only.ok


def test_a_report_shows_one_row_per_summary_with_its_path():
    summary = summarize([outcome(0), outcome(1)], span=2.0)
    text = render({"scenario": "demo", "variants": {"alone": {"phases": {"before": summary, "during": summary}}}})
    assert "variants / alone / phases / before" in text
    assert "100.0%" in text


def test_a_generator_that_cannot_keep_up_shows_how_late_requests_started():
    arrivals = schedule(100, 0.5, [("a", "routine", 1.0)], seed=4)
    outcomes = Load(lambda arrival: (time.sleep(0.05), Answer("ok"))[1], arrivals, threads=1).start().finish()
    assert max(item.lag for item in outcomes) > 0.3
    assert summarize(outcomes)["generator_lag_p95_ms"] > 100
