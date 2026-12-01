"""The conservative four-owner overlap bound for hosts on different clocks (T5.5 evidence definition)."""

import pytest

from experiments.distributed.overlap_bound import (
    Calibration,
    check_slew,
    offset_range,
    overlap_lower_bound,
)


def calibrated(offset: float, bound: float, span: tuple[float, float] = (0.0, 100.0)) -> list[Calibration]:
    return [Calibration(span[0], offset, bound), Calibration(span[1], offset, bound)]


def test_on_one_clock_the_bound_is_the_overlap_less_the_round_trip_uncertainty():
    intervals = {"a": (10.0, 20.0), "b": (12.0, 21.0), "c": (11.0, 19.0), "d": (13.0, 25.0)}  # overlap 13..19 = 6 s
    result = overlap_lower_bound(intervals, {o: calibrated(0.0, 0.010) for o in intervals}, slew=0.0)
    assert result["point_estimate_s"] == pytest.approx(6.0)
    assert result["lower_bound_s"] == pytest.approx(6.0 - 2 * 0.010)  # start pushed later, finish earlier
    assert result["overlap_proven"]


def test_known_offsets_are_removed_and_their_uncertainty_still_counts():
    # Host b's clock reads 1000 s ahead: its interval 1012..1021 is 12..21 on the reference clock.
    intervals = {"a": (10.0, 20.0), "b": (1012.0, 1021.0)}
    result = overlap_lower_bound(intervals, {"a": calibrated(0.0, 0.002), "b": calibrated(1000.0, 0.040)}, slew=0.0)
    assert result["point_estimate_s"] == pytest.approx(8.0)
    assert result["lower_bound_s"] == pytest.approx(8.0 - 0.040 - 0.002)


def test_drift_between_calibrations_widens_the_range_and_can_remove_the_proof():
    calibrations = [Calibration(0.0, 0.0, 0.001), Calibration(100.0, 0.0, 0.001)]
    low, high = offset_range(calibrations, 50.0, slew=500e-6)
    margin = 500e-6 * (50.0 + 0.002)  # 50 s from either calibration, plus how far the event time is uncertain
    assert (low, high) == pytest.approx((-0.001 - margin, 0.001 + margin))
    tight = {"a": (49.0, 50.02), "b": (50.0, 51.0)}  # 20 ms apparent overlap
    assert overlap_lower_bound(tight, dict.fromkeys(tight, calibrations), slew=0.0)["overlap_proven"]
    assert not overlap_lower_bound(tight, dict.fromkeys(tight, calibrations), slew=500e-6)["overlap_proven"]


def test_events_outside_the_calibrated_span_are_refused():
    with pytest.raises(ValueError, match="outside the calibrated span"):
        offset_range(calibrated(0.0, 0.001, (10.0, 20.0)), 30.0)
    with pytest.raises(ValueError, match="before and after"):
        offset_range([Calibration(0.0, 0.0, 0.001)], 0.0)


def test_a_large_constant_offset_costs_no_drift_margin():
    """Drift is measured from the calibrations in time, not from the size of the offset."""
    near, far = offset_range(calibrated(0.0, 0.001), 50.0, slew=500e-6), offset_range(calibrated(1000.0, 0.001), 1050.0, slew=500e-6)
    assert far[1] - far[0] == pytest.approx(near[1] - near[0], abs=1e-6)


def test_calibrations_that_contradict_the_slew_refuse_the_bound():
    jumped = [Calibration(0.0, 0.0, 0.001), Calibration(10.0, 0.050, 0.001)]  # 50 ms in 10 s: 5000 ppm
    with pytest.raises(ValueError, match="offset moved"):
        check_slew(jumped, slew=500e-6)
    with pytest.raises(ValueError, match="offset moved"):
        overlap_lower_bound({"a": (2.0, 8.0)}, {"a": jumped}, slew=500e-6)
    check_slew(jumped, slew=0.01)  # within a looser, stated slew it is accepted
