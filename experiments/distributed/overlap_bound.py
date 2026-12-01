"""A conservative lower bound on all-owner overlap when each owner's times come from its own host clock.

Every host records its events on its own monotonic clock. The launcher (the reference clock) calibrates
each host by round trips, before, during (every few seconds) and after the run. One calibration at
reference time `at` says the host's offset `remote - reference` lay in `[offset - bound, offset + bound]`
then (`bound` is half the fastest round trip). Between two calibrations a host clock can drift from the
reference by at most `slew` (seconds per second: the clock's rate error, plus any NTP slewing of
`CLOCK_MONOTONIC`, which never steps it), so at an event between calibrations i and i+1 the offset lies in

    [min(lo_i - slew*(t - at_i), lo_{i+1} - slew*(at_{i+1} - t)), max(hi_i + slew*(t - at_i), hi_{i+1} + slew*(at_{i+1} - t))]

where lo = offset - bound and hi = offset + bound. An event recorded at host time `r` happened at reference
time `r - offset`, so within `[r - hi, r - lo]`. The overlap of all owners is certain only from the latest
possible start to the earliest possible finish:

    lower bound = min over owners (finish - hi_finish) - max over owners (start - lo_start)

A positive lower bound proves that every owner was in batch work at the same time; the point estimate
(midpoint offsets) is reported beside it, never instead of it. Events outside the calibrated span are not
bounded and are refused, and so are calibrations that contradict `slew` (`check_slew`): if two successive
calibrations of a host differ by more than the slew allows, its clock moved faster than assumed and no
bound is reported.
"""

from bisect import bisect_right
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise

DEFAULT_SLEW = 500e-6  # 500 ppm: every host runs chrony with `maxslewrate 500`, set and checked by the runbook


@dataclass(frozen=True)
class Calibration:
    at: float  # reference time of the round trip's midpoint, seconds
    offset: float  # remote minus reference, seconds
    bound: float  # half the round trip, seconds


def offset_range(calibrations: Sequence[Calibration], remote_time: float, slew: float = DEFAULT_SLEW) -> tuple[float, float]:
    """The offsets possible at an event the host stamped `remote_time` (seconds on its clock)."""
    ordered = sorted(calibrations, key=lambda c: c.at)
    if len(ordered) < 2:
        raise ValueError("need calibrations before and after the events")
    estimated = remote_time - ordered[0].offset  # good to within the offsets' spread; widened by `slew` below
    if not ordered[0].at <= estimated <= ordered[-1].at:
        raise ValueError(f"event at reference ~{estimated:.3f} s is outside the calibrated span")
    i = max(0, min(bisect_right([c.at for c in ordered], estimated) - 1, len(ordered) - 2))
    left, right = ordered[i], ordered[i + 1]
    estimated = remote_time - left.offset
    spread = abs(left.offset - right.offset) + left.bound + right.bound  # how far `estimated` can be off
    before, after = max(0.0, estimated - left.at) + spread, max(0.0, right.at - estimated) + spread
    low = min(left.offset - left.bound - slew * before, right.offset - right.bound - slew * after)
    high = max(left.offset + left.bound + slew * before, right.offset + right.bound + slew * after)
    return low, high


def check_slew(calibrations: Sequence[Calibration], slew: float = DEFAULT_SLEW) -> None:
    """Refuse a host whose successive calibrations are farther apart than `slew` and their bounds allow."""
    ordered = sorted(calibrations, key=lambda c: c.at)
    for left, right in pairwise(ordered):
        allowed = slew * (right.at - left.at) + left.bound + right.bound
        if abs(right.offset - left.offset) > allowed:
            raise ValueError(f"offset moved {abs(right.offset - left.offset):.6f} s between {left.at:.1f} s and {right.at:.1f} s; "
                             f"at most {allowed:.6f} s is consistent with slew {slew}")  # fmt: skip


def overlap_lower_bound(
    intervals: Mapping[str, tuple[float, float]], calibrations: Mapping[str, Sequence[Calibration]], slew: float = DEFAULT_SLEW
) -> dict[str, float | bool]:
    """`intervals`: owner -> (first batch start, last batch finish) on that owner's host clock, seconds."""
    latest_start, earliest_finish, point_start, point_finish = [], [], [], []
    for owner, (start, finish) in intervals.items():
        check_slew(calibrations[owner], slew)
        start_low, start_high = offset_range(calibrations[owner], start, slew)
        finish_low, finish_high = offset_range(calibrations[owner], finish, slew)
        latest_start.append(start - start_low)
        earliest_finish.append(finish - finish_high)
        point_start.append(start - (start_low + start_high) / 2)
        point_finish.append(finish - (finish_low + finish_high) / 2)
    lower = min(earliest_finish) - max(latest_start)
    return {"lower_bound_s": lower, "point_estimate_s": min(point_finish) - max(point_start), "overlap_proven": lower > 0}
