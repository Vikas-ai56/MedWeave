"""The epoch fence: which presented fence may write, given the leader record the store holds."""

from dataclasses import replace

import pytest

from coordinator.control.fence import Fence, FenceCheck, check_fence

LIVE = Fence(holder_id="hospital-a", generation="g1", epoch=3, election_revision=40)
NEXT = Fence(holder_id="hospital-b", generation="g1", epoch=4, election_revision=52)

CASES = {
    "the-live-record": (LIVE, LIVE, FenceCheck.HOLDS),
    "no-leader": (LIVE, None, FenceCheck.NO_LEADER),
    "no-leader-beats-generation": (replace(LIVE, generation="g0"), None, FenceCheck.NO_LEADER),
    "other-generation": (replace(LIVE, generation="g0"), LIVE, FenceCheck.WRONG_GENERATION),
    "generation-beats-superseded": (replace(LIVE, generation="g0", epoch=2), LIVE, FenceCheck.WRONG_GENERATION),
    "another-hospital-leads": (LIVE, NEXT, FenceCheck.SUPERSEDED),
    "same-hospital-re-elected": (LIVE, replace(NEXT, holder_id="hospital-a"), FenceCheck.SUPERSEDED),
    "same-epoch-other-revision": (LIVE, replace(LIVE, election_revision=41), FenceCheck.SUPERSEDED),
    "same-revision-other-epoch": (LIVE, replace(LIVE, epoch=4), FenceCheck.SUPERSEDED),
    "epoch-from-the-future": (replace(LIVE, epoch=5), LIVE, FenceCheck.SUPERSEDED),
    "same-numbers-other-holder": (replace(LIVE, holder_id="hospital-c"), LIVE, FenceCheck.SUPERSEDED),
}


@pytest.mark.parametrize(("presented", "current", "expected"), CASES.values(), ids=CASES.keys())
def test_check_fence(presented, current, expected):
    assert check_fence(presented, current) is expected
