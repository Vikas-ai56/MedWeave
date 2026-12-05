"""The aggregation weights (T5.2 learning-mode checkpoint): what each accepted owner's delta counts for.

The hand-calculated case uses unequal sample counts on purpose. In production every owner trains the
same fixed budget of full batches, so sample weighting and equal-owner weighting both give T2.1's four
equal 0.25 weights and cannot be told apart there.
"""

import itertools

import pytest
import torch
from policy_cases import BUDGET, contribution

from coordinator.engine.manifest import TensorSpec
from coordinator.policy.fedavg import (
    WEIGHT_TOLERANCE,
    WEIGHTING,
    AggregationError,
    contribution_weights,
    reduce_backbone,
)

SPECS = (TensorSpec("w", (2,), "torch.float32"),)
PARENT = {"w": torch.tensor([1.0, 0.0])}
# owner: (trained Backbone, samples); every owner trained the same fixed budget of BUDGET steps
HAND = {
    "inst-1": ([3.0, 1.0], 10),  # delta [ 2,  1]
    "inst-2": ([-1.0, 2.0], 30),  # delta [-2,  2]
    "inst-3": ([5.0, -4.0], 20),  # delta [ 4, -4]
    "inst-4": ([1.0, 3.0], 40),  # delta [ 0,  3]
}
# merged = parent + sum_i w_i * delta_i, worked by hand for each candidate rule:
#   samples (10/100, 30/100, 20/100, 40/100):
#     w[0] = 1 + 0.1*2 + 0.3*(-2) + 0.2*4 + 0.4*0 = 1.4
#     w[1] = 0 + 0.1*1 + 0.3*2 + 0.2*(-4) + 0.4*3 = 1.1
#   owners, or steps (all equal: 1/4 each):
#     w[0] = 1 + 0.25*(2 - 2 + 4 + 0) = 2.0
#     w[1] = 0 + 0.25*(1 + 2 - 4 + 3) = 0.5
HAND_WEIGHTS = {
    "samples": {"inst-1": 0.1, "inst-2": 0.3, "inst-3": 0.2, "inst-4": 0.4},
    "owners": dict.fromkeys(HAND, 0.25),
    "steps": dict.fromkeys(HAND, 0.25),
}
HAND_MERGED = {"samples": [1.4, 1.1], "owners": [2.0, 0.5], "steps": [2.0, 0.5]}


def accepted(counts: dict[str, int]) -> dict:
    return {owner: contribution(owner, samples) for owner, samples in counts.items()}


def test_the_rule_is_one_with_a_hand_calculation():
    assert WEIGHTING in HAND_MERGED


def test_hand_calculated_merge_with_unequal_sample_counts():
    weights = contribution_weights(accepted({owner: samples for owner, (_, samples) in HAND.items()}))
    assert weights == pytest.approx(HAND_WEIGHTS[WEIGHTING], abs=1e-12)
    updates = {owner: {"w": torch.tensor(values)} for owner, (values, _) in HAND.items()}
    merged = reduce_backbone(SPECS, PARENT, updates, weights)
    assert torch.allclose(merged["w"], torch.tensor(HAND_MERGED[WEIGHTING]), atol=1e-6)
    assert merged["w"].dtype == torch.float32


def test_equal_work_gives_equal_weights_under_every_rule():
    """T2.1's case: four owners, the same budget, the same samples. It cannot tell the rules apart."""
    assert contribution_weights(accepted(dict.fromkeys(HAND, 4 * BUDGET))) == dict.fromkeys(HAND, 0.25)


def test_weights_sum_to_one_for_awkward_counts():
    counts = {f"inst-{i}": samples for i, samples in enumerate((3, 7, 11, 13, 17, 19, 23), start=1)}
    weights = contribution_weights(accepted(counts))
    assert abs(sum(weights[owner] for owner in sorted(weights)) - 1.0) <= WEIGHT_TOLERANCE


def test_weights_cover_exactly_the_accepted_owners_and_are_positive_floats():
    weights = contribution_weights(accepted({"inst-2": 5, "inst-4": 9}))
    assert set(weights) == {"inst-2", "inst-4"}
    assert all(isinstance(w, float) and 0 < w <= 1 for w in weights.values())


def test_weights_do_not_depend_on_the_order_owners_are_given_in():
    counts = {"inst-1": 10, "inst-2": 30, "inst-3": 20, "inst-4": 40}
    expected = contribution_weights(accepted(counts))
    for order in itertools.permutations(counts):
        assert contribution_weights(accepted({owner: counts[owner] for owner in order})) == expected  # same bits


def test_a_single_owner_carries_the_whole_delta():
    assert contribution_weights(accepted({"inst-3": 12})) == {"inst-3": 1.0}


def test_no_accepted_owner_is_refused():
    with pytest.raises(AggregationError):
        contribution_weights({})
