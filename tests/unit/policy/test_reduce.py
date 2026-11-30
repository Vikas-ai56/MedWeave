"""The merge itself: schema checks, T2.1's float64 delta reduction, order independence, non-floating tensors."""

import itertools

import pytest
import torch

from coordinator.engine.manifest import tensor_specs
from coordinator.engine.turn import MODEL_CONFIG
from coordinator.policy.fedavg import AggregationError, check_schema, reduce_backbone
from experiments.distributed.sync_backbone_avg import average_backbone_deltas
from split_learning.backbone import build_backbone
from split_learning.path_cnn import path_cnn_v1_config

OWNERS = ("inst-1", "inst-2", "inst-3", "inst-4")
WEIGHTS = {"inst-1": 0.1, "inst-2": 0.3, "inst-3": 0.2, "inst-4": 0.4}


def perturbed(state: dict, seed: int, steps: int = 0) -> dict:
    generator = torch.Generator().manual_seed(seed)
    return {
        name: tensor + 0.01 * torch.randn(tensor.shape, generator=generator) if tensor.is_floating_point() else tensor + steps
        for name, tensor in state.items()
    }


@pytest.fixture
def group_norm():
    parent = build_backbone(MODEL_CONFIG).state_dict()
    return tensor_specs(parent), parent, {owner: perturbed(parent, seed) for seed, owner in enumerate(OWNERS)}


def test_the_merge_is_t21s_delta_average_bit_for_bit(group_norm):
    specs, parent, updates = group_norm
    merged = reduce_backbone(specs, parent, updates, WEIGHTS)
    reference = average_backbone_deltas(parent, {owner: (updates[owner], WEIGHTS[owner]) for owner in OWNERS})
    assert list(merged) == [spec.name for spec in specs]  # the shared Backbone only, in schema order
    assert all(torch.equal(merged[name], reference[name]) and merged[name].dtype == parent[name].dtype for name in merged)


def test_arrival_order_does_not_change_a_bit(group_norm):
    specs, parent, updates = group_norm
    expected = reduce_backbone(specs, parent, updates, WEIGHTS)
    for order in itertools.permutations(OWNERS):
        merged = reduce_backbone(specs, parent, {o: updates[o] for o in order}, {o: WEIGHTS[o] for o in reversed(order)})
        assert all(torch.equal(merged[name], expected[name]) for name in expected)


def test_the_parent_is_not_modified(group_norm):
    specs, parent, updates = group_norm
    before = {name: tensor.clone() for name, tensor in parent.items()}
    reduce_backbone(specs, parent, updates, WEIGHTS)
    assert all(torch.equal(parent[name], before[name]) for name in before)


@pytest.mark.parametrize(
    "corrupt, message",
    [
        (lambda s: {k: v for k, v in list(s.items())[1:]}, "missing"),
        (lambda s: s | {"extra.weight": torch.zeros(1)}, "unknown"),
        (lambda s: s | {next(iter(s)): torch.zeros(3)}, "schema says"),
        (lambda s: s | {next(iter(s)): next(iter(s.values())).double()}, "schema says"),
        (lambda s: s | {next(iter(s)): torch.full_like(next(iter(s.values())), float("nan"))}, "NaN"),
    ],
    ids=["missing-tensor", "unknown-tensor", "wrong-shape", "wrong-dtype", "not-finite"],
)
def test_an_update_off_the_schema_is_refused(group_norm, corrupt, message):
    specs, parent, updates = group_norm
    with pytest.raises(AggregationError, match=message):
        reduce_backbone(specs, parent, updates | {"inst-2": corrupt(updates["inst-2"])}, WEIGHTS)
    with pytest.raises(AggregationError, match=message):
        check_schema(specs, corrupt(updates["inst-2"]), "inst-2")


@pytest.mark.parametrize(
    "weights, message",
    [
        ({"inst-1": 0.1, "inst-2": 0.3, "inst-3": 0.2}, "weights are for"),
        (WEIGHTS | {"inst-4": 0.41}, "sum to 1"),
        (WEIGHTS | {"inst-1": 0.0, "inst-4": 0.5}, "in \\(0, 1\\]"),
        (WEIGHTS | {"inst-1": 1}, "float"),
    ],
    ids=["owner-missing", "sum-not-one", "zero-weight", "not-a-float"],
)
def test_bad_weights_are_refused(group_norm, weights, message):
    specs, parent, updates = group_norm
    with pytest.raises(AggregationError, match=message):
        reduce_backbone(specs, parent, updates, weights)


def test_non_floating_buffers_are_kept_when_every_update_agrees_and_refused_otherwise():
    """The batch-norm preset has int64 `num_batches_tracked`; equal budgets from one parent agree on it."""
    parent = build_backbone(path_cnn_v1_config(norm="batch")).state_dict()
    specs = tensor_specs(parent)
    counters = [name for name, tensor in parent.items() if not tensor.is_floating_point()]
    assert counters  # the preset really has them
    updates = {owner: perturbed(parent, seed, steps=4) for seed, owner in enumerate(OWNERS)}
    merged = reduce_backbone(specs, parent, updates, WEIGHTS)
    assert all(torch.equal(merged[name], parent[name] + 4) and merged[name].dtype == torch.int64 for name in counters)

    updates["inst-3"] = updates["inst-3"] | {counters[0]: parent[counters[0]] + 3}  # one owner did other work
    with pytest.raises(AggregationError, match="disagree"):
        reduce_backbone(specs, parent, updates, WEIGHTS)
