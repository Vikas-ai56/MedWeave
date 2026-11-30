"""Same-base synchronous averaging of Backbone deltas (T5.2), with T2.1's numerical conventions.

`merged = parent + sum_i w_i (theta_i - parent)` over the shared Backbone only; private Heads and Tails
never enter. As in `experiments/distributed/sync_backbone_avg.average_backbone_deltas` (T2.1):

- weights must sum to 1 within `WEIGHT_TOLERANCE` (1e-9);
- every floating tensor is accumulated in float64, starting from the parent, adding each owner's
  weighted delta in sorted owner order, and is cast back to the parent's dtype once at the end.

Sorted order makes the result independent of the order updates arrived in: the same updates give the
same bits.

Added for the protocol:

- every state (parent and updates) is checked against the run manifest's `shared_tensors` (names,
  shapes, dtypes) and floating tensors must be finite;
- non-floating tensors (BatchNorm's int64 `num_batches_tracked` in the batch-norm preset; the
  group-norm Backbone has none) are not averaged: every update must carry the same value, which the
  merge keeps. Updates trained for the same fixed budget from one parent agree; disagreement is
  refused instead of guessed at.
"""

from collections.abc import Mapping, Sequence

import torch
from torch import Tensor

from coordinator.engine.manifest import Contribution, TensorSpec

WEIGHT_TOLERANCE = 1e-9
StateDict = Mapping[str, Tensor]


class AggregationError(ValueError):
    """Updates or weights that cannot be merged; nothing is produced."""


WEIGHTING = "samples"


def contribution_weights(accepted: Mapping[str, Contribution]) -> dict[str, float]:
    """Each accepted owner's weight in the merged Backbone delta.

    `accepted` maps owner id -> that owner's contribution in this window. All of them were trained from
    the window's parent for its fixed work budget (`steps == assignment.work_budget`); `samples` is how
    many examples the owner trained on. Return owner id -> weight for exactly these owners: finite,
    positive, summing to 1 within `WEIGHT_TOLERANCE`, and independent of the mapping's order. Refuse an
    empty mapping with `AggregationError`.
    """
    if not accepted:
        raise AggregationError("cannot weight an empty cohort")
    counts = {owner: accepted[owner].samples for owner in sorted(accepted)}
    if any(count <= 0 for count in counts.values()):
        raise AggregationError("each accepted contribution must have a positive sample count")
    total = sum(counts.values())
    return {owner: count / total for owner, count in counts.items()}


def check_schema(specs: Sequence[TensorSpec], state: StateDict, label: str) -> None:
    """`state` has exactly the manifest's shared tensors, each with its shape and dtype; floats are finite."""
    expected = {spec.name: spec for spec in specs}
    missing, unknown = sorted(set(expected) - set(state)), sorted(set(state) - set(expected))
    if missing or unknown:
        raise AggregationError(f"{label}: tensors do not match the schema: missing {missing}, unknown {unknown}")
    for name, spec in expected.items():
        tensor = state[name]
        if not isinstance(tensor, Tensor):
            raise AggregationError(f"{label}: {name} is not a tensor")
        if (tuple(tensor.shape), str(tensor.dtype)) != (spec.shape, spec.dtype):
            raise AggregationError(f"{label}: {name} is {tuple(tensor.shape)} {tensor.dtype}, schema says {spec.shape} {spec.dtype}")
        if tensor.is_floating_point() and not bool(torch.isfinite(tensor).all()):
            raise AggregationError(f"{label}: {name} has NaN or infinite values")


def check_weights(weights: Mapping[str, float], owners: Sequence[str]) -> None:
    if set(weights) != set(owners) or not owners:
        raise AggregationError(f"weights are for {sorted(weights)}, updates from {sorted(owners)}")
    for owner, weight in weights.items():
        if not (isinstance(weight, float) and 0 < weight <= 1):
            raise AggregationError(f"{owner}'s weight must be a float in (0, 1], got {weight!r}")
    total = sum(weights[owner] for owner in sorted(weights))
    if abs(total - 1.0) > WEIGHT_TOLERANCE:
        raise AggregationError(f"weights must sum to 1, got {total!r}")


def reduce_backbone(
    specs: Sequence[TensorSpec], parent: StateDict, updates: Mapping[str, StateDict], weights: Mapping[str, float]
) -> dict[str, Tensor]:
    """The merged Backbone: the parent plus the weighted deltas, reduced in sorted owner order."""
    owners = sorted(updates)
    check_weights(weights, owners)
    check_schema(specs, parent, "parent")
    for owner in owners:
        check_schema(specs, updates[owner], f"{owner}'s update")
    merged = {}
    for spec in specs:
        base = parent[spec.name]
        if base.is_floating_point():
            accumulated = base.detach().double().clone()
            for owner in owners:
                accumulated += weights[owner] * (updates[owner][spec.name].detach().double() - base.detach().double())
            merged[spec.name] = accumulated.to(base.dtype)
        else:
            merged[spec.name] = common_value(spec.name, [updates[owner][spec.name] for owner in owners])
    return merged


def common_value(name: str, values: Sequence[Tensor]) -> Tensor:
    """A non-floating tensor is kept only if every update agrees on it."""
    first = values[0]
    if any(not torch.equal(first, other) for other in values[1:]):
        raise AggregationError(f"{name} is not floating point and the updates disagree on it")
    return first.detach().clone()
