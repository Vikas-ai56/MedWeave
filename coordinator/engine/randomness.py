"""Named, versioned policies for how a run draws its training randomness.

A run records its policy in `RunSettings.randomness` (run config `randomness-policy`), so the run manifest
and its id say which behavior produced it.

- `round-v1` (legacy, the Flower baseline's default): one augmentation generator per turn, seeded by
  (partition seed, "augment", owner, round) and consumed batch by batch; dropout draws from torch's
  process-wide generator. Splitting a round's work across turns changes the augmentation, and dropout is
  not reproducible between runs.
- `batch-v2`: every batch gets its own generators, derived from the run seed (the partition seed), the
  owner and the batch's absolute position in the owner's stream (the sampler cursor of that batch). The
  same owner and position get the same transforms and the same dropout mask after a retry, a replay
  from a saved cursor, or any change in assignment boundaries. Nothing on the training path draws from
  the process-wide generator.

Under both policies the Gaussian activation noise keeps its per-turn generator (privacy package) and model
construction is serialized (`split_learning.config.seeded`).
"""

from collections.abc import Iterable, Iterator

import torch
from torch import Tensor

from institution_data.augment import Augment
from privacy import derive_seed

ROUND_V1 = "round-v1"
BATCH_V2 = "batch-v2"
POLICIES = (ROUND_V1, BATCH_V2)

Batch = tuple[Tensor, Tensor]


def check_policy(policy: str) -> str:
    if policy not in POLICIES:
        raise ValueError(f"randomness policy must be one of {list(POLICIES)}, got {policy!r}")
    return policy


def batch_generator(purpose: str, run_seed: int, owner_id: str, position: int) -> torch.Generator:
    """The `batch-v2` generator for one use ("augment", "dropout", or "loader") of one batch of one owner."""
    if position < 0:
        raise ValueError(f"batch position must be >= 0, got {position}")
    return torch.Generator().manual_seed(derive_seed(run_seed, BATCH_V2, purpose, owner_id, position))


def augment_by_position(
    batches: Iterable[Batch], augment: Augment, run_seed: int, owner_id: str, first_position: int
) -> Iterator[Batch]:
    """Augment each batch with the generator of its absolute position, starting at `first_position`."""
    for position, (images, labels) in enumerate(batches, start=first_position):
        yield augment(images, batch_generator("augment", run_seed, owner_id, position)), labels
