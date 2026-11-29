"""Plain data that both parties of a turn need, with no transport attached.

Flower carries a `TurnAssignment` as a ConfigRecord (`protocol.TurnInfo`); a direct
transport can carry the same fields.
"""

from collections.abc import Mapping
from dataclasses import dataclass

from coordinator.engine.randomness import ROUND_V1, check_policy
from institution_data import round_cursor
from split_learning.config import OptimizerFactory, optimizer_factory
from split_learning.path_cnn import path_cnn_v1_config

Setting = bool | int | float | str

# MedWeavePathCNN-v1 with GroupNorm: the model behind the measured 0.883 test accuracy
# (docs/integration_plan.md). Every party builds its models from this one value.
MODEL_CONFIG = path_cnn_v1_config(norm="group")
DEFAULT_LEARNING_RATE = 1e-3


@dataclass(frozen=True)
class TurnAssignment:
    """One training turn: who owns the data, who computes, from which Backbone, at what rate."""

    round_number: int
    owner_id: str
    peer_id: str
    backbone_version: str
    relay_url: str
    num_batches: int
    timeout: float
    learning_rate: float = DEFAULT_LEARNING_RATE  # this turn's rate from the session's schedule, for owner and peer
    sampler_cursor: int | None = None  # first batch position in the owner's stream; None: the round-based one
    contribution_id: str | None = None  # run/task/attempt; None: the baseline id from round, owner and base

    @property
    def staging_id(self) -> str:
        """The id the owner stages this turn's Head and Tail under, and the coordinator commits it as.

        The Flower baseline runs one turn at a time and commits each Backbone version at most once, so
        owner, round and base version identify a baseline turn.
        """
        if self.contribution_id is not None:
            return self.contribution_id
        return f"baseline/{self.owner_id}-r{self.round_number}-v{self.backbone_version}/1"

    @property
    def first_batch(self) -> int:
        """Where the owner's batches start: the assigned cursor, or `(round - 1) * num_batches`."""
        if self.sampler_cursor is None:
            return round_cursor(self.round_number, self.num_batches)
        return self.sampler_cursor


@dataclass(frozen=True)
class RunSettings:
    """The run settings an institution reads, the same for every institution in a run."""

    optimizer: str
    weight_decay: float
    partition_seed: int
    batch_size: int
    augment: bool
    augment_jitter: float
    noise_std: float
    noise_seed: int
    randomness: str = ROUND_V1  # coordinator.engine.randomness policy; the legacy one unless a run asks

    def __post_init__(self) -> None:
        check_policy(self.randomness)

    @classmethod
    def from_mapping(cls, settings: Mapping[str, Setting]) -> "RunSettings":
        """Read the hyphenated keys of `[tool.flwr.app.config]`."""
        return cls(
            optimizer=str(settings["optimizer"]),
            weight_decay=float(settings["weight-decay"]),
            partition_seed=int(settings["partition-seed"]),
            batch_size=int(settings["batch-size"]),
            augment=bool(settings["augment"]),
            augment_jitter=float(settings["augment-jitter"]),
            noise_std=float(settings["noise-std"]),
            noise_seed=int(settings["noise-seed"]),
            randomness=str(settings.get("randomness-policy", ROUND_V1)),
        )

    def optimizer_at(self, learning_rate: float) -> OptimizerFactory:
        return optimizer_factory(self.optimizer, learning_rate, self.weight_decay)


@dataclass(frozen=True)
class EvaluationRequest:
    """Score the local Head and Tail with this Backbone version on a public split."""

    backbone_version: str
    split: str
    batch_size: int
