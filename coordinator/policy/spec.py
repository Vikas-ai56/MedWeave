"""The aggregation policy a run trains under, pinned in its manifest for the run's whole life (T5.2).

`RunManifest.aggregation_policy` holds the policy's key. The manifest is content-addressed and every
assignment names its `manifest_id`, so a run cannot change its policy without becoming another run.

- `sequential`: each admitted contribution is published on its own base as the next version (T4.2 and
  the Flower baseline).
- `sync-backbone-fedavg:weights=<rule>,floor=<n>,deadline=<seconds>`: owners train concurrently from
  one parent; one window per parent publishes at most one merged Backbone (`policy.window`,
  `policy.fedavg`). `weights` names the weighting rule this code implements (`fedavg.WEIGHTING`),
  `floor` the fewest distinct owners a merge may use, `deadline` the window's length in seconds.
  Concurrent owners need `batch-v2` randomness, so such a run is refused otherwise.
"""

from dataclasses import dataclass

from coordinator.engine.manifest import RunManifest
from coordinator.engine.randomness import BATCH_V2

SEQUENTIAL = "sequential"
SYNC_BACKBONE_FEDAVG = "sync-backbone-fedavg"


class PolicyError(ValueError):
    """A run's policy is unknown, malformed, or cannot run under its settings."""


@dataclass(frozen=True)
class SyncFedAvgPolicy:
    weighting: str
    floor: int  # distinct contributing owners a merge needs
    deadline: float  # seconds from the window's opening

    def __post_init__(self) -> None:
        if not self.weighting or any(mark in self.weighting for mark in ",=:"):
            raise PolicyError(f"weighting must be a plain name, got {self.weighting!r}")
        if isinstance(self.floor, bool) or not isinstance(self.floor, int) or self.floor < 1:
            raise PolicyError(f"floor must be an integer >= 1, got {self.floor!r}")
        if not self.deadline > 0:
            raise PolicyError(f"deadline must be positive, got {self.deadline!r}")

    @property
    def key(self) -> str:
        return f"{SYNC_BACKBONE_FEDAVG}:weights={self.weighting},floor={self.floor},deadline={self.deadline!r}"

    @classmethod
    def parse(cls, key: str) -> "SyncFedAvgPolicy":
        name, _, body = key.partition(":")
        if name != SYNC_BACKBONE_FEDAVG or not body:
            raise PolicyError(f"not a {SYNC_BACKBONE_FEDAVG} policy key: {key!r}")
        fields = dict(part.partition("=")[::2] for part in body.split(","))
        if set(fields) != {"weights", "floor", "deadline"}:
            raise PolicyError(f"{key!r} needs exactly weights, floor and deadline")
        try:
            policy = cls(fields["weights"], int(fields["floor"]), float(fields["deadline"]))
        except ValueError as error:
            raise PolicyError(f"{key!r}: {error}") from error
        if policy.key != key:
            raise PolicyError(f"{key!r} is not in canonical form {policy.key!r}")
        return policy


Policy = str | SyncFedAvgPolicy  # SEQUENTIAL, or the synchronous averaging policy


def run_policy(manifest: RunManifest, implemented_weighting: str) -> Policy:
    """The policy `manifest` pins, checked against this code and the run's settings."""
    key = manifest.aggregation_policy
    if key == SEQUENTIAL:
        return SEQUENTIAL
    policy = SyncFedAvgPolicy.parse(key)
    if policy.weighting != implemented_weighting:
        raise PolicyError(f"the run weights by {policy.weighting!r}; this code implements {implemented_weighting!r}")
    if policy.floor > len(manifest.participants):
        raise PolicyError(f"floor {policy.floor} exceeds the {len(manifest.participants)} participants")
    require_batch_v2(manifest)
    return policy


def require_batch_v2(manifest: RunManifest) -> None:
    """Concurrent owners must not share the process-wide random stream (DECISIONS, T5.1)."""
    if manifest.settings.randomness != BATCH_V2:
        raise PolicyError(f"concurrent training needs randomness {BATCH_V2!r}, the run uses {manifest.settings.randomness!r}")
