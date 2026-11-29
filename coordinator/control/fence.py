"""MedWeave leadership fence: the record a leader presents with every state-changing operation.

A hospital that acquires application leadership receives a `Fence`, a copy of the leader record as
the store created it. Every write presents that fence, and the store compares it with the leader
record it holds *in the same atomic operation* as the write. A fence identifies one leadership
incarnation:

- `holder_id`: the hospital that leads (never the witness);
- `generation`: the control-cluster generation, renewed after a disaster restore;
- `epoch`: a counter the store raises by one for every new leader record, never reused;
- `election_revision`: the store revision at which this leader record was created (etcd's creation
  revision; the in-memory store keeps an equivalent counter).

The record lives as long as the leader's lease. When it lapses or the leader resigns, the store holds
no leader until a hospital acquires leadership again, under a new epoch and revision.
"""

from dataclasses import dataclass
from enum import StrEnum


@dataclass(frozen=True)
class Fence:
    holder_id: str
    generation: str
    epoch: int
    election_revision: int


class FenceCheck(StrEnum):
    HOLDS = "holds"  # the presented fence is the live leader record: the write may proceed
    NO_LEADER = "no_leader"  # no live leader record (lease lapsed, resigned, or never elected)
    WRONG_GENERATION = "wrong_generation"  # issued by a different control-cluster generation
    SUPERSEDED = "superseded"  # another leadership incarnation holds the record now


def check_fence(presented: Fence, current: Fence | None) -> FenceCheck:
    """Whether `presented` may write, given `current`, the leader record the store holds right now.

    Called inside every state-changing operation, under the same lock (in memory) or as the same
    transaction's comparisons (etcd), so the answer cannot go stale before the write lands.
    """
    if current is None:
        return FenceCheck.NO_LEADER
    if presented.generation != current.generation:
        return FenceCheck.WRONG_GENERATION
    if presented != current:
        return FenceCheck.SUPERSEDED
    return FenceCheck.HOLDS
