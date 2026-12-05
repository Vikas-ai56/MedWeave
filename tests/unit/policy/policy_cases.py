"""Synthetic contributions for the policy tests: no training, only the records the policy reads."""

from coordinator.engine.manifest import Assignment, Contribution

RUN = "run-1"
BUDGET = 4


class FakeClock:
    def __init__(self, now: float = 100.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def assignment(owner: str, attempt: int = 1, base: str = "0", budget: int = BUDGET, cursor: int = 0) -> Assignment:
    return Assignment(
        run_id=RUN, manifest_id="m" * 64, task_id=f"r1-{owner}", attempt=attempt, round_number=1, owner_id=owner,
        provider_id="inst-9", base_version=base, lease_epoch=1, work_budget=budget, sampler_cursor=cursor,
        learning_rate=1e-3,
    )  # fmt: skip


def contribution(owner: str, samples: int = 16, steps: int = BUDGET, attempt: int = 1, base: str = "0", shared: str = "") -> Contribution:
    return Contribution(assignment(owner, attempt, base), shared or f"shared-{owner}-{attempt}", f"private-{owner}-{attempt}", steps, samples)
