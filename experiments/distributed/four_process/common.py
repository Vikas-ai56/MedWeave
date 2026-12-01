"""The session every process of the four-process run agrees on: run id, settings, plan, manifest."""

from pathlib import Path

from coordinator.artifacts.regions import LocalRegionStore
from coordinator.artifacts.store import ArtifactStore
from coordinator.engine.randomness import BATCH_V2
from coordinator.engine.turn import RunSettings
from coordinator.policy.fedavg import WEIGHTING
from coordinator.policy.spec import SyncFedAvgPolicy
from coordinator.session.driver import SessionPlan, session_manifest
from coordinator.transport.client import RetryPolicy
from institution_data.provision import DEFAULT_INSTITUTION_IDS

HOSPITALS = DEFAULT_INSTITUTION_IDS  # inst-1 .. inst-4
RUN = "four-process-1"
BASE_RATE = 1e-3
SETTINGS = RunSettings("adamw", 1e-4, 0, 4, True, 0.2, 0.15, 0, randomness=BATCH_V2)
RETRY = RetryPolicy(max_sends=3, step_deadline=30.0, rpc_timeout=10.0, initial_backoff=0.05, max_backoff=0.5)


def plan(budget: int) -> SessionPlan:
    return SessionPlan(HOSPITALS, 1, budget, BASE_RATE)


def policy(floor: int, deadline: float) -> SyncFedAvgPolicy:
    return SyncFedAvgPolicy(WEIGHTING, floor, deadline)


def manifest(floor: int, deadline: float):
    return session_manifest(RUN, HOSPITALS, SETTINGS, aggregation_policy=policy(floor, deadline).key)


def artifacts(regions_root: Path) -> ArtifactStore:
    """Every process sees the same four regional directories, one per hospital."""
    return ArtifactStore(RUN, [LocalRegionStore(Path(regions_root) / h, h) for h in HOSPITALS], HOSPITALS)
