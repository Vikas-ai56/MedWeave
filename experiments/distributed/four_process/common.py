"""The session every process of the four-process run agrees on: run id, settings, plan, manifest.

The preset is the launcher's choice (`PRESETS`). Only the coordinator is told it, and it pins it in the run
manifest; hospitals resolve their model from the manifest they read from etcd.
"""

from collections.abc import Mapping
from pathlib import Path

from torch import Tensor

from coordinator.artifacts.regions import LocalRegionStore
from coordinator.artifacts.store import ArtifactStore
from coordinator.engine.adapters import (
    DEFAULT_ADAPTER,
    PATH_CNN_V1,
    PATH_CNN_V2,
    ModelAdapter,
)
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
PRESETS = {"v1": PATH_CNN_V1, "v2": PATH_CNN_V2}
RETRY = RetryPolicy(max_sends=3, step_deadline=30.0, rpc_timeout=10.0, initial_backoff=0.05, max_backoff=0.5)


def plan(budget: int) -> SessionPlan:
    return SessionPlan(HOSPITALS, 1, budget, BASE_RATE)


def policy(floor: int, deadline: float) -> SyncFedAvgPolicy:
    return SyncFedAvgPolicy(WEIGHTING, floor, deadline)


def manifest(floor: int, deadline: float, adapter: ModelAdapter = DEFAULT_ADAPTER):
    return session_manifest(RUN, HOSPITALS, SETTINGS, aggregation_policy=policy(floor, deadline).key, adapter=adapter)


def conv_layout(state: Mapping[str, Tensor]) -> list[list]:
    """[name, shape] of every convolution weight in `state`: which layers a model actually built."""
    return [[name, list(tensor.shape)] for name, tensor in state.items() if tensor.dim() == 4]


def artifacts(regions_root: Path) -> ArtifactStore:
    """Every process sees the same four regional directories, one per hospital."""
    return ArtifactStore(RUN, [LocalRegionStore(Path(regions_root) / h, h) for h in HOSPITALS], HOSPITALS)
