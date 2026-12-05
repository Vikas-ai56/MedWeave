"""The per-run policy key: canonical, pinned by the manifest, and refused where it cannot run."""

from dataclasses import replace

import pytest

from coordinator.engine.randomness import BATCH_V2, ROUND_V1
from coordinator.engine.turn import RunSettings
from coordinator.policy.spec import (
    SEQUENTIAL,
    PolicyError,
    SyncFedAvgPolicy,
    run_policy,
)
from coordinator.session.driver import session_manifest

HOSPITALS = ("inst-1", "inst-2", "inst-3", "inst-4")
V2 = RunSettings("adamw", 1e-4, 0, 4, True, 0.2, 0.15, 0, randomness=BATCH_V2)
POLICY = SyncFedAvgPolicy("samples", floor=3, deadline=60.0)


def test_the_key_round_trips_and_is_canonical():
    assert POLICY.key == "sync-backbone-fedavg:weights=samples,floor=3,deadline=60.0"
    assert SyncFedAvgPolicy.parse(POLICY.key) == POLICY


@pytest.mark.parametrize(
    "key",
    [
        "sync-backbone-fedavg",
        "sync-backbone-fedavg:weights=samples,floor=3",
        "sync-backbone-fedavg:floor=3,weights=samples,deadline=60.0",
        "sync-backbone-fedavg:weights=samples,floor=3,deadline=60",
        "sync-backbone-fedavg:weights=samples,floor=0,deadline=60.0",
        "sync-backbone-fedavg:weights=samples,floor=3,deadline=-1.0",
        "fedbuff:weights=samples,floor=3,deadline=60.0",
    ],
    ids=["bare-name", "missing-field", "reordered", "not-canonical-number", "floor-zero", "negative-deadline", "other-policy"],
)
def test_a_malformed_or_non_canonical_key_is_refused(key):
    with pytest.raises(PolicyError):
        SyncFedAvgPolicy.parse(key)


def test_the_policy_is_part_of_the_run_identity():
    sequential = session_manifest("run-1", HOSPITALS, V2)
    synchronous = session_manifest("run-1", HOSPITALS, V2, aggregation_policy=POLICY.key)
    assert sequential.aggregation_policy == SEQUENTIAL and sequential.manifest_id != synchronous.manifest_id
    assert run_policy(sequential, "samples") == SEQUENTIAL
    assert run_policy(synchronous, "samples") == POLICY


@pytest.mark.parametrize(
    "manifest, implemented, message",
    [
        (session_manifest("run-1", HOSPITALS, replace(V2, randomness=ROUND_V1), aggregation_policy=POLICY.key), "samples", "batch-v2"),
        (session_manifest("run-1", HOSPITALS, V2, aggregation_policy=POLICY.key), "owners", "this code implements"),
        (session_manifest("run-1", HOSPITALS[:2], V2, aggregation_policy=POLICY.key), "samples", "exceeds"),
    ],
    ids=["round-v1", "other-weighting", "floor-above-participants"],
)
def test_a_synchronous_run_that_cannot_run_as_pinned_is_refused(manifest, implemented, message):
    with pytest.raises(PolicyError, match=message):
        run_policy(manifest, implemented)
