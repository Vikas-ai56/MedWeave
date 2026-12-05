"""Institution handlers driven directly: no Flower, no environment variables, an in-process relay."""

import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from coordinator.engine.handlers import (
    Site,
    compute_as_peer,
    evaluate_held_out,
    train_as_owner,
)
from coordinator.engine.staging import InstitutionCheckpoints
from coordinator.engine.turn import (
    MODEL_CONFIG,
    EvaluationRequest,
    RunSettings,
    TurnAssignment,
)
from coordinator.relay.relay import Relay, RelayTimeout
from split_learning.backbone import build_backbone

REPO_ROOT = Path(__file__).resolve().parents[3]
OWNER, PEER, VERSION = "inst-1", "inst-2", "0"
SETTINGS = RunSettings(
    optimizer="adamw",
    weight_decay=1e-4,
    partition_seed=0,
    batch_size=4,
    augment=True,
    augment_jitter=0.2,
    noise_std=0.1,
    noise_seed=0,
)


@pytest.fixture
def sites(tmp_path, provisioned_data_dir):
    return {name: Site(name, tmp_path / name, provisioned_data_dir) for name in (OWNER, PEER)}


@pytest.fixture
def relay():
    relay = Relay()
    relay.open_turn(OWNER, PEER, VERSION)
    yield relay
    relay.close_turn()


def assignment(num_batches=2, timeout=10.0):
    return TurnAssignment(1, OWNER, PEER, VERSION, relay_url="", num_batches=num_batches, timeout=timeout)


def initial_backbone():
    return build_backbone(MODEL_CONFIG).state_dict()


def test_handlers_load_without_flower():
    code = "import sys, coordinator.engine.handlers; sys.exit('flwr' in sys.modules)"
    result = subprocess.run([sys.executable, "-c", code], check=False, cwd=REPO_ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr or "coordinator.engine imported flwr"


def test_owner_and_peer_complete_a_turn(sites, relay):
    turn = assignment(num_batches=2)
    with ThreadPoolExecutor(max_workers=1) as pool:
        peer = pool.submit(compute_as_peer, sites[PEER], turn, initial_backbone(), SETTINGS, relay)
        report = train_as_owner(sites[OWNER], turn, SETTINGS, relay)
        update = peer.result(timeout=60)

    assert (update.base_version, update.num_batches) == (VERSION, 2)
    assert (report.num_batches, report.num_samples) == (2, 2 * SETTINGS.batch_size)
    assert report.noise_std == SETTINGS.noise_std
    assert set(report.as_metrics()) == {
        "loss", "accuracy", "num_batches", "num_samples", "noise_std", "activation_change_pct"
    }
    staged = InstitutionCheckpoints(sites[OWNER]).pending()
    assert [pending.contribution_id for pending in staged] == [turn.staging_id]
    assert not sites[OWNER].checkpoint.exists()  # promoted only once the coordinator commits
    assert not sites[PEER].checkpoint.exists()  # the peer never holds another institution's Head or Tail


def test_owner_writes_no_checkpoint_when_its_turn_fails(sites, relay):
    with pytest.raises(RelayTimeout):
        train_as_owner(sites[OWNER], assignment(timeout=0.2), SETTINGS, relay)  # no peer answers
    assert not sites[OWNER].checkpoint.exists()
    assert InstitutionCheckpoints(sites[OWNER]).pending() == []  # nothing is staged either


def test_owner_refuses_a_turn_meant_for_another_institution(sites, relay):
    with pytest.raises(ValueError, match="inst-2 received a data-owner message meant for inst-1"):
        train_as_owner(sites[PEER], assignment(), SETTINGS, relay)


def test_peer_refuses_a_turn_meant_for_another_institution(sites, relay):
    with pytest.raises(ValueError, match="inst-1 received a compute-peer message meant for inst-2"):
        compute_as_peer(sites[OWNER], assignment(), initial_backbone(), SETTINGS, relay)


def test_held_out_evaluation_reports_metrics_only(sites):
    summary = evaluate_held_out(sites[OWNER], EvaluationRequest(VERSION, "val", 5), initial_backbone(), SETTINGS)
    assert summary.num_samples > 0
    assert 0.0 <= summary.accuracy <= 1.0
    assert not sites[OWNER].checkpoint.exists()  # evaluation never saves


def test_run_settings_read_the_flower_config_keys():
    config = {
        "optimizer": "adamw",
        "weight-decay": 0.0001,
        "partition-seed": 0,
        "batch-size": 4,
        "augment": True,
        "augment-jitter": 0.2,
        "noise-std": 0.1,
        "noise-seed": 0,
        "num-rounds": 3,  # coordinator settings are ignored
    }
    assert RunSettings.from_mapping(config) == SETTINGS
