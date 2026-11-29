"""Coordinator session against a fake Flower Grid that calls the real ClientApp handlers."""

import time

import pytest
import torch
from fake_grid import IDS, FakeGrid

from coordinator.checkpoint_manager.manager import CheckpointManager
from coordinator.engine.fingerprint import (
    fingerprint,
    institution_checkpoint_state,
    training_fingerprint,
)
from coordinator.engine.handlers import Site
from coordinator.engine.staging import CommittedFrom, InstitutionCheckpoints
from coordinator.flower_app import protocol
from coordinator.flower_app.protocol import MODEL_CONFIG
from coordinator.flower_app.session import (
    EvaluationSettings,
    SessionError,
    register_institutions,
    run_session,
    run_turn,
)
from coordinator.relay.relay import Relay
from coordinator.relay.transport import RelayServer
from coordinator.scheduling.schedule import Turn, build_schedule
from split_learning.backbone import build_backbone
from tracking import NullTracker


class RecordingTracker(NullTracker):
    def __init__(self):
        self.metrics = []

    def log_metrics(self, metrics, step):
        self.metrics.append((step, dict(metrics)))


@pytest.fixture
def manager(state_dir):
    manager = CheckpointManager(state_dir / "coordinator" / "checkpoints")
    manager.initialize(build_backbone(MODEL_CONFIG).state_dict())
    return manager


@pytest.fixture
def relay_server():
    with RelayServer(Relay(), port=0) as server:
        yield server


def quiet(_text):
    pass


def turn_args(grid, manager, relay_server):
    nodes = register_institutions(grid, len(grid.contexts), timeout=5, log=quiet)
    return nodes, manager, relay_server.relay, relay_server.url


def test_registration_maps_institutions_to_nodes():
    grid = FakeGrid(IDS)
    nodes = register_institutions(grid, 4, timeout=5, log=quiet)
    assert nodes == {institution_id: grid.node_of(institution_id) for institution_id in IDS}


def test_registration_times_out_when_institutions_are_missing():
    with pytest.raises(SessionError, match="only 2 of 4"):
        register_institutions(FakeGrid(IDS[:2]), 4, timeout=0.05, poll_interval=0.01, log=quiet)


def test_registration_rejects_duplicate_institution_ids():
    with pytest.raises(SessionError, match="two nodes"):
        register_institutions(FakeGrid(["inst-1", "inst-1"]), 2, timeout=5, log=quiet)


def test_full_session_with_four_institutions_and_two_rounds(manager, relay_server, state_dir):
    grid = FakeGrid(IDS)
    nodes, manager, relay, url = turn_args(grid, manager, relay_server)
    initial, _ = manager.latest()
    tracker = RecordingTracker()

    session = run_session(
        grid,
        nodes,
        build_schedule(IDS, 2),
        manager,
        relay,
        url,
        num_batches=2,
        turn_timeout=30,
        log=quiet,
        evaluation=EvaluationSettings("val", batch_size=5, timeout=30),
        tracker=tracker,
    )
    results = session.turns

    assert [r.checkpoint.version for r in results] == list(range(1, 9))
    assert [r.checkpoint.created_by for r in results] == [t.compute_peer_id for t in build_schedule(IDS, 2)]
    assert all(r.num_batches == 2 for r in results)
    assert all(r.noise_std == 0.1 and r.activation_change_pct > 0 for r in results)
    assert manager.latest_version == 8
    final, _ = manager.latest()
    assert any(not torch.equal(initial[key], final[key]) for key in initial)
    for institution_id in IDS:  # Head and Tail stay with each institution
        assert (state_dir / "institutions" / f"{institution_id}.pt").is_file()
    assert relay.active_turn is None
    assert [(e.round_number, e.backbone_version) for e in session.evaluations] == [(1, 4), (2, 8)]
    for evaluation in session.evaluations:
        assert set(evaluation.accuracy) == set(IDS) and evaluation.num_samples == 12
        assert all(0.0 <= accuracy <= 1.0 for accuracy in evaluation.accuracy.values())
    turn_logs = [(step, m) for step, m in tracker.metrics if "train_loss" in m]
    round_logs = [(step, m) for step, m in tracker.metrics if "val_accuracy_mean" in m]
    assert [step for step, _ in turn_logs] == list(range(1, 9))
    assert [step for step, _ in round_logs] == [1, 2]
    assert {f"val_accuracy/{institution_id}" for institution_id in IDS} <= set(round_logs[0][1])


class TurnRecordingGrid(FakeGrid):
    """Also keeps the TurnInfo of every training message, keyed by message type."""

    def __init__(self, institution_ids):
        super().__init__(institution_ids)
        self.turns = []

    def send_and_receive(self, messages, *, timeout=None):
        messages = list(messages)
        self.turns += [
            (m.metadata.message_type, protocol.TurnInfo.from_record(m.content[protocol.TURN]))
            for m in messages
            if protocol.TURN in m.content
        ]
        return super().send_and_receive(messages, timeout=timeout)


def test_each_turn_trains_at_its_scheduled_learning_rate(manager, relay_server, state_dir):
    grid = TurnRecordingGrid(IDS)
    nodes, manager, relay, url = turn_args(grid, manager, relay_server)
    rates = [8e-3, 7e-3, 6e-3, 5e-3, 4e-3, 3e-3, 2e-3, 1e-3]

    session = run_session(
        grid, nodes, build_schedule(IDS, 2), manager, relay, url, 1, 30, log=quiet, learning_rates=rates
    )

    assert [result.learning_rate for result in session.turns] == rates
    peer_rates = [turn.learning_rate for kind, turn in grid.turns if kind == protocol.TRAIN_AS_PEER]
    owner_rates = [turn.learning_rate for kind, turn in grid.turns if kind == protocol.TRAIN_AS_OWNER]
    assert peer_rates == owner_rates == rates
    # inst-1 trained in turns 0 and 4: its saved optimizers carry turn 4's rate, not the one restored from turn 0
    saved = torch.load(state_dir / "institutions" / "inst-1.pt", weights_only=True)
    assert saved["head_optimizer"]["param_groups"][0]["lr"] == rates[4]
    assert saved["tail_optimizer"]["param_groups"][0]["lr"] == rates[4]


def test_learning_rates_must_match_the_schedule(manager, relay_server):
    grid = FakeGrid(IDS)
    nodes, manager, relay, url = turn_args(grid, manager, relay_server)
    with pytest.raises(ValueError, match="one learning rate per turn"):
        run_session(grid, nodes, build_schedule(IDS, 1), manager, relay, url, 1, 30, log=quiet, learning_rates=[1e-3])


def test_evaluation_failure_names_the_institution(manager, relay_server):
    grid = FakeGrid(IDS, failing={("inst-3", protocol.EVALUATE_HELD_OUT)})
    nodes, manager, relay, url = turn_args(grid, manager, relay_server)

    with pytest.raises(SessionError, match="round 1 evaluation failed: inst-3 failed"):
        run_session(
            grid, nodes, build_schedule(IDS, 1), manager, relay, url, 1, 30, log=quiet,
            evaluation=EvaluationSettings("val", batch_size=5, timeout=10),
        )
    assert manager.latest_version == 4


@pytest.mark.parametrize("failing_role", [protocol.TRAIN_AS_PEER, protocol.TRAIN_AS_OWNER])
def test_failed_turn_does_not_change_the_backbone(manager, relay_server, failing_role):
    turn = Turn(1, "inst-1", "inst-2")
    failing_member = turn.compute_peer_id if failing_role == protocol.TRAIN_AS_PEER else turn.data_owner_id
    grid = FakeGrid(IDS, failing={(failing_member, failing_role)})
    nodes, manager, relay, url = turn_args(grid, manager, relay_server)

    with pytest.raises(SessionError, match="failed"):
        run_turn(grid, nodes, turn, manager, relay, url, num_batches=2, turn_timeout=2, log=quiet)
    assert manager.latest_version == 0
    assert relay.active_turn is None


def test_missing_reply_does_not_change_the_backbone(manager, relay_server):
    grid = FakeGrid(IDS)
    nodes, manager, relay, url = turn_args(grid, manager, relay_server)
    grid.silent = {"inst-2"}

    with pytest.raises(SessionError, match="did not reply"):
        run_turn(grid, nodes, Turn(1, "inst-1", "inst-2"), manager, relay, url, 2, turn_timeout=2, log=quiet)
    assert manager.latest_version == 0


def owner_checkpoints(state_dir, institution_id="inst-1"):
    return InstitutionCheckpoints(Site(institution_id, state_dir, state_dir / "data"))


def committed_fingerprint(state_dir, institution_id="inst-1"):
    return fingerprint(institution_checkpoint_state(state_dir / "institutions" / f"{institution_id}.pt"))


def test_uncommitted_turn_leaves_the_owner_checkpoint_unchanged(manager, relay_server, state_dir):
    """C1, first turn: the owner finished its batches, but nothing was committed, so nothing is promoted."""
    grid = FakeGrid(IDS)
    nodes, manager, relay, url = turn_args(grid, manager, relay_server)
    grid.silent = {"inst-2"}  # the peer trains, but its update never reaches the coordinator

    with pytest.raises(SessionError, match="did not reply"):
        run_turn(grid, nodes, Turn(1, "inst-1", "inst-2"), manager, relay, url, 2, turn_timeout=2, log=quiet)
    assert manager.latest_version == 0
    assert not (state_dir / "institutions" / "inst-1.pt").exists()
    assert [p.contribution_id for p in owner_checkpoints(state_dir).pending()] == ["baseline/inst-1-r1-v0/1"]


def test_uncommitted_later_turn_keeps_the_previous_owner_checkpoint(manager, relay_server, state_dir):
    """C1, later turn: the committed checkpoint from round 1 stays exactly as it was."""
    grid = FakeGrid(IDS)
    nodes, manager, relay, url = turn_args(grid, manager, relay_server)
    run_turn(grid, nodes, Turn(1, "inst-1", "inst-2"), manager, relay, url, 2, turn_timeout=30, log=quiet)
    before = committed_fingerprint(state_dir)

    grid.silent = {"inst-2"}
    with pytest.raises(SessionError, match="did not reply"):
        run_turn(grid, nodes, Turn(2, "inst-1", "inst-2"), manager, relay, url, 2, turn_timeout=2, log=quiet)

    assert manager.latest_version == 1
    assert committed_fingerprint(state_dir) == before
    assert owner_checkpoints(state_dir).committed_from() == CommittedFrom("baseline/inst-1-r1-v0/1", 1)


def test_session_leaves_every_owner_promoted_and_nothing_pending(manager, relay_server, state_dir):
    grid = FakeGrid(IDS)
    nodes, manager, relay, url = turn_args(grid, manager, relay_server)
    run_session(grid, nodes, build_schedule(IDS, 1), manager, relay, url, 1, 30, log=quiet)

    for version, institution_id in enumerate(IDS, start=1):
        checkpoints = owner_checkpoints(state_dir, institution_id)
        assert checkpoints.pending() == []
        assert checkpoints.committed_from() == CommittedFrom(f"baseline/{institution_id}-r1-v{version - 1}/1", version)
        assert manager.commit_record(version)["owner_id"] == institution_id


def test_lost_settlement_is_finished_when_the_session_restarts(manager, relay_server, state_dir):
    grid = FakeGrid(IDS, failing={("inst-1", protocol.SETTLE)})
    nodes, manager, relay, url = turn_args(grid, manager, relay_server)
    two_turns = [Turn(1, "inst-1", "inst-2"), Turn(1, "inst-2", "inst-3")]
    with pytest.raises(SessionError, match="v1 is committed, but inst-1 failed"):
        run_session(grid, nodes, two_turns, manager, relay, url, 1, 30, log=quiet)

    assert manager.latest_version == 1  # the session stopped: no later version while inst-1 is unsettled
    assert not (state_dir / "institutions" / "inst-1.pt").exists()
    (staged,) = owner_checkpoints(state_dir).pending()
    staged_state = fingerprint(institution_checkpoint_state(staged.path))

    grid.failing = set()
    for _ in range(2):  # the restart settles it; doing it again changes nothing
        run_session(grid, nodes, [], manager, relay, url, 1, 30, log=quiet)
        assert committed_fingerprint(state_dir) == staged_state
        assert owner_checkpoints(state_dir).pending() == []
        assert owner_checkpoints(state_dir).committed_from() == CommittedFrom(staged.contribution_id, 1)


def staged_states(state_dir, institution_id):
    return {
        pending.contribution_id: fingerprint(institution_checkpoint_state(pending.path))
        for pending in owner_checkpoints(state_dir, institution_id).pending()
    }


def test_restart_settles_each_staged_checkpoint_against_its_own_next_version(manager, relay_server, state_dir):
    """`run_turn` alone lets v2 commit while v1's owner is unsettled; a restart must still sort out each one."""
    grid = FakeGrid(IDS)
    nodes, manager, relay, url = turn_args(grid, manager, relay_server)

    grid.silent = {"inst-3"}  # inst-2 trains from v0, but its update never arrives
    with pytest.raises(SessionError, match="did not reply"):
        run_turn(grid, nodes, Turn(1, "inst-2", "inst-3"), manager, relay, url, 1, turn_timeout=2, log=quiet)
    grid.silent, grid.failing = set(), {("inst-1", protocol.SETTLE)}  # inst-1 wins v0 -> v1, never hears it
    with pytest.raises(SessionError, match="v1 is committed, but inst-1 failed"):
        run_turn(grid, nodes, Turn(1, "inst-1", "inst-2"), manager, relay, url, 1, turn_timeout=30, log=quiet)
    grid.failing = set()
    run_turn(grid, nodes, Turn(1, "inst-3", "inst-4"), manager, relay, url, 1, turn_timeout=30, log=quiet)
    grid.silent = {"inst-3"}  # inst-2 trains again, from v2: no outcome yet
    with pytest.raises(SessionError, match="did not reply"):
        run_turn(grid, nodes, Turn(2, "inst-2", "inst-3"), manager, relay, url, 1, turn_timeout=2, log=quiet)
    grid.silent = set()

    winner, superseded, unknown = "baseline/inst-1-r1-v0/1", "baseline/inst-2-r1-v0/1", "baseline/inst-2-r2-v2/1"
    assert manager.latest_version == 2 and manager.commit_record(1)["contribution_id"] == winner
    winner_state = staged_states(state_dir, "inst-1")[winner]
    inst2_before = staged_states(state_dir, "inst-2")
    assert set(inst2_before) == {superseded, unknown}

    restarted = CheckpointManager(manager.directory)  # a new coordinator process on the same store
    for _ in range(2):  # reconciling twice changes nothing the second time
        logs = []
        run_session(grid, nodes, [], restarted, relay, url, 1, 30, log=logs.append)

        assert owner_checkpoints(state_dir, "inst-1").committed_from() == CommittedFrom(winner, 1)
        assert committed_fingerprint(state_dir, "inst-1") == winner_state  # promoted, although v2 is latest
        assert owner_checkpoints(state_dir, "inst-1").pending() == []
        assert staged_states(state_dir, "inst-2") == {unknown: inst2_before[unknown]}  # superseded one discarded
        assert not (state_dir / "institutions" / "inst-2.pt").exists()  # inst-2 never had work committed
        assert owner_checkpoints(state_dir, "inst-3").committed_from() == CommittedFrom("baseline/inst-3-r1-v1/1", 2)
        assert any(unknown in line and "kept pending" in line for line in logs)


def test_turn_with_unregistered_institution_is_rejected(manager, relay_server):
    grid = FakeGrid(IDS[:2])
    nodes, manager, relay, url = turn_args(grid, manager, relay_server)
    with pytest.raises(SessionError, match="not registered"):
        run_turn(grid, nodes, Turn(1, "inst-1", "inst-3"), manager, relay, url, 2, 2, log=quiet)


def test_handler_rejects_a_turn_meant_for_another_institution(manager, relay_server):
    grid = FakeGrid(IDS)
    nodes, manager, relay, url = turn_args(grid, manager, relay_server)
    nodes["inst-2"], nodes["inst-3"] = nodes["inst-3"], nodes["inst-2"]  # coordinator misroutes

    with pytest.raises(SessionError, match="meant for"):
        run_turn(grid, nodes, Turn(1, "inst-1", "inst-2"), manager, relay, url, 2, turn_timeout=2, log=quiet)
    assert manager.latest_version == 0


def test_owner_without_its_data_fails_the_turn_without_waiting_for_the_timeout(manager, relay_server):
    grid = FakeGrid(IDS)
    grid.contexts[grid.node_of("inst-1")].run_config["partition-seed"] = 5
    nodes, manager, relay, url = turn_args(grid, manager, relay_server)

    started = time.monotonic()
    with pytest.raises(SessionError, match="inst-1 failed: .*no partition manifest"):
        run_turn(grid, nodes, Turn(1, "inst-1", "inst-2"), manager, relay, url, 2, turn_timeout=20, log=quiet)
    assert time.monotonic() - started < 10
    assert manager.latest_version == 0


def fingerprinted_session(state_dir, monkeypatch, name, policy):
    """A full four-hospital, two-round session in its own state directory; its final training state."""
    run_dir = state_dir / name
    monkeypatch.setenv("MEDWEAVE_STATE_DIR", str(run_dir))
    grid = FakeGrid(IDS)
    for context in grid.contexts.values():
        context.run_config["randomness-policy"] = policy
    manager = CheckpointManager(run_dir / "coordinator" / "checkpoints")
    manager.initialize(build_backbone(MODEL_CONFIG).state_dict())
    with RelayServer(Relay(), port=0) as server:
        nodes = register_institutions(grid, len(IDS), timeout=5, log=quiet)
        run_session(grid, nodes, build_schedule(IDS, 2), manager, server.relay, server.url, 2, 30, log=quiet)
    state, _ = manager.latest()
    parts = {"backbone": state}
    for institution_id in IDS:
        parts[institution_id] = institution_checkpoint_state(run_dir / "institutions" / f"{institution_id}.pt")
    return training_fingerprint(parts), parts


def test_repeated_sessions_under_batch_v2_reach_identical_training_state(state_dir, monkeypatch):
    runs = [fingerprinted_session(state_dir, monkeypatch, f"run-{index}", "batch-v2") for index in range(3)]

    first, parts = runs[0]
    assert all(run == first for run, _ in runs[1:])
    assert set(first.parts) == {"backbone", *IDS}
    for institution_id in IDS:  # the compared state includes trained optimizer state, not just weights
        optimizer_state = parts[institution_id]["tail_optimizer"]["state"]
        assert optimizer_state and all(int(entry["step"]) == 4 for entry in optimizer_state.values())


def test_repeated_legacy_sessions_do_not_reach_identical_training_state(state_dir, monkeypatch):
    """Contrast: round-v1 draws dropout from the process-wide generator, so two runs differ."""
    first, _ = fingerprinted_session(state_dir, monkeypatch, "legacy-0", "round-v1")
    second, _ = fingerprinted_session(state_dir, monkeypatch, "legacy-1", "round-v1")
    assert first.digest != second.digest
