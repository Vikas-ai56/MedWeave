"""Staged institution checkpoints: stage, then promote, discard or keep on the contribution's outcome."""

import os
import shutil

import pytest
import torch

from coordinator.checkpoint_manager.manager import CheckpointManager
from coordinator.engine import staging
from coordinator.engine.fingerprint import (
    fingerprint,
    institution_checkpoint_state,
    institution_state,
)
from coordinator.engine.handlers import Site
from coordinator.engine.staging import (
    ABORTED,
    UNKNOWN,
    CommittedFrom,
    InstitutionCheckpoints,
    ManagerOutcomes,
    Settlement,
    committed,
)
from split_learning.backbone import build_backbone
from split_learning.checkpoint import load_institution_checkpoint
from split_learning.compute_peer import BackboneUpdate
from split_learning.config import SplitModelConfig, optimizer_factory
from split_learning.institution import Institution

OWNER = "inst-1"
CONFIG = SplitModelConfig(in_channels=1, image_size=(8, 8), head_channels=(4,), backbone_channels=(6,), num_classes=3)
OPTIMIZER = optimizer_factory("adamw", 1e-3, 1e-4)
FIRST, SECOND, RETRY = "run-1/r1-inst-1/1", "run-1/r2-inst-1/1", "run-1/r2-inst-1/2"


class Outcomes(dict):
    """An in-memory outcome source: contribution id -> outcome, unknown otherwise."""

    def outcome(self, contribution_id, base_version):
        return self.get(contribution_id, UNKNOWN)


@pytest.fixture
def checkpoints(tmp_path) -> InstitutionCheckpoints:
    return InstitutionCheckpoints(Site(OWNER, tmp_path, tmp_path / "data"))


def institution(shift: float) -> Institution:
    """A distinct, reproducible Head/Tail state; `shift` stands in for one turn of training."""
    result = Institution(OWNER, CONFIG, OPTIMIZER)
    with torch.no_grad():
        for parameter in [*result.head.parameters(), *result.tail.parameters()]:
            parameter.add_(shift)
    return result


def state_of(trained: Institution) -> str:
    return fingerprint(institution_state(trained))


def committed_state(checkpoints: InstitutionCheckpoints) -> str:
    return fingerprint(institution_checkpoint_state(checkpoints.committed_path))


def promoted(checkpoints, contribution_id, version, shift):
    checkpoints.stage(contribution_id, str(version - 1), institution(shift))
    assert checkpoints.settle(contribution_id, committed(version)) is Settlement.PROMOTED


# Before commit


def test_staging_a_first_turn_writes_no_committed_checkpoint(checkpoints):
    trained = institution(0.1)
    pending = checkpoints.stage(FIRST, "0", trained)

    assert not checkpoints.committed_path.exists()
    assert pending.path.is_relative_to(checkpoints.pending_dir)
    assert pending.path.parts[-3:] == ("run-1", "r1-inst-1", "1.pt")  # staged under run/task/attempt
    assert fingerprint(institution_checkpoint_state(pending.path)) == state_of(trained)


def test_staging_a_later_turn_keeps_the_committed_checkpoint_usable(checkpoints):
    promoted(checkpoints, FIRST, 1, 0.1)
    before = committed_state(checkpoints)

    checkpoints.stage(SECOND, "1", institution(0.2))

    assert committed_state(checkpoints) == before
    reloaded = Institution(OWNER, CONFIG, OPTIMIZER)
    load_institution_checkpoint(checkpoints.committed_path, reloaded)  # the next turn still trains from it
    assert state_of(reloaded) == before


def test_unknown_outcome_keeps_both_checkpoints(checkpoints):
    promoted(checkpoints, FIRST, 1, 0.1)
    before = committed_state(checkpoints)
    checkpoints.stage(SECOND, "1", institution(0.2))

    assert checkpoints.recover(Outcomes()) == {SECOND: Settlement.KEPT}  # e.g. after a timeout
    assert committed_state(checkpoints) == before
    assert [pending.contribution_id for pending in checkpoints.pending()] == [SECOND]


def test_aborted_contribution_is_discarded(checkpoints):
    promoted(checkpoints, FIRST, 1, 0.1)
    before = committed_state(checkpoints)
    checkpoints.stage(SECOND, "1", institution(0.2))

    assert checkpoints.settle(SECOND, ABORTED) is Settlement.DISCARDED
    assert checkpoints.pending() == []
    assert committed_state(checkpoints) == before


# After commit


def test_promotion_installs_exactly_the_staged_state(checkpoints):
    trained = institution(0.1)
    checkpoints.stage(FIRST, "0", trained)

    assert checkpoints.settle(FIRST, committed(1)) is Settlement.PROMOTED
    assert committed_state(checkpoints) == state_of(trained)
    assert checkpoints.committed_from() == CommittedFrom(FIRST, 1)
    assert checkpoints.pending() == []


def test_only_the_committed_attempt_is_promoted(checkpoints):
    promoted(checkpoints, FIRST, 1, 0.1)
    checkpoints.stage(SECOND, "1", institution(0.2))  # attempt 1 of task r2: timed out, later aborted
    retry = institution(0.3)
    checkpoints.stage(RETRY, "1", retry)  # attempt 2 of the same task: committed as v2

    settled = checkpoints.recover(Outcomes({SECOND: ABORTED, RETRY: committed(2)}))

    assert settled == {SECOND: Settlement.DISCARDED, RETRY: Settlement.PROMOTED}
    assert committed_state(checkpoints) == state_of(retry)
    assert checkpoints.committed_from() == CommittedFrom(RETRY, 2)


def test_lost_settlement_is_finished_by_recovery_and_recovery_can_repeat(checkpoints):
    trained = institution(0.1)
    checkpoints.stage(FIRST, "0", trained)
    outcomes = Outcomes({FIRST: committed(1)})  # committed, but the owner never heard

    assert checkpoints.recover(outcomes) == {FIRST: Settlement.PROMOTED}
    assert checkpoints.recover(outcomes) == {}
    assert checkpoints.settle(FIRST, committed(1)) is Settlement.ALREADY_PROMOTED  # a repeated settlement
    assert committed_state(checkpoints) == state_of(trained)


def test_crash_before_the_committed_checkpoint_is_replaced(checkpoints, monkeypatch):
    promoted(checkpoints, FIRST, 1, 0.1)
    before = committed_state(checkpoints)
    trained = institution(0.2)
    checkpoints.stage(SECOND, "1", trained)

    real_replace = os.replace

    def crash_on_committed(source, target):
        if os.fspath(target) == os.fspath(checkpoints.committed_path):
            raise OSError("simulated crash")
        real_replace(source, target)

    monkeypatch.setattr(staging.os, "replace", crash_on_committed)
    with pytest.raises(OSError, match="simulated crash"):
        checkpoints.settle(SECOND, committed(2))
    monkeypatch.undo()

    assert committed_state(checkpoints) == before  # the old checkpoint is intact
    assert list(checkpoints.committed_path.parent.glob("*.tmp"))  # the interrupted write is left behind
    assert checkpoints.recover(Outcomes({SECOND: committed(2)})) == {SECOND: Settlement.PROMOTED}
    assert committed_state(checkpoints) == state_of(trained)
    assert not list(checkpoints.committed_path.parent.glob("*.tmp"))


def test_crash_after_replacing_but_before_removing_the_pending_file(checkpoints, tmp_path):
    trained = institution(0.1)
    pending = checkpoints.stage(FIRST, "0", trained)
    saved = tmp_path / "pending-copy.pt"
    shutil.copy(pending.path, saved)
    checkpoints.settle(FIRST, committed(1))
    shutil.copy(saved, pending.path)  # the disk as a crash between the two steps leaves it

    assert checkpoints.recover(Outcomes({FIRST: committed(1)})) == {FIRST: Settlement.ALREADY_PROMOTED}
    assert checkpoints.pending() == []
    assert committed_state(checkpoints) == state_of(trained)


def test_crash_while_staging_leaves_no_pending_and_the_committed_checkpoint(checkpoints, monkeypatch):
    promoted(checkpoints, FIRST, 1, 0.1)
    before = committed_state(checkpoints)

    def crash(source, target):
        raise OSError("simulated crash")

    monkeypatch.setattr(staging.os, "replace", crash)
    with pytest.raises(OSError):
        checkpoints.stage(SECOND, "1", institution(0.2))
    monkeypatch.undo()

    assert checkpoints.pending() == []
    assert committed_state(checkpoints) == before
    assert checkpoints.recover(Outcomes()) == {}
    assert not list(checkpoints.pending_dir.rglob("*.tmp"))


# Abort, reassignment and late replies


def test_late_reply_from_an_old_attempt_never_replaces_newer_state(checkpoints):
    retry = institution(0.3)
    promoted(checkpoints, FIRST, 1, 0.1)
    checkpoints.stage(RETRY, "1", retry)
    checkpoints.settle(RETRY, committed(2))

    checkpoints.stage(SECOND, "1", institution(0.2))  # the slow attempt 1 finishes after attempt 2 won

    assert committed_state(checkpoints) == state_of(retry)
    assert checkpoints.settle(SECOND, committed(2)) is Settlement.SUPERSEDED  # a wrong claim on v2
    assert checkpoints.pending() == []
    checkpoints.stage(SECOND, "1", institution(0.2))
    assert checkpoints.settle(SECOND, committed(1)) is Settlement.SUPERSEDED  # an older version
    assert committed_state(checkpoints) == state_of(retry)
    assert checkpoints.committed_from() == CommittedFrom(RETRY, 2)


def test_settling_unknown_work_reports_it_missing(checkpoints):
    assert checkpoints.settle(FIRST, committed(1)) is Settlement.MISSING
    assert checkpoints.settle(FIRST, ABORTED) is Settlement.MISSING
    assert not checkpoints.committed_path.exists()


# Evidence from the coordinator's commit records


def test_commit_records_decide_the_outcome_and_survive_a_restart(tmp_path, checkpoints):
    directory = tmp_path / "coordinator"
    manager = CheckpointManager(directory)
    initial = build_backbone(CONFIG).state_dict()
    manager.initialize(initial)
    trained = institution(0.1)
    checkpoints.stage(FIRST, "0", trained)

    assert ManagerOutcomes(manager).outcome(FIRST, "0") == UNKNOWN  # no version 1 yet: maybe still coming
    assert checkpoints.recover(ManagerOutcomes(manager)) == {FIRST: Settlement.KEPT}

    manager.commit(BackboneUpdate("0", initial, 1), "inst-2", contribution_id=FIRST, owner_id=OWNER)
    restarted = ManagerOutcomes(CheckpointManager(directory))  # evidence is on disk, not in memory

    assert restarted.outcome(FIRST, "0") == committed(1)
    assert restarted.outcome(RETRY, "0") == ABORTED  # version 1 went to other work: can never commit
    assert restarted.outcome(SECOND, "1") == UNKNOWN
    assert checkpoints.recover(restarted) == {FIRST: Settlement.PROMOTED}
    assert checkpoints.recover(restarted) == {}
    assert committed_state(checkpoints) == state_of(trained)


def test_contribution_ids_cannot_escape_the_pending_directory(checkpoints):
    with pytest.raises(ValueError, match="invalid contribution id"):
        checkpoints.stage("run-1/../escape", "0", institution(0.1))


def test_an_institution_cannot_stage_into_another_ones_state(checkpoints):
    with pytest.raises(ValueError, match="cannot stage"):
        checkpoints.stage(FIRST, "0", Institution("inst-2", CONFIG, OPTIMIZER))
