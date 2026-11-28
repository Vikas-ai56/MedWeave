"""The assigned sampler cursor reaches the owner's batches; the Flower baseline keeps its round schedule."""

from dataclasses import replace

import pytest
import torch

from coordinator.engine.handlers import Site, turn_batches
from coordinator.engine.manifest import Assignment, Contribution
from coordinator.engine.turn import RunSettings, TurnAssignment
from coordinator.flower_app.protocol import TurnInfo

# The shared test data gives each owner 10 training samples: two full batches of 4 per epoch.
FLOWER_SETTINGS = RunSettings("adamw", 1e-4, 0, 4, True, 0.2, 0.1, 0)
PLAIN_SETTINGS = replace(FLOWER_SETTINGS, augment=False)


@pytest.fixture
def owner(tmp_path, provisioned_data_dir) -> Site:
    return Site("inst-1", tmp_path, provisioned_data_dir)


def assignment(cursor: int, budget: int) -> Assignment:
    return Assignment(
        run_id="run-1",
        manifest_id="m",
        task_id=f"t{cursor}",
        attempt=1,
        round_number=1,
        owner_id="inst-1",
        provider_id="inst-2",
        base_version="0",
        lease_epoch=1,
        work_budget=budget,
        sampler_cursor=cursor,
        learning_rate=1e-3,
    )


def collect(site, settings, turn):
    return [(images.clone(), labels.clone()) for images, labels in turn_batches(site, settings, turn)]


def assert_same_batches(actual, expected):
    assert len(actual) == len(expected)
    for (images, labels), (expected_images, expected_labels) in zip(actual, expected):
        assert torch.equal(images, expected_images) and torch.equal(labels, expected_labels)


@pytest.mark.parametrize("round_number", [1, 2, 3])
def test_explicit_round_cursor_keeps_the_flower_batches(owner, round_number):
    flower = TurnAssignment(round_number, "inst-1", "inst-2", "0", "", num_batches=3, timeout=10)
    assigned = replace(flower, sampler_cursor=(round_number - 1) * 3)
    assert flower.first_batch == assigned.first_batch == (round_number - 1) * 3
    assert_same_batches(collect(owner, FLOWER_SETTINGS, assigned), collect(owner, FLOWER_SETTINGS, flower))


def test_two_assignments_continue_where_the_committed_one_stopped(owner):
    first = assignment(cursor=1, budget=2)
    first_work = Contribution(first, "shared", "private", steps=2, samples=8)
    second = assignment(cursor=first_work.next_cursor, budget=3)
    whole = assignment(cursor=1, budget=5)  # positions 1..5 span epochs 0, 1 and 2

    pieces = collect(owner, PLAIN_SETTINGS, first.as_turn(10)) + collect(owner, PLAIN_SETTINGS, second.as_turn(10))
    assert second.sampler_cursor == 3
    assert_same_batches(pieces, collect(owner, PLAIN_SETTINGS, whole.as_turn(10)))


def test_replaying_an_assignment_reproduces_its_batches(owner):
    turn = assignment(cursor=4, budget=3).as_turn(10)
    assert_same_batches(collect(owner, FLOWER_SETTINGS, turn), collect(owner, FLOWER_SETTINGS, turn))


def test_flower_record_carries_the_cursor_only_when_assigned():
    flower = TurnInfo(2, "inst-1", "inst-2", "3", "http://relay", 5, 9.0, 1e-3)
    assert "sampler_cursor" not in flower.to_record()  # the baseline's messages are unchanged
    assert TurnInfo.from_record(flower.to_record()) == flower

    assigned = replace(flower, sampler_cursor=7)
    restored = TurnInfo.from_record(assigned.to_record())
    assert restored == assigned and restored.first_batch == 7
