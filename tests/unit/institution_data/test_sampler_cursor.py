"""The sampler cursor: a position in an owner's stream of full batches over seeded epochs."""

import numpy as np
import pytest
import torch

from institution_data.batches import (
    ImageLabelDataset,
    round_cursor,
    training_loader,
    training_loader_at,
)
from institution_data.pathmnist import Split

# Ten samples in batches of three: three full batches per epoch, so epochs start at cursors 0, 3, 6, ...
SAMPLES, BATCH, SEED = 10, 3, 7


def dataset(size: int = SAMPLES) -> ImageLabelDataset:
    generator = np.random.default_rng(1)
    images = generator.integers(0, 256, (size, 28, 28, 3), dtype=np.uint8)
    return ImageLabelDataset(Split(images, np.arange(size, dtype=np.int64) % 9))


def indices(loader) -> list[list[int]]:
    return [list(batch) for batch in loader.batch_sampler]


def batches(loader) -> list[tuple[torch.Tensor, torch.Tensor]]:
    return [(images.clone(), labels.clone()) for images, labels in loader]


def assert_same_batches(actual, expected):
    assert len(actual) == len(expected)
    for (images, labels), (expected_images, expected_labels) in zip(actual, expected):
        assert torch.equal(images, expected_images) and torch.equal(labels, expected_labels)


def test_round_cursor_reproduces_the_recorded_round_schedule():
    """Sample indices the round-based sampler produced before cursors existed (seed 7, 2 batches a turn)."""
    recorded = {
        1: [[8, 0, 7], [1, 3, 6]],
        2: [[2, 4, 5], [9, 0, 8]],  # crosses from epoch 0 into epoch 1
        3: [[6, 7, 1], [3, 4, 2]],
    }
    data = dataset()
    for round_number, expected in recorded.items():
        assert round_cursor(round_number, 2) == (round_number - 1) * 2
        assert indices(training_loader_at(data, BATCH, SEED, round_cursor(round_number, 2), 2)) == expected
        assert indices(training_loader(data, BATCH, SEED, round_number, 2)) == expected


@pytest.mark.parametrize("num_batches", [1, 2, 4])
@pytest.mark.parametrize("round_number", [1, 2, 5])
def test_cursor_at_round_start_yields_the_round_based_batches(round_number, num_batches):
    data = dataset()
    assert_same_batches(
        batches(training_loader_at(data, BATCH, SEED, (round_number - 1) * num_batches, num_batches)),
        batches(training_loader(data, BATCH, SEED, round_number, num_batches)),
    )


@pytest.mark.parametrize("budgets", [(2, 5), (5, 2), (1, 1, 5), (4, 3)])
def test_consecutive_budgets_match_one_uninterrupted_turn_across_epochs(budgets):
    data, start = dataset(), 1
    total = sum(budgets)
    assert start // 3 != (start + total - 1) // 3  # the work crosses at least one epoch boundary

    pieces, cursor = [], start
    for budget in budgets:
        pieces += batches(training_loader_at(data, BATCH, SEED, cursor, budget))
        cursor += budget  # what the next assignment is given once this work is committed

    assert cursor == start + total
    assert_same_batches(pieces, batches(training_loader_at(data, BATCH, SEED, start, total)))


def test_replaying_a_saved_cursor_reproduces_the_batches():
    data = dataset()
    saved = 4
    first = batches(training_loader_at(data, BATCH, SEED, saved, 3))
    batches(training_loader_at(data, BATCH, SEED, 0, 9))  # unrelated reads in between change nothing
    assert_same_batches(batches(training_loader_at(data, BATCH, SEED, saved, 3)), first)


def test_cursor_and_round_must_be_in_range():
    with pytest.raises(ValueError, match="sampler cursor must be >= 0"):
        training_loader_at(dataset(), BATCH, SEED, -1, 2)
    with pytest.raises(ValueError, match="round_number starts at 1"):
        training_loader(dataset(), BATCH, SEED, 0, 2)
