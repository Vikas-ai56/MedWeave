"""T2.1 harness: Backbone averaging rule and the pairing checks between the two arms."""

from dataclasses import replace

import pytest
import torch

from experiments.distributed.sync_backbone_avg import (
    Config,
    average_backbone_deltas,
    paired_summary,
    pairing_problems,
    run_arm,
)

TINY = Config(seed=0, rounds=2, batches_per_turn=2, batch_size=4, evaluation_batch_size=4)


def test_averaging_moves_the_base_by_the_weighted_mean_delta():
    base = {"w": torch.zeros(3), "b": torch.ones(1)}
    updates = {"inst-2": ({"w": torch.full((3,), 4.0), "b": torch.ones(1)}, 0.75), "inst-1": ({"w": torch.full((3,), 8.0), "b": torch.full((1,), 3.0)}, 0.25)}
    merged = average_backbone_deltas(base, updates)
    assert torch.equal(merged["w"], torch.full((3,), 5.0))  # 0.75 * 4 + 0.25 * 8
    assert torch.equal(merged["b"], torch.full((1,), 1.5))  # 1 + 0.25 * 2
    assert merged.keys() == base.keys()


def test_averaging_refuses_bad_weights_and_foreign_tensors():
    base = {"w": torch.zeros(2)}
    with pytest.raises(ValueError, match="sum to 1"):
        average_backbone_deltas(base, {"inst-1": ({"w": torch.ones(2)}, 0.5)})
    with pytest.raises(ValueError, match="does not match"):
        average_backbone_deltas(base, {"inst-1": ({"w": torch.ones(2), "head.w": torch.ones(2)}, 1.0)})


@pytest.fixture
def arms(provisioned_data_dir):
    return {arm: run_arm(arm, TINY, provisioned_data_dir) for arm in ("sequential", "averaging")}


def test_paired_arms_match_in_everything_but_the_backbone_flow(arms):
    sequential, averaging = arms["sequential"], arms["averaging"]

    assert pairing_problems(sequential, averaging) == []
    assert sequential.start == averaging.start  # identical starting models
    assert sequential.noise == averaging.noise  # same noise draws per owner and batch position
    assert sequential.examples == averaging.examples == {owner: 2 * 2 * 4 for owner in TINY.institutions}
    assert (sequential.versions, averaging.versions) == (2 * 4, 2)  # one version per turn vs per round
    assert sequential.final_backbone != averaging.final_backbone


def test_averaging_arm_shares_each_base_and_keeps_private_state(arms):
    averaging = arms["averaging"]
    assert all(len(set(bases.values())) == 1 for bases in averaging.bases)
    assert averaging.weights == [dict.fromkeys(TINY.institutions, 0.25)] * 2
    assert averaging.private_retained


def test_averaging_arm_repeats_exactly(provisioned_data_dir, arms):
    again = run_arm("averaging", TINY, provisioned_data_dir)
    assert again.final_backbone == arms["averaging"].final_backbone
    assert again.evaluations == arms["averaging"].evaluations


def test_pairing_check_catches_a_mismatched_pair(provisioned_data_dir, arms):
    noise_off = run_arm("averaging", replace(TINY, noise_std=0.0), provisioned_data_dir)
    assert "noise differs" in pairing_problems(arms["sequential"], noise_off)  # no draws in one arm
    other_start = replace(arms["averaging"], start={**arms["averaging"].start, "backbone": "other"})
    assert "start differs" in pairing_problems(arms["sequential"], other_start)


def test_summary_reports_percentage_points_per_hospital(arms):
    summary = paired_summary({0: arms})
    seed = summary["seeds"][0]
    for result in seed["hospitals"].values():
        assert result["difference_pp"] == pytest.approx(100 * (result["averaging"] - result["sequential"]))
    assert summary["macro_difference_pp"]["mean"] == pytest.approx(seed["macro_difference_pp"])
    assert seed["pairing_problems"] == []
