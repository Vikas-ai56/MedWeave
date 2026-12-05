"""Randomness policies: the legacy Flower stream stays reproducible; batch-v2 keys randomness by batch position."""

import hashlib
import threading
from dataclasses import replace

import pytest
import torch

from coordinator.engine.fingerprint import fingerprint, institution_state
from coordinator.engine.handlers import Site, owner_batches, turn_batches
from coordinator.engine.manifest import RunManifest, TensorSpec
from coordinator.engine.randomness import BATCH_V2, ROUND_V1
from coordinator.engine.turn import MODEL_CONFIG, RunSettings, TurnAssignment
from split_learning.compute_peer import ComputePeer
from split_learning.institution import Institution

OWNERS = ("inst-1", "inst-2", "inst-3", "inst-4")
FLOWER_SETTINGS = RunSettings("adamw", 1e-4, 0, 4, True, 0.2, 0.1, 0)
V2 = replace(FLOWER_SETTINGS, randomness=BATCH_V2)
# The shared test data gives each owner 10 training samples: two full batches of 4 per epoch, so
# positions 0-1 are epoch 0, 2-3 epoch 1, 4-5 epoch 2.

# SHA-256 of every batch the Flower owner turn trained on before T1.4 (recorded as a probe then, pinned
# here): four owners x budgets 2 and 3 x rounds 1-3, augmentation on, legacy policy.
LEGACY_BATCH_DIGEST = "c159b6a488720c8dbb05bbc170742de0b6d89284345fbf2c31b21ed3a802446e"


def legacy_digest(tmp_path, data_dir, settings) -> str:
    digest = hashlib.sha256()
    for owner in OWNERS:
        for num_batches in (2, 3):
            for round_number in (1, 2, 3):
                turn = TurnAssignment(round_number, owner, "inst-9", "0", "", num_batches, 10)
                for images, labels in turn_batches(Site(owner, tmp_path, data_dir), settings, turn):
                    digest.update(images.numpy().tobytes() + labels.numpy().tobytes())
    return digest.hexdigest()


@pytest.fixture
def owner(tmp_path, provisioned_data_dir) -> Site:
    return Site("inst-1", tmp_path, provisioned_data_dir)


def turn(cursor: int, budget: int, round_number: int = 1) -> TurnAssignment:
    return TurnAssignment(round_number, "inst-1", "inst-2", "0", "", budget, 10, sampler_cursor=cursor)


def collect(site, settings, assigned):
    return [(images.clone(), labels.clone()) for images, labels in turn_batches(site, settings, assigned)]


def split(site, settings, start, budgets):
    pieces, cursor = [], start
    for round_number, budget in enumerate(budgets, start=1):  # each piece its own assignment and round
        pieces += collect(site, settings, turn(cursor, budget, round_number))
        cursor += budget
    return pieces


def same(actual, expected) -> bool:
    return len(actual) == len(expected) and all(
        torch.equal(a_images, e_images) and torch.equal(a_labels, e_labels)
        for (a_images, a_labels), (e_images, e_labels) in zip(actual, expected, strict=True)
    )


# Legacy behavior and the policy record


def test_legacy_flower_batches_keep_their_pinned_digest(tmp_path, provisioned_data_dir):
    assert FLOWER_SETTINGS.randomness == ROUND_V1  # the default
    assert legacy_digest(tmp_path, provisioned_data_dir, FLOWER_SETTINGS) == LEGACY_BATCH_DIGEST


def test_policy_comes_from_the_run_config_and_defaults_to_legacy():
    config = {
        "optimizer": "adamw", "weight-decay": 1e-4, "partition-seed": 0, "batch-size": 4,
        "augment": True, "augment-jitter": 0.2, "noise-std": 0.1, "noise-seed": 0,
    }
    assert RunSettings.from_mapping(config).randomness == ROUND_V1
    assert RunSettings.from_mapping({**config, "randomness-policy": "batch-v2"}) == V2
    with pytest.raises(ValueError, match="randomness policy"):
        RunSettings.from_mapping({**config, "randomness-policy": "batch-v3"})


def test_run_manifest_identifies_the_policy():
    def manifest(settings):
        return RunManifest(
            "run-1", "path_cnn_v1-group", "1", "data", "seed-0", (),
            TensorSpec("head_output", (32, 14, 14), "torch.float32"),
            TensorSpec("backbone_output", (128, 7, 7), "torch.float32"),
            1, "institution-checkpoint-v1", "backbone", "sync-backbone-fedavg", OWNERS, settings, 0,
        )

    legacy, batch = manifest(FLOWER_SETTINGS), manifest(V2)
    assert legacy.manifest_id != batch.manifest_id
    assert batch.to_dict()["settings"]["randomness"] == BATCH_V2
    assert RunManifest.from_dict(batch.to_dict()) == batch


# Exit check 2: split assignments reproduce the augmented tensors


@pytest.mark.parametrize("budgets", [(1, 4), (3, 2), (2, 1, 2)])
def test_batch_v2_split_assignments_reproduce_the_augmented_tensors(owner, budgets):
    whole = collect(owner, V2, turn(cursor=1, budget=5))  # positions 1-5: epochs 0, 1 and 2
    unaugmented = collect(owner, replace(V2, augment=False), turn(cursor=1, budget=5))

    assert not same(whole, unaugmented)  # the tensors compared really are augmented
    assert same(split(owner, V2, start=1, budgets=budgets), whole)


def test_batch_v2_replays_a_saved_cursor_and_a_retry(owner):
    saved = collect(owner, V2, turn(cursor=3, budget=2))
    collect(owner, V2, turn(cursor=0, budget=6))  # unrelated work in between
    assert same(collect(owner, V2, turn(cursor=3, budget=2)), saved)  # replay from the saved cursor
    assert same(collect(owner, V2, turn(cursor=3, budget=2, round_number=7)), saved)  # retried later


def test_legacy_split_does_not_reproduce_the_augmentation(owner):
    """Why batch-v2 exists: round-v1 reseeds per turn, so splitting work changes the transforms."""
    whole = collect(owner, FLOWER_SETTINGS, turn(cursor=1, budget=5))
    assert not same(split(owner, FLOWER_SETTINGS, start=1, budgets=(3, 2)), whole)


def test_batch_v2_changes_the_transforms_but_not_the_batch_order(owner):
    legacy, batch = collect(owner, FLOWER_SETTINGS, turn(1, 4)), collect(owner, V2, turn(1, 4))
    assert [labels.tolist() for _, labels in legacy] == [labels.tolist() for _, labels in batch]
    assert not same(legacy, batch)


# Dropout follows the batch position, and other roles cannot perturb a stream


def dropout_outputs(site, settings, assigned) -> list[torch.Tensor]:
    """The Tail's training-mode output on a fixed input for every batch, as the owner trains them."""
    institution = Institution(site.institution_id, MODEL_CONFIG)
    institution.train()
    probe = torch.ones(2, *MODEL_CONFIG.backbone_output_shape)
    with torch.no_grad():
        return [institution.tail(probe).clone() for _ in owner_batches(site, settings, assigned, institution)]


def test_batch_v2_dropout_masks_follow_the_batch_position(owner):
    whole = dropout_outputs(owner, V2, turn(cursor=1, budget=5))
    pieces = dropout_outputs(owner, V2, turn(cursor=1, budget=3)) + dropout_outputs(owner, V2, turn(cursor=4, budget=2))

    assert len({tuple(output.flatten().tolist()) for output in whole}) == 5  # a different mask per batch
    assert all(torch.equal(a, b) for a, b in zip(pieces, whole, strict=True))


def test_legacy_dropout_still_uses_the_process_wide_generator(owner):
    institution = Institution("inst-1", MODEL_CONFIG)
    list(owner_batches(owner, FLOWER_SETTINGS, turn(cursor=0, budget=2), institution))
    assert institution.tail.layers[2].generator is None


def stream(site) -> tuple[list, list[torch.Tensor]]:
    assigned = turn(cursor=1, budget=5)
    return collect(site, V2, assigned), dropout_outputs(site, V2, assigned)


def test_building_models_in_another_role_does_not_perturb_a_training_stream(owner):
    expected_batches, expected_dropout = stream(owner)

    stop = threading.Event()

    def other_role():  # another institution's turn starting: models built, the process-wide generator used
        while not stop.is_set():
            ComputePeer(MODEL_CONFIG)
            Institution("inst-2", MODEL_CONFIG)
            torch.rand(1000)

    others = [threading.Thread(target=other_role) for _ in range(2)]
    for thread in others:
        thread.start()
    try:
        batches, dropout = stream(owner)
    finally:
        stop.set()
        for thread in others:
            thread.join()

    assert same(batches, expected_batches)
    assert all(torch.equal(a, b) for a, b in zip(dropout, expected_dropout, strict=True))


def test_a_batch_v2_stream_draws_nothing_from_the_process_wide_generator(owner):
    """Another owner may be inside `seeded` at that moment: one draw here would change the weights it builds."""
    institution = Institution("inst-1", MODEL_CONFIG)
    before = torch.get_rng_state()
    for _ in owner_batches(owner, V2, turn(cursor=1, budget=5), institution):
        assert torch.equal(torch.get_rng_state(), before)
    assert torch.equal(torch.get_rng_state(), before)


def test_concurrent_construction_builds_identical_models():
    expected = fingerprint(
        {"institution": institution_state(Institution("inst-1", MODEL_CONFIG)), "backbone": asdict_state(ComputePeer(MODEL_CONFIG))}
    )
    start, built = threading.Barrier(8), []

    def build():
        start.wait()
        institution, peer = Institution("inst-1", MODEL_CONFIG), ComputePeer(MODEL_CONFIG)
        built.append(fingerprint({"institution": institution_state(institution), "backbone": asdict_state(peer)}))

    threads = [threading.Thread(target=build) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert built == [expected] * 8


def asdict_state(peer: ComputePeer) -> dict:
    return dict(peer.backbone.state_dict())
