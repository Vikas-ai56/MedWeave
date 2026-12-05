"""Training-state fingerprints: stable for equal state, sensitive to every part of it."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from coordinator.engine.fingerprint import (
    backbone_checkpoint_state,
    compute_peer_state,
    fingerprint,
    institution_checkpoint_state,
    institution_state,
    training_fingerprint,
)
from split_learning.backbone import build_backbone
from split_learning.checkpoint import (
    load_institution_checkpoint,
    save_backbone_checkpoint,
    save_institution_checkpoint,
)
from split_learning.compute_peer import ComputePeer
from split_learning.config import SplitModelConfig, optimizer_factory, set_learning_rate
from split_learning.institution import Institution
from split_learning.training import train_batches

REPO_ROOT = Path(__file__).resolve().parents[3]
OWNER = "inst-1"
CONFIG = SplitModelConfig(
    in_channels=1, image_size=(8, 8), head_channels=(4,), backbone_channels=(6,), num_classes=3
)
OPTIMIZER = optimizer_factory("adamw", 1e-3, 1e-4)


def trained() -> tuple[Institution, ComputePeer]:
    """Two AdamW steps on fixed batches, so every optimizer holds moments and a step count."""
    institution = Institution(OWNER, CONFIG, OPTIMIZER)
    peer = ComputePeer(CONFIG, OPTIMIZER)
    peer.load_backbone(build_backbone(CONFIG).state_dict(), "0")
    generator = torch.Generator().manual_seed(0)
    batches = [
        (torch.randn(4, 1, 8, 8, generator=generator), torch.randint(0, 3, (4,), generator=generator))
        for _ in range(2)
    ]
    train_batches(institution, peer, batches)
    return institution, peer


def parts(institution: Institution, peer: ComputePeer) -> dict[str, object]:
    return {"peer": compute_peer_state(peer), OWNER: institution_state(institution)}


def test_the_same_training_reaches_the_same_fingerprint():
    assert training_fingerprint(parts(*trained())) == training_fingerprint(parts(*trained()))


def test_institution_checkpoint_round_trip_keeps_the_fingerprint(tmp_path):
    institution, _ = trained()
    path = tmp_path / "inst-1.pt"
    save_institution_checkpoint(path, institution)

    restored = Institution(OWNER, CONFIG, OPTIMIZER)
    load_institution_checkpoint(path, restored)

    expected = fingerprint(institution_state(institution))
    assert fingerprint(institution_checkpoint_state(path)) == expected
    assert fingerprint(institution_state(restored)) == expected


def test_backbone_checkpoint_round_trip_keeps_the_fingerprint(tmp_path):
    _, peer = trained()
    path = tmp_path / "backbone_v1.pt"
    save_backbone_checkpoint(path, peer.backbone.state_dict(), "1")

    restored = ComputePeer(CONFIG, OPTIMIZER)
    restored.load_backbone(backbone_checkpoint_state(path), "1")

    expected = fingerprint(peer.backbone.state_dict())
    assert fingerprint(backbone_checkpoint_state(path)) == expected
    assert fingerprint(restored.backbone.state_dict()) == expected


def test_fresh_processes_compute_the_same_fingerprint(tmp_path):
    institution, peer = trained()
    backbone_path, institution_path = tmp_path / "backbone_v1.pt", tmp_path / "inst-1.pt"
    save_backbone_checkpoint(backbone_path, peer.backbone.state_dict(), "1")
    save_institution_checkpoint(institution_path, institution)
    expected = training_fingerprint(
        {"backbone": peer.backbone.state_dict(), OWNER: institution_state(institution)}
    ).digest

    code = (
        "import sys\n"
        "from coordinator.engine.fingerprint import (\n"
        "    backbone_checkpoint_state, institution_checkpoint_state, training_fingerprint)\n"
        "parts = {'backbone': backbone_checkpoint_state(sys.argv[1]), 'inst-1': institution_checkpoint_state(sys.argv[2])}\n"
        "print(training_fingerprint(parts).digest)\n"
    )
    digests = []
    for hash_seed in ("1", "2"):  # dict and set ordering must not leak into the digest
        result = subprocess.run(
            [sys.executable, "-c", code, str(backbone_path), str(institution_path)],
            check=True,
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            env={**os.environ, "PYTHONHASHSEED": hash_seed},
        )
        digests.append(result.stdout.strip())
    assert digests == [expected, expected]


def first_parameter(module: torch.nn.Module) -> torch.Tensor:
    return next(module.parameters())


def nudge(tensor: torch.Tensor) -> None:
    with torch.no_grad():
        tensor.view(-1)[0] += 1e-3


CHANGES = {
    "backbone weight": ("peer", lambda inst, peer: nudge(first_parameter(peer.backbone))),
    "backbone optimizer moment": (
        "peer",
        lambda inst, peer: nudge(peer.optimizer.state[first_parameter(peer.backbone)]["exp_avg"]),
    ),
    "head weight": (OWNER, lambda inst, peer: nudge(first_parameter(inst.head))),
    "tail weight": (OWNER, lambda inst, peer: nudge(first_parameter(inst.tail))),
    "head optimizer moment": (
        OWNER,
        lambda inst, peer: nudge(inst.head_optimizer.state[first_parameter(inst.head)]["exp_avg_sq"]),
    ),
    "tail optimizer step count": (
        OWNER,
        lambda inst, peer: inst.tail_optimizer.state[first_parameter(inst.tail)]["step"].add_(1),
    ),
    "head optimizer learning rate": (OWNER, lambda inst, peer: set_learning_rate(inst.head_optimizer, 2e-3)),
    "parameter order in a group": (OWNER, lambda inst, peer: inst.tail_optimizer.param_groups[0]["params"].reverse()),
}


@pytest.mark.parametrize("change", CHANGES)
def test_each_change_alters_only_its_own_part(change):
    institution, peer = trained()
    before = training_fingerprint(parts(institution, peer))

    part, apply = CHANGES[change]
    apply(institution, peer)
    after = training_fingerprint(parts(institution, peer))

    assert after.digest != before.digest
    assert before.differing_parts(after) == [part]


def test_mapping_order_is_ignored_and_sequence_order_is_not():
    assert fingerprint({"a": 1, "b": 2}) == fingerprint({"b": 2, "a": 1})
    assert fingerprint([1, 2]) != fingerprint([2, 1])


def test_tensor_name_shape_dtype_and_values_all_count():
    zeros = torch.zeros(2, 3)
    reference = fingerprint({"w": zeros})
    assert fingerprint({"v": zeros}) != reference
    assert fingerprint({"w": torch.zeros(3, 2)}) != reference  # same bytes, other shape
    assert fingerprint({"w": torch.zeros(2, 3, dtype=torch.int32)}) != reference  # same bytes, other dtype
    assert fingerprint({"w": torch.zeros(2, 3).index_fill_(1, torch.tensor([0]), 1e-7)}) != reference


def test_layout_in_memory_does_not_count():
    tensor = torch.arange(6.0).reshape(2, 3)
    assert fingerprint(tensor.T) == fingerprint(tensor.T.contiguous())
    assert fingerprint(tensor.requires_grad_()) == fingerprint(tensor.detach())


def test_scalars_and_nesting_cannot_collide():
    values = [1, True, 1.0, "1", None, 0.0, -0.0, ["ab"], ["a", "b"], {"a": [1]}, {"a": 1}]
    assert len({fingerprint(value) for value in values}) == len(values)


def test_unsupported_values_are_refused():
    with pytest.raises(TypeError, match="cannot fingerprint set"):
        fingerprint({"params": {1, 2}})


def test_encoding_is_pinned():
    """Changing this digest changes every stored fingerprint; bump SCHEME when that is intended."""
    state = {"w": torch.arange(3, dtype=torch.float32), "lr": 1e-3, "params": [0, 1], "fused": None}
    assert fingerprint(state) == "89c6844e9dbbe4bb7c58b1a39c272672f79d84c81799f7a21caff061f9a8ea5d"
