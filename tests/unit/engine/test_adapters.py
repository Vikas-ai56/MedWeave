"""Model adapters (T5.4): two presets selected by the manifest's adapter id and version, v1 by default."""

from dataclasses import replace

import pytest

from coordinator.engine.adapters import (
    ADAPTERS,
    DEFAULT_ADAPTER,
    PATH_CNN_V1,
    PATH_CNN_V2,
    AdapterError,
    adapter_of,
    resolve,
)
from coordinator.engine.handlers import Site, load_institution
from coordinator.engine.manifest import TensorSpec, tensor_specs
from coordinator.engine.randomness import BATCH_V2
from coordinator.engine.turn import MODEL_CONFIG, RunSettings
from coordinator.session.driver import session_manifest
from coordinator.transport.server import StepSchema
from split_learning.backbone import build_backbone
from split_learning.checkpoint import save_institution_checkpoint
from split_learning.errors import CheckpointError
from split_learning.institution import Institution

HOSPITALS = ("inst-1", "inst-2", "inst-3", "inst-4")
SETTINGS = RunSettings("adamw", 1e-4, 0, 4, True, 0.2, 0.15, 0, randomness=BATCH_V2)


def convs(state: dict) -> list[str]:
    return [name for name, tensor in state.items() if tensor.dim() == 4]


def test_v1_stays_the_default_with_the_manifest_identity_it_had():
    """Before T5.4 the session manifest named v1 literally and took its schema from MODEL_CONFIG."""
    before = replace(
        session_manifest("run-1", HOSPITALS, SETTINGS),
        adapter="path_cnn_v1-group", adapter_version="1",
        shared_tensors=tensor_specs(build_backbone(MODEL_CONFIG).state_dict()),
        head_boundary=TensorSpec("head_output", MODEL_CONFIG.head_output_shape, "torch.float32"),
        backbone_boundary=TensorSpec("backbone_output", MODEL_CONFIG.backbone_output_shape, "torch.float32"),
    )  # fmt: skip
    assert DEFAULT_ADAPTER is PATH_CNN_V1 and PATH_CNN_V1.config == MODEL_CONFIG  # the Flower baseline's model
    assert session_manifest("run-1", HOSPITALS, SETTINGS).manifest_id == before.manifest_id


def test_each_preset_is_resolved_from_the_adapter_id_and_version_its_manifest_pins():
    for adapter in (PATH_CNN_V1, PATH_CNN_V2):
        manifest = session_manifest("run-1", HOSPITALS, SETTINGS, adapter=adapter)
        assert (manifest.adapter, manifest.adapter_version) == adapter.key
        assert adapter_of(manifest) == adapter and resolve(*adapter.key) is adapter
    v1, v2 = (session_manifest("run-1", HOSPITALS, SETTINGS, adapter=a) for a in (PATH_CNN_V1, PATH_CNN_V2))
    assert v1.manifest_id != v2.manifest_id and set(ADAPTERS) == {PATH_CNN_V1.key, PATH_CNN_V2.key}


def test_v2_builds_the_extra_conv_layers_behind_the_same_cut_shapes():
    v1, v2 = PATH_CNN_V1.config, PATH_CNN_V2.config
    assert (len(convs(build_backbone(v1).state_dict())), len(convs(build_backbone(v2).state_dict()))) == (2, 4)
    assert (len(convs(Institution("x", v1).head.state_dict())), len(convs(Institution("x", v2).head.state_dict()))) == (1, 2)
    assert (v1.head_output_shape, v1.backbone_output_shape) == (v2.head_output_shape, v2.backbone_output_shape)
    same_cut = [StepSchema.from_manifest(session_manifest("run-1", HOSPITALS, SETTINGS, adapter=a)) for a in (PATH_CNN_V1, PATH_CNN_V2)]
    assert same_cut[0] == same_cut[1]  # the transport boundaries cannot tell the presets apart
    assert PATH_CNN_V1.shared_tensors != PATH_CNN_V2.shared_tensors  # the shared-tensor schema can


@pytest.mark.parametrize(
    "change, message",
    [
        ({"adapter": "path_cnn_v2-group"}, "tensor schema is not that preset's"),  # a v1 run labelled v2
        ({"adapter_version": "2"}, "no adapter"),
        ({"adapter": "resnet-group"}, "no adapter"),
    ],
    ids=["v1-schema-labelled-v2", "unknown-version", "unknown-adapter"],
)
def test_a_manifest_that_does_not_describe_its_preset_is_refused(change, message):
    with pytest.raises(AdapterError, match=message):
        adapter_of(replace(session_manifest("run-1", HOSPITALS, SETTINGS), **change))


def test_a_v2_label_with_v1_boundaries_or_tensors_is_refused():
    v2 = session_manifest("run-1", HOSPITALS, SETTINGS, adapter=PATH_CNN_V2)
    with pytest.raises(AdapterError):
        adapter_of(replace(v2, shared_tensors=PATH_CNN_V1.shared_tensors))
    with pytest.raises(AdapterError):
        adapter_of(replace(v2, head_boundary=TensorSpec("head_output", (64, 7, 7), "torch.float32")))


def test_a_private_checkpoint_of_one_preset_does_not_load_into_the_other(tmp_path, provisioned_data_dir):
    site = Site("inst-1", tmp_path / "site", provisioned_data_dir)
    site.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    save_institution_checkpoint(site.checkpoint, Institution("inst-1", PATH_CNN_V1.config, SETTINGS.optimizer_at(1e-3)))
    assert load_institution(site, SETTINGS, 1e-3, PATH_CNN_V1.config) is not None
    with pytest.raises(CheckpointError, match="does not match the configured architecture"):
        load_institution(site, SETTINGS, 1e-3, PATH_CNN_V2.config)


def test_the_model_seed_of_the_manifest_seeds_the_preset():
    manifest = session_manifest("run-1", HOSPITALS, SETTINGS, model_seed=7, adapter=PATH_CNN_V2)
    assert adapter_of(manifest).config == replace(PATH_CNN_V2.config, seed=7)
