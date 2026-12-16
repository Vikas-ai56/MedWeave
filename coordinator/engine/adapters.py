"""Model adapters: the presets a run can train, named by id and version in its manifest (T5.4).

A run manifest pins `adapter` and `adapter_version`. Every party resolves the model from those two
fields with `adapter_of(manifest)`, never from a module default:

- the coordinator, for the manifest's shared-tensor schema and boundaries, and the genesis Backbone;
- each hospital, for its private Head and Tail, checkpoint loading, the provider's Backbone and the
  split-step schema of both transport boundaries.

`adapter_of` also checks that the manifest's pinned shared tensors and boundaries are exactly the
preset's. A run labelled v2 that carries v1's Backbone schema is refused, so a different manifest id is
never the only evidence of a preset.

Presets (group norm, as the session and Flower paths use):

- `path_cnn_v1-group` version 1: `path_cnn_v1_config`, the default (the T4.2–T5.3 sessions and the
  Flower baseline's `MODEL_CONFIG`);
- `path_cnn_v2-group` version 1: `path_cnn_v2_config`, two conv units per stage. It has the same cut
  shapes as v1 but a different, checkpoint-incompatible Backbone and private layers.
"""

from dataclasses import dataclass, replace

from coordinator.engine.manifest import RunManifest, TensorSpec, tensor_specs
from split_learning.backbone import build_backbone
from split_learning.config import SplitModelConfig
from split_learning.path_cnn import path_cnn_v1_config, path_cnn_v2_config


class AdapterError(ValueError):
    """A run names a preset this code does not have, or its manifest does not describe that preset."""


@dataclass(frozen=True)
class ModelAdapter:
    adapter_id: str
    version: str
    config: SplitModelConfig

    @property
    def key(self) -> tuple[str, str]:
        return (self.adapter_id, self.version)

    @property
    def shared_tensors(self) -> tuple[TensorSpec, ...]:
        return tensor_specs(build_backbone(self.config).state_dict())

    @property
    def head_boundary(self) -> TensorSpec:
        return TensorSpec("head_output", self.config.head_output_shape, "torch.float32")

    @property
    def backbone_boundary(self) -> TensorSpec:
        return TensorSpec("backbone_output", self.config.backbone_output_shape, "torch.float32")


PATH_CNN_V1 = ModelAdapter("path_cnn_v1-group", "1", path_cnn_v1_config(norm="group"))
PATH_CNN_V2 = ModelAdapter("path_cnn_v2-group", "1", path_cnn_v2_config(norm="group"))
ADAPTERS = {adapter.key: adapter for adapter in (PATH_CNN_V1, PATH_CNN_V2)}
DEFAULT_ADAPTER = PATH_CNN_V1


def resolve(adapter_id: str, version: str) -> ModelAdapter:
    try:
        return ADAPTERS[(adapter_id, version)]
    except KeyError:
        raise AdapterError(f"no adapter {adapter_id!r} version {version!r}; known: {sorted(ADAPTERS)}") from None


def adapter_of(manifest: RunManifest) -> ModelAdapter:
    """The preset `manifest` pins, seeded with its model seed, after checking the manifest describes it."""
    adapter = resolve(manifest.adapter, manifest.adapter_version)
    seeded = replace(adapter, config=replace(adapter.config, seed=manifest.model_seed))
    expected = (seeded.shared_tensors, seeded.head_boundary, seeded.backbone_boundary)
    if (manifest.shared_tensors, manifest.head_boundary, manifest.backbone_boundary) != expected:
        raise AdapterError(f"run {manifest.run_id} names {adapter.adapter_id} v{adapter.version}, but its tensor schema is not that preset's")
    return seeded
