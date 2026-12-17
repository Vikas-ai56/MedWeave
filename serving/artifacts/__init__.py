"""Running release files: one runner class per file format (ONNX, PyTorch, TensorRT, Torch-TensorRT).

Callers load a part with `load_backbone`, `load_head`, `load_tail` or `load_runner` and use it through
`Runner`; `read_release`, `read_backbone` and `read_plugs` do it from a release folder. The runner classes are not exported here: each lives in its own module and is imported only
when its format is loaded, so a machine needs only the runtimes it serves.
"""

from serving.artifacts.parts import load_backbone, load_head, load_tail
from serving.artifacts.regional import Bucket, RegionalArtifactStore
from serving.artifacts.registry import ArtifactRegistryError, S3ArtifactStore
from serving.artifacts.release_folder import (
    Plugs,
    read_backbone,
    read_plugs,
    read_release,
)
from serving.artifacts.runner import ModelFileError, Runner, load_runner

__all__ = [
    "ArtifactRegistryError",
    "Bucket",
    "ModelFileError",
    "Plugs",
    "RegionalArtifactStore",
    "Runner",
    "S3ArtifactStore",
    "load_backbone",
    "load_head",
    "load_runner",
    "load_tail",
    "read_backbone",
    "read_plugs",
    "read_release",
]
