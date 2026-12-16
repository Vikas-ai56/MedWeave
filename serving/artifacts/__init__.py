"""Running release files: one runner class per file format (ONNX, PyTorch, TensorRT, Torch-TensorRT).

Callers load a part with `load_backbone`, `load_head`, `load_tail` or `load_runner` and use it through
`Runner`. The runner classes are not exported here: each lives in its own module and is imported only
when its format is loaded, so a machine needs only the runtimes it serves.
"""

from serving.artifacts.parts import load_backbone, load_head, load_tail
from serving.artifacts.runner import ModelFileError, Runner, load_runner

__all__ = ["ModelFileError", "Runner", "load_backbone", "load_head", "load_runner", "load_tail"]
