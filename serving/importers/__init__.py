"""Training checkpoints → release files: one pipeline for every model, one adapter per model family.

The only serving code that imports torch or training packages. Design:
docs/inference/02-artifacts-and-importer.md.
"""

from serving.importers.adapter import Adapter, ImporterError, TorchHead, TorchTail
from serving.importers.adapters import ADAPTERS, find_adapter
from serving.importers.pipeline import import_backbone, import_plugs

__all__ = [
    "ADAPTERS",
    "Adapter",
    "ImporterError",
    "TorchHead",
    "TorchTail",
    "find_adapter",
    "import_backbone",
    "import_plugs",
]
