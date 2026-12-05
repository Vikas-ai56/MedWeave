"""Adapters by name. A new model family is one module in this folder and one entry in `ADAPTERS`."""

from serving.importers.adapter import Adapter, ImporterError
from serving.importers.adapters.path_cnn import PathCnnAdapter

ADAPTERS: dict[str, Adapter] = {adapter.name: adapter for adapter in (PathCnnAdapter(),)}


def find_adapter(name: str) -> Adapter:
    if name not in ADAPTERS:
        raise ImporterError(f"unknown adapter {name!r}; known: {sorted(ADAPTERS)}")
    return ADAPTERS[name]
