"""Adapters by name. A new model family, or a training pipeline that prepares inputs differently, is one
adapter object and one entry in `ADAPTERS`."""

from serving.importers.adapter import Adapter, ImporterError
from serving.importers.adapters.path_cnn import DISTRIBUTED, EXPERIMENT

ADAPTERS: dict[str, Adapter] = {adapter.name: adapter for adapter in (DISTRIBUTED, EXPERIMENT)}


def find_adapter(name: str) -> Adapter:
    if name not in ADAPTERS:
        raise ImporterError(f"unknown adapter {name!r}; known: {sorted(ADAPTERS)}")
    return ADAPTERS[name]
