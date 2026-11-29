"""The shared ControlStore contract against the in-memory backend."""

import pytest
from contract import HOSPITALS, ControlStoreContract

from coordinator.control.memory import MemoryCluster


class TestInMemoryControlStore(ControlStoreContract):
    @pytest.fixture
    def backend(self) -> MemoryCluster:
        return MemoryCluster(frozenset(HOSPITALS))
