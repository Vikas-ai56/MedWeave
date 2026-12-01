"""The shared ControlStore contract against the in-memory backend."""

import pytest
from collection_contract import CollectionContract
from contract import HOSPITALS, ControlStoreContract
from recovery_contract import RecoveryContract
from window_contract import WindowContract

from coordinator.control.memory import MemoryCluster


class TestInMemoryControlStore(ControlStoreContract):
    @pytest.fixture
    def backend(self) -> MemoryCluster:
        return MemoryCluster(frozenset(HOSPITALS))


class TestInMemoryCollections(CollectionContract):
    @pytest.fixture
    def backend(self) -> MemoryCluster:
        return MemoryCluster(frozenset(HOSPITALS))


class TestInMemoryRecoveryReads(RecoveryContract):
    @pytest.fixture
    def backend(self) -> MemoryCluster:
        return MemoryCluster(frozenset(HOSPITALS))


class TestInMemoryWindows(WindowContract):
    @pytest.fixture
    def backend(self) -> MemoryCluster:
        return MemoryCluster(frozenset(HOSPITALS))
