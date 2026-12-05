"""Fixtures shared by the control and artifact tests: the C2 five-voter etcd cluster and isolated namespaces.

Tests that use them need an etcd 3.6 server binary in MEDWEAVE_ETCD_BIN and skip without it.
"""

import os
import uuid
from itertools import cycle

import grpc
import pytest

from coordinator.control.etcd_store import EtcdControlStore
from coordinator.control.etcdpb import rpc_pb2, rpc_pb2_grpc
from experiments.distributed.etcd_cluster.cluster import five_voter_cluster

ETCD_BIN = os.environ.get("MEDWEAVE_ETCD_BIN")
NEEDS_ETCD = pytest.mark.skipif(not ETCD_BIN, reason="needs MEDWEAVE_ETCD_BIN (an etcd 3.6 server binary)")
ELIGIBLE = ("hospital-a", "hospital-b", "hospital-c", "hospital-d")


@pytest.fixture(scope="module")
def etcd_cluster(tmp_path_factory):
    """One healthy five-voter loopback cluster per test module."""
    with five_voter_cluster([ETCD_BIN], tmp_path_factory.mktemp("etcd5")) as running:
        yield running
    assert running.cleanup["root_removed"] and not running.cleanup["still_running"]


class EtcdBackend:
    """One isolated namespace on the shared cluster; every handle it hands out is closed at teardown."""

    def __init__(self, endpoints: list[str], hospitals=ELIGIBLE) -> None:
        self.namespace = f"contract-{uuid.uuid4().hex}"
        self.hospitals = hospitals
        self._endpoints = cycle(endpoints)
        self._channel = grpc.insecure_channel(endpoints[0])
        self._kv, self._lease = rpc_pb2_grpc.KVStub(self._channel), rpc_pb2_grpc.LeaseStub(self._channel)
        self.stores: list[EtcdControlStore] = []
        self.closed = False

    def connect(self) -> EtcdControlStore:
        store = EtcdControlStore(next(self._endpoints), self.namespace, self.hospitals)
        self.stores.append(store)
        return store

    def expire_leader(self) -> None:
        """Revoke the live leader's lease behind its holder's back, as an expiry would."""
        kvs = self._kv.Range(rpc_pb2.RangeRequest(key=f"/medweave/{self.namespace}/leader".encode()), timeout=5).kvs
        if kvs:
            self._lease.LeaseRevoke(rpc_pb2.LeaseRevokeRequest(ID=kvs[0].lease), timeout=5)

    def expire_window_deadline(self, run_id: str, parent: int) -> None:
        """Revoke the window's deadline lease now, as its expiry would."""
        key = f"/medweave/{self.namespace}/deadlines/{run_id}/{parent:012d}".encode()
        kvs = self._kv.Range(rpc_pb2.RangeRequest(key=key), timeout=5).kvs
        if kvs:
            self._lease.LeaseRevoke(rpc_pb2.LeaseRevokeRequest(ID=kvs[0].lease), timeout=5)

    def revoke_leases(self) -> None:
        """Revoke every lease a key of this namespace is bound to (leader, window deadlines, slots)."""
        prefix = f"/medweave/{self.namespace}/".encode()
        kvs = self._kv.Range(rpc_pb2.RangeRequest(key=prefix, range_end=prefix[:-1] + b"0"), timeout=5).kvs
        for lease in sorted({kv.lease for kv in kvs if kv.lease}):
            self._lease.LeaseRevoke(rpc_pb2.LeaseRevokeRequest(ID=lease), timeout=5)

    def close(self) -> None:
        # Closing a store stops its keepalive but leaves its leases (leader, window deadlines, slot
        # reservations) to expire later. On the module's shared cluster that deletion would land inside
        # a later test and move the cluster-wide revision its snapshot comparisons read, so every lease
        # of the namespace is revoked here, at teardown.
        if self.closed:
            return
        self.closed = True
        try:
            self.revoke_leases()
        except grpc.RpcError:  # a cluster the test left without a quorum: nothing later can read it either
            pass
        for store in self.stores:
            store.close()
        self._channel.close()


@pytest.fixture
def etcd_backend(etcd_cluster):
    backend = EtcdBackend([voter.endpoint for voter in etcd_cluster.voters.values()])
    yield backend
    backend.close()


@pytest.fixture
def etcd_namespace(etcd_cluster):
    """`make(hospitals)`: an isolated namespace on the shared cluster whose leaders must be `hospitals`."""
    made: list[EtcdBackend] = []

    def make(hospitals=ELIGIBLE) -> EtcdBackend:
        made.append(EtcdBackend([voter.endpoint for voter in etcd_cluster.voters.values()], hospitals))
        return made[-1]

    yield make
    for backend in made:
        backend.close()
