"""Route 1: stubs generated from etcd's protos (see `protos.py`) over the pinned grpcio runtime.

Keepalive and watch use one long-lived bidirectional stream each, as a production client would.
"""

import importlib
import queue
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import grpc

from experiments.distributed.etcd_probe.routes import (
    KV,
    Event,
    LeaderKey,
    Read,
    Txn,
    WatchMessage,
    prefix_end,
)

RPC_TIMEOUT = 5.0


def load_stubs(stubs_dir: Path) -> SimpleNamespace:
    if str(stubs_dir) not in sys.path:
        sys.path.insert(0, str(stubs_dir))
    election = "etcd.server.etcdserver.api.v3election.v3electionpb"
    return SimpleNamespace(
        kv=importlib.import_module("etcd.api.mvccpb.kv_pb2"),
        rpc=importlib.import_module("etcd.api.etcdserverpb.rpc_pb2"),
        rpc_grpc=importlib.import_module("etcd.api.etcdserverpb.rpc_pb2_grpc"),
        election=importlib.import_module(f"{election}.v3election_pb2"),
        election_grpc=importlib.import_module(f"{election}.v3election_pb2_grpc"),
    )


def _kv(message) -> KV:
    return KV(bytes(message.key), bytes(message.value), message.create_revision, message.mod_revision, message.lease)


class _RequestStream:
    """A request iterator the caller feeds; ends when closed."""

    _END = object()

    def __init__(self) -> None:
        self._queue: queue.Queue = queue.Queue()

    def send(self, request) -> None:
        self._queue.put(request)

    def close(self) -> None:
        self._queue.put(self._END)

    def __iter__(self):
        while (request := self._queue.get()) is not self._END:
            yield request


class StreamKeeper:
    """One LeaseKeepAlive stream: a request every `interval` seconds, each response's TTL recorded."""

    def __init__(self, stubs: SimpleNamespace, lease_stub, lease: int, interval: float) -> None:
        self.ttls: list[int] = []
        self._requests = _RequestStream()
        self._responses = lease_stub.LeaseKeepAlive(iter(self._requests))
        self._stop = threading.Event()
        self._request = stubs.rpc.LeaseKeepAliveRequest(ID=lease)
        self._interval = interval
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._writer = threading.Thread(target=self._write, daemon=True)
        self._reader.start()
        self._writer.start()

    def _write(self) -> None:
        while not self._stop.is_set():
            self._requests.send(self._request)
            self._stop.wait(self._interval)
        self._requests.close()

    def _read(self) -> None:
        for response in self._responses:
            self.ttls.append(response.TTL)

    def stop(self) -> list[int]:
        self._stop.set()
        self._writer.join()
        self._reader.join(timeout=RPC_TIMEOUT)
        return self.ttls


class StreamWatch:
    """One Watch stream; responses are queued by a reader thread. `close` cancels the call."""

    def __init__(self, stubs: SimpleNamespace, watch_stub, prefix: bytes, start_revision: int) -> None:
        create = stubs.rpc.WatchCreateRequest(key=prefix, range_end=prefix_end(prefix), start_revision=start_revision)
        self._requests = _RequestStream()
        self._requests.send(stubs.rpc.WatchRequest(create_request=create))
        self._call = watch_stub.Watch(iter(self._requests))
        self._messages: queue.Queue = queue.Queue()
        self._put_event = stubs.kv.Event.PUT
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        try:
            for response in self._call:
                events = tuple(
                    Event("PUT" if e.type == self._put_event else "DELETE", bytes(e.kv.key), bytes(e.kv.value), e.kv.mod_revision)
                    for e in response.events
                )
                message = WatchMessage(response.header.revision, response.created, response.canceled, response.compact_revision, events)
                self._messages.put(message)
        except grpc.RpcError as error:
            self._messages.put(error)

    def next(self, timeout: float) -> WatchMessage:
        message = self._messages.get(timeout=timeout)
        if isinstance(message, grpc.RpcError):
            raise message
        return message

    def close(self) -> None:
        self._call.cancel()
        self._requests.close()


class GrpcRoute:
    name = "grpc"

    def __init__(self, endpoint: str, stubs: SimpleNamespace) -> None:
        self.stubs = stubs
        self._channel = grpc.insecure_channel(endpoint)
        self._kv = stubs.rpc_grpc.KVStub(self._channel)
        self._lease = stubs.rpc_grpc.LeaseStub(self._channel)
        self._watch = stubs.rpc_grpc.WatchStub(self._channel)
        self._election = stubs.election_grpc.ElectionStub(self._channel)

    def grant(self, ttl: int) -> tuple[int, int]:
        response = self._lease.LeaseGrant(self.stubs.rpc.LeaseGrantRequest(TTL=ttl), timeout=RPC_TIMEOUT)
        return response.ID, response.TTL

    def keepalive_once(self, lease: int) -> int:
        responses = self._lease.LeaseKeepAlive(iter([self.stubs.rpc.LeaseKeepAliveRequest(ID=lease)]), timeout=RPC_TIMEOUT)
        return next(iter(responses)).TTL

    def start_keepalive(self, lease: int, interval: float) -> StreamKeeper:
        return StreamKeeper(self.stubs, self._lease, lease, interval)

    def time_to_live(self, lease: int) -> tuple[int, int]:
        response = self._lease.LeaseTimeToLive(self.stubs.rpc.LeaseTimeToLiveRequest(ID=lease), timeout=RPC_TIMEOUT)
        return response.TTL, response.grantedTTL

    def revoke(self, lease: int) -> None:
        self._lease.LeaseRevoke(self.stubs.rpc.LeaseRevokeRequest(ID=lease), timeout=RPC_TIMEOUT)

    def get(self, key: bytes) -> Read:
        response = self._kv.Range(self.stubs.rpc.RangeRequest(key=key, serializable=False), timeout=RPC_TIMEOUT)
        return Read(_kv(response.kvs[0]) if response.kvs else None, response.header.revision)

    def put(self, key: bytes, value: bytes) -> int:
        return self._kv.Put(self.stubs.rpc.PutRequest(key=key, value=value), timeout=RPC_TIMEOUT).header.revision

    def _txn(self, compare, success) -> Txn:
        response = self._kv.Txn(self.stubs.rpc.TxnRequest(compare=[compare], success=[success]), timeout=RPC_TIMEOUT)
        return Txn(response.succeeded, response.header.revision)

    def _created_at(self, key: bytes, revision: int):
        rpc = self.stubs.rpc
        return rpc.Compare(result=rpc.Compare.EQUAL, target=rpc.Compare.CREATE, key=key, create_revision=revision)

    def create_if_absent(self, key: bytes, value: bytes, lease: int) -> Txn:
        put = self.stubs.rpc.RequestOp(request_put=self.stubs.rpc.PutRequest(key=key, value=value, lease=lease))
        return self._txn(self._created_at(key, 0), put)

    def fenced_put(self, fence_key: bytes, fence_rev: int, key: bytes, value: bytes) -> Txn:
        put = self.stubs.rpc.RequestOp(request_put=self.stubs.rpc.PutRequest(key=key, value=value))
        return self._txn(self._created_at(fence_key, fence_rev), put)

    def campaign(self, name: bytes, lease: int, value: bytes, timeout: float) -> LeaderKey:
        request = self.stubs.election.CampaignRequest(name=name, lease=lease, value=value)
        leader = self._election.Campaign(request, timeout=timeout).leader
        return LeaderKey(bytes(leader.name), bytes(leader.key), leader.rev, leader.lease)

    def leader(self, name: bytes) -> KV | None:
        try:
            response = self._election.Leader(self.stubs.election.LeaderRequest(name=name), timeout=RPC_TIMEOUT)
        except grpc.RpcError as error:
            if "no leader" in (error.details() or ""):
                return None
            raise
        return _kv(response.kv)

    def compact(self, revision: int) -> None:
        self._kv.Compact(self.stubs.rpc.CompactionRequest(revision=revision, physical=True), timeout=RPC_TIMEOUT)

    def watch(self, prefix: bytes, start_revision: int) -> StreamWatch:
        return StreamWatch(self.stubs, self._watch, prefix, start_revision)

    def close(self) -> None:
        self._channel.close()
