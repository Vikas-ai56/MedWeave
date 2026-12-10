"""Start a node: a gRPC server that requires a device certificate issued by the inference authority.

Every waiting request holds one server thread, so the thread pool is sized to the scheduler's running plus
queued requests, and calls beyond that are refused at once with `RESOURCE_EXHAUSTED`.

The server ends mutual TLS itself, so the identity it reads is the one the handshake proved; it trusts no
header set by anything in front of it. Only certificates signed by the inference authority are accepted.
"""

from concurrent import futures
from dataclasses import dataclass
from pathlib import Path

import grpc

from serving.node.backends import Placement
from serving.node.catalog import Catalog
from serving.node.scheduler import Policy, Scheduler
from serving.node.service import InferenceService
from serving.wire import inference_pb2_grpc as rpc

MAX_MESSAGE_BYTES = 8 * 1024 * 1024
SPARE_THREADS = 4


@dataclass(frozen=True)
class Tls:
    authority: Path
    certificate: Path
    key: Path


def start(
    node_name: str,
    catalog: Catalog,
    placement: Placement,
    address: str,
    tls: Tls,
    scheduler: Scheduler | None = None,
) -> tuple[grpc.Server, int]:
    scheduler = scheduler or Scheduler(Policy(), weight=catalog.weight)
    threads = scheduler.policy.capacity + scheduler.policy.max_queue + SPARE_THREADS
    server = grpc.server(
        futures.ThreadPoolExecutor(max_workers=threads, thread_name_prefix=f"node-{node_name}"),
        options=[("grpc.max_receive_message_length", MAX_MESSAGE_BYTES), ("grpc.so_reuseport", 0)],
        maximum_concurrent_rpcs=threads,
    )
    rpc.add_InferenceServicer_to_server(InferenceService(node_name, catalog, placement, scheduler), server)
    credentials = grpc.ssl_server_credentials(
        [(tls.key.read_bytes(), tls.certificate.read_bytes())],
        root_certificates=tls.authority.read_bytes(),
        require_client_auth=True,
    )
    port = server.add_secure_port(address, credentials)
    if port == 0:
        raise OSError(f"node {node_name} could not listen on {address}")
    server.start()
    return server, port
