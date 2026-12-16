"""Start a node: a gRPC server that requires a device certificate issued by the inference authority.

Every waiting request holds one server thread, so the thread pool is sized to the scheduler's running plus
queued requests, and calls beyond that are refused at once with `RESOURCE_EXHAUSTED`.

The server ends mutual TLS itself, so the identity it reads is the one the handshake proved; it trusts no
header set by anything in front of it. Only certificates signed by the inference authority are accepted.
"""

from concurrent import futures

import grpc

from serving.node.backends import Placement
from serving.node.catalog import MAX_MESSAGE_BYTES, Catalog
from serving.node.deny import DenyList
from serving.node.health import Health
from serving.node.peering import Peers
from serving.node.scheduler import Policy, Scheduler
from serving.node.service import InferenceService, PeeringService
from serving.node.tls import Tls
from serving.wire import inference_pb2_grpc as rpc

SPARE_THREADS = 4


def start(
    node_name: str,
    catalog: Catalog,
    placement: Placement,
    address: str,
    tls: Tls,
    scheduler: Scheduler | None = None,
    peers: Peers | None = None,
    health: Health | None = None,
    foreign_limit: int | None = None,
    deny_list: DenyList | None = None,
) -> tuple[grpc.Server, int]:
    scheduler = scheduler or Scheduler(Policy(), weight=catalog.weight)
    threads = scheduler.policy.capacity + scheduler.policy.max_queue + SPARE_THREADS
    if peers is not None:
        threads += 2 * peers.max_in_flight  # forwards out and relays in each hold a thread outside the scheduler
    server = grpc.server(
        futures.ThreadPoolExecutor(max_workers=threads, thread_name_prefix=f"node-{node_name}"),
        options=[("grpc.max_receive_message_length", MAX_MESSAGE_BYTES), ("grpc.so_reuseport", 0)],
        maximum_concurrent_rpcs=threads,
    )
    inference = InferenceService(node_name, catalog, placement, scheduler, peers, health, foreign_limit, deny_list)
    rpc.add_InferenceServicer_to_server(inference, server)
    if peers is not None:
        rpc.add_PeeringServicer_to_server(PeeringService(inference, peers.names), server)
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
