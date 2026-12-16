"""A real two-hospital PathCNN release (ONNX, seeded and untrained) on disk, and the unsplit PyTorch model
it was made from, so live tests can compare what travels through the node with the direct answer."""

from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from serving.contract import Criticality, FileFormat, ReleaseManifest
from serving.importers import find_adapter, import_backbone, import_plugs
from serving.importers.adapters.path_cnn import CONFIG, DISTRIBUTED
from serving.release import assemble
from split_learning.backbone import build_backbone
from split_learning.checkpoint import save_backbone_checkpoint
from split_learning.head import build_head
from split_learning.tail import build_tail

SITES = ("inst-1", "inst-2")
MAX_BATCH = 8


@dataclass(frozen=True)
class LiveRelease:
    folder: Path
    manifest: ReleaseManifest
    images: np.ndarray
    direct: dict[str, nn.Module]

    def direct_probabilities(self, site_id: str, image: np.ndarray) -> np.ndarray:
        head, backbone, tail = (self.direct[f"{site_id}/head"], self.direct["backbone"], self.direct[f"{site_id}/tail"])
        with torch.inference_mode():
            return tail(backbone(head(torch.from_numpy(image)))).numpy()


@pytest.fixture(scope="session")
def live_release(tmp_path_factory) -> LiveRelease:
    root = tmp_path_factory.mktemp("live-release")
    generator = np.random.default_rng(0)
    images = generator.integers(0, 256, (16, 28, 28, 3), dtype=np.uint8)
    data = root / "pathmnist.npz"
    with data.open("wb") as stream:
        np.savez(stream, test_images=images, test_labels=(np.arange(16) % 9).reshape(-1, 1).astype(np.uint8))
    adapter = find_adapter("path_cnn_v1-group")
    release = root / "release"
    torch.manual_seed(0)
    backbone_checkpoint = root / "backbone.pt"
    save_backbone_checkpoint(backbone_checkpoint, build_backbone(CONFIG).state_dict(), "v0")
    import_backbone(
        adapter,
        file_format=FileFormat.ONNX,
        model_name="pathmnist",
        checkpoint=backbone_checkpoint,
        release=release,
        max_batch=MAX_BATCH,
    )
    direct: dict[str, nn.Module] = {"backbone": DISTRIBUTED.load_backbone(backbone_checkpoint)}
    for seed, site in enumerate(SITES, start=1):
        torch.manual_seed(seed)
        checkpoint = root / f"{site}.pt"
        torch.save({"head": build_head(CONFIG).state_dict(), "tail": build_tail(CONFIG).state_dict()}, checkpoint)
        report = import_plugs(
            adapter,
            file_format=FileFormat.ONNX,
            site_id=site,
            checkpoint=checkpoint,
            backbone_checkpoint=backbone_checkpoint,
            data=data,
            release=release,
            training_accuracy=0.0,
        )
        assert report.passed
        direct[f"{site}/head"] = DISTRIBUTED.load_heads(checkpoint)[0].module
        direct[f"{site}/tail"] = DISTRIBUTED.load_tails(checkpoint)[0].module
    manifest = assemble(release, Criticality.ROUTINE, datetime(2026, 12, 7, tzinfo=UTC))
    (release / "release.json").write_text(manifest.model_dump_json(indent=2) + "\n")
    return LiveRelease(release, manifest, images, direct)


import socket
import threading
import time
from collections.abc import Callable, Iterator

import uvicorn

from serving.client import Credentials, InferenceClient
from serving.contract import (
    RequestClass,
    ServedModel,
    ServedRelease,
    ServingManifest,
    SiteRule,
)
from serving.node import (
    Catalog,
    Health,
    HttpBackend,
    Peers,
    PeerSpec,
    Policy,
    Scheduler,
    Tls,
    Unavailable,
    start,
)
from serving.pki import create_authority, issue_device, issue_node, issue_peer
from serving.wire import inference_pb2 as pb
from serving.worker import create_app

STRANGER = "inst-3"


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


class RunningWorker:
    def __init__(self, release_folder: Path) -> None:
        self.port = free_port()
        config = uvicorn.Config(create_app(release_folder), host="127.0.0.1", port=self.port, log_level="error")
        self.server = uvicorn.Server(config)
        self.thread = threading.Thread(target=self.server.run, daemon=True)
        self.thread.start()
        deadline = time.monotonic() + 10
        while not self.server.started:
            assert time.monotonic() < deadline, "worker did not start"
            time.sleep(0.02)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def stop(self) -> None:
        self.server.should_exit = True
        self.thread.join(timeout=10)


class Recorder:
    """A placement that records what the node sends to its worker and what comes back, and can be slowed or broken."""

    def __init__(self, urls: Callable[[], list[str]] | None = None) -> None:
        self.requests: list[pb.ForwardRequest] = []
        self.replies: list[pb.ForwardReply] = []
        self.delay = 0.0
        self.broken = False
        self.urls = urls
        self.cache: dict[str, HttpBackend] = {}

    def backends(self, release: ServedRelease):
        url = str(release.worker_url).rstrip("/")
        backend = self.cache.setdefault(url, HttpBackend(url))
        recorder = self

        class Wrapped:
            name = url

            def forward(self, request, timeout):
                recorder.requests.append(request)
                if recorder.delay:
                    time.sleep(min(recorder.delay, timeout))
                    if recorder.delay > timeout:
                        raise Unavailable("worker did not answer in time")
                if recorder.broken:
                    raise Unavailable("broken on purpose")
                reply = backend.forward(request, timeout)
                recorder.replies.append(reply)
                return reply

        return [Wrapped()]


@dataclass
class Member:
    """One node of a mesh: where it listens, what it sends its workers, its scheduler and its view of neighbours."""

    name: str
    address: str
    recorder: Recorder
    scheduler: Scheduler
    peers: Peers
    health: Health
    server: object


@dataclass
class Stack:
    release: LiveRelease
    authority: Path
    worker: RunningWorker
    catalog: Catalog
    servers: list = field(default_factory=list)
    clients: list = field(default_factory=list)
    schedulers: dict = field(default_factory=dict)
    peer_sets: list = field(default_factory=list)

    def mesh(
        self,
        links: dict[str, list[str]],
        policies: dict[str, Policy] | None = None,
        interval: float = 0.05,
        margin: float = 0.02,
        cooldown: float = 3.0,
        foreign_limit: int | None = None,
    ) -> dict[str, Member]:
        """Start the named nodes, each treating the nodes listed for it in `links` as its neighbours."""
        ports = {name: free_port() for name in links}
        members: dict[str, Member] = {}
        for name, neighbours in links.items():
            certificate, key = issue_node(self.authority, name, ["127.0.0.1", "localhost"])
            peer_certificate, peer_key = issue_peer(self.authority, name)
            tls = Tls(self.authority / "ca.crt", certificate, key)
            peers = Peers(
                [PeerSpec(other, f"127.0.0.1:{ports[other]}") for other in neighbours],
                Tls(self.authority / "ca.crt", peer_certificate, peer_key),
                interval=interval,
                margin=margin,
            )
            scheduler = Scheduler((policies or {}).get(name, Policy()), weight=self.catalog.weight)
            health = Health(cooldown=cooldown)
            recorder = Recorder()
            server, _ = start(
                name, self.catalog, recorder, f"127.0.0.1:{ports[name]}", tls, scheduler, peers, health, foreign_limit
            )
            self.servers.append(server)
            self.peer_sets.append(peers)
            members[name] = Member(name, f"127.0.0.1:{ports[name]}", recorder, scheduler, peers, health, server)
        deadline = time.monotonic() + 5
        while any(len(member.peers.seen) < len(member.peers.specs) for member in members.values()):
            assert time.monotonic() < deadline, "neighbours never reported"
            time.sleep(0.01)
        return members

    def node(
        self, name: str, policy: Policy | None = None, address: str = "127.0.0.1:0"
    ) -> tuple[str, Recorder, object]:
        recorder = Recorder()
        certificate, key = issue_node(self.authority, name, ["127.0.0.1", "localhost"])
        scheduler = Scheduler(policy or Policy(), weight=self.catalog.weight)
        tls = Tls(self.authority / "ca.crt", certificate, key)
        server, port = start(name, self.catalog, recorder, address, tls, scheduler)
        self.schedulers[name] = scheduler
        self.servers.append(server)
        return f"127.0.0.1:{port}", recorder, server

    def credentials(self, site: str, device: str = "pc-1") -> Credentials:
        folder = self.authority / "devices" / site
        if not (folder / f"{device}.crt").exists():
            issue_device(self.authority, site, device)
        return Credentials(self.authority / "ca.crt", folder / f"{device}.crt", folder / f"{device}.key")

    def client(self, site: str, nodes: list[str]) -> InferenceClient:
        client = InferenceClient(
            release_folder=self.release.folder,
            site_id=site,
            head="tile",
            tail="tissue-class",
            nodes=nodes,
            credentials=self.credentials(site),
        )
        self.clients.append(client)
        return client


@pytest.fixture
def stack(live_release, tmp_path_factory) -> Iterator[Stack]:
    authority = tmp_path_factory.mktemp("authority")
    create_authority(authority)
    worker = RunningWorker(live_release.folder)
    served = ServedRelease(
        release_id=live_release.manifest.release_id,
        contract=live_release.manifest.contract,
        site_ids=SITES,
        worker_url=worker.url,
    )
    manifest = ServingManifest(
        version=1,
        models=(ServedModel(model_name="pathmnist", criticality=Criticality.CRITICAL, latest=served),),
        sites=(SiteRule(site_id="inst-1", ceiling=RequestClass.URGENT), SiteRule(site_id="inst-2")),
    )
    running = Stack(live_release, authority, worker, Catalog(manifest))
    yield running
    for client in running.clients:
        client.close()
    for peers in running.peer_sets:
        peers.close()
    for server in running.servers:
        server.stop(grace=0)
    worker.stop()
