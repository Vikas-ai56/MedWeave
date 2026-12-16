"""One hospital host: its `Hospital`, split-step port and site agent, from its own files only.

    python -m coordinator.agent.site_main --deployment deployment.json --host host.json

The hospital reads its run's manifest, outcomes and authorization records from etcd over mutual TLS
(`etcd/`), keeps private state under `state/`, serves its shared-artifact region from `region/` and reads
the other hospitals' regions through their agents. When ready it writes `ready.json` in its root.
"""

import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path

import torch

from coordinator.agent.audit import FileAudit
from coordinator.agent.client import RemoteRegionStore
from coordinator.agent.deployment import Deployment, Host
from coordinator.agent.service import SiteAgent, serve_agent
from coordinator.artifacts.regions import LocalRegionStore, RegionStore
from coordinator.artifacts.s3 import S3RegionStore
from coordinator.artifacts.store import ArtifactStore
from coordinator.control.etcd_store import EtcdControlStore
from coordinator.control.etcd_tls import EtcdTLS
from coordinator.engine.fingerprint import institution_checkpoint_state
from coordinator.engine.handlers import Site
from coordinator.session.hospital import Hospital
from coordinator.transport.tls import SiteTLS


class Trace:
    """Each hospital observer point as one JSON line in `trace.jsonl`, on this process's `time.monotonic()`."""

    def __init__(self, path: Path, site_id: str) -> None:
        self._file, self._site, self._lock = path.open("a", encoding="utf-8"), site_id, threading.Lock()

    def __call__(self, point: str, assignment, value: object) -> None:
        record = {
            "t": time.monotonic(), "pid": os.getpid(), "site": self._site, "point": point, "contribution": assignment.contribution_id,
            "owner": assignment.owner_id, "provider": assignment.provider_id,
            "value": value if isinstance(value, (int, float, str)) or value is None else repr(value),
        }  # fmt: skip
        with self._lock:
            self._file.write(json.dumps(record) + "\n")
            self._file.flush()


def conv_layout(state: dict) -> list[list]:
    return [[name, list(tensor.shape)] for name, tensor in state.items() if tensor.dim() == 4]


def region_store(host: Host) -> RegionStore:
    """The site's shared-artifact region: its S3 bucket on AWS (boto3 needed there only), else `region/`."""
    if host.region_bucket is None:
        return LocalRegionStore(host.path("region"), host.site)
    import boto3
    from botocore.exceptions import ClientError

    return S3RegionStore(boto3.client("s3", region_name=host.aws_region), host.region_bucket, host.site, ClientError)


def build(deployment: Deployment, host: Host, audit: FileAudit | None = None) -> tuple[SiteAgent, SiteTLS, EtcdControlStore]:
    site = host.site
    tls = SiteTLS.from_dir(host.path("certs"), site)
    store = EtcdControlStore(host.etcd_endpoint, deployment.namespace, deployment.hospitals,
                             tls=EtcdTLS.from_dir(host.path("etcd"), site, host.etcd_server_name))  # fmt: skip
    own_region = region_store(host)
    others = [RemoteRegionStore(h, deployment.agents[h], tls) for h in deployment.hospitals if h != site]
    artifacts = ArtifactStore(deployment.run_id, [own_region, *others], deployment.hospitals)
    hospital = Hospital(
        Site(site, host.path("state"), host.path("data")), tls, deployment.settings(), artifacts, deployment.retry(),
        Trace(host.path("trace.jsonl"), site), manifests=store.run, listen=host.split_step_listen, advertise=host.advertise,
    )  # fmt: skip

    def layout():
        if not hospital.site.checkpoint.exists():
            return None
        state = institution_checkpoint_state(hospital.site.checkpoint)
        return {part: conv_layout(state[part]) for part in ("head", "tail")}

    agent = SiteAgent(hospital, store, own_region, frozenset(deployment.hospitals), layout=layout, audit=audit.opened if audit else None)
    return agent, tls, store


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="One hospital host of a cross-host MedWeave deployment")
    parser.add_argument("--deployment", type=Path, required=True)
    parser.add_argument("--host", type=Path, required=True)
    args = parser.parse_args(argv)
    deployment, host = Deployment.read(args.deployment), Host.read(args.host)
    audit = FileAudit([Path(host.audit_root or host.root)]) if host.audit else None
    torch.set_num_threads(host.threads)
    agent, tls, _ = build(deployment, host, audit)
    server, port = serve_agent(agent, tls, host.agent_listen)
    ready = {"site": host.site, "pid": os.getpid(), "agent_port": port, "split_step": agent.hospital.address,
             "deployment_digest": deployment.digest}  # fmt: skip
    partial = host.path("ready.json.partial")
    partial.write_text(json.dumps(ready))
    partial.replace(host.path("ready.json"))
    server.wait_for_termination()  # serve until the host stops this process
    return 0


if __name__ == "__main__":
    sys.exit(main())
