"""Steps one AWS host runs for the operator, each started through SSM.

    python -m experiments.distributed.aws_run.host calibrate --deployment D --host H --out cal.jsonl --every 15 --stop FILE
    python -m experiments.distributed.aws_run.host collect   --deployment D --host H --out evidence.json
    python -m experiments.distributed.aws_run.host reference --deployment D --host H --plan plan.json --out ref.json
    python -m experiments.distributed.aws_run.host evaluate  --deployment D --host H --plan plan.json --eval-data DIR --out eval.json

`calibrate` and `collect` run on the leader's host with its own credentials (read-only agent calls any
hospital may make). `reference` and `evaluate` run on each hospital's host: they read that hospital's own
shard and private checkpoints, which never leave it, and write only fingerprints, metrics and the
Backbone update of the reference turn.
"""

import argparse
import base64
import io
import json
import sys
import time
from pathlib import Path
from typing import Any

import grpc
import torch

from coordinator.agent.client import AgentRefused, RemoteSite
from coordinator.agent.deployment import Deployment, Host
from coordinator.control.etcd_store import EtcdControlStore
from coordinator.control.etcd_tls import EtcdTLS
from coordinator.control.records import ArtifactManifest
from coordinator.engine.fingerprint import (
    fingerprint,
    institution_checkpoint_state,
    institution_state,
)
from coordinator.engine.handlers import Site, load_institution, owner_batches
from coordinator.engine.manifest import Assignment
from coordinator.session.hospital import SiteLost
from coordinator.session.payload import read_backbone
from institution_data import open_evaluation
from institution_data.batches import evaluation_loader
from privacy import GaussianActivationNoise, derive_seed
from split_learning.checkpoint import load_institution_checkpoint
from split_learning.compute_peer import ComputePeer
from split_learning.institution import Institution
from split_learning.training import evaluate, train_batches


def calibration(remote: RemoteSite, samples: int = 40) -> dict[str, Any]:
    """The host's clock against this one: offset at the fastest round trip's midpoint, bounded by half of it."""
    best = None
    for _ in range(samples):
        sent = time.monotonic()
        remote_time, pid, implementation = remote.clock()
        received = time.monotonic()
        if best is None or received - sent < best[1] - best[0]:
            best = (sent, received, remote_time, pid, implementation)
    sent, received, remote_time, pid, implementation = best
    return {"at": (sent + received) / 2, "offset": remote_time - (sent + received) / 2, "bound": (received - sent) / 2,
            "pid": pid, "clock": implementation}  # fmt: skip


def remotes(deployment: Deployment, host: Host) -> dict[str, RemoteSite]:
    from coordinator.transport.tls import SiteTLS

    tls = SiteTLS.from_dir(host.path("certs"), host.site)
    return {site: RemoteSite(site, deployment.agents[site], tls) for site in deployment.hospitals}


def calibrate(deployment: Deployment, host: Host, out: Path, every: float, stop: Path) -> None:
    """Calibrate every hospital now, then every `every` seconds until `stop` exists, one JSON line per round."""
    sites = remotes(deployment, host)
    with out.open("a", encoding="utf-8") as handle:
        while True:
            handle.write(json.dumps({site: calibration(remote) for site, remote in sites.items()}) + "\n")
            handle.flush()
            if stop.exists():
                return
            deadline = time.monotonic() + every
            while time.monotonic() < deadline and not stop.exists():
                time.sleep(0.5)


def etcd_store(deployment: Deployment, host: Host, tls: EtcdTLS | None = None, timeout: float = 10.0) -> EtcdControlStore:
    tls = tls if tls is not None else EtcdTLS.from_dir(host.path("etcd"), host.site, host.etcd_server_name)
    return EtcdControlStore(host.etcd_endpoint, deployment.namespace, deployment.hospitals, timeout=timeout, tls=tls)


def refusals(deployment: Deployment, host: Host, records: dict[str, Any]) -> dict[str, str]:
    """Credentials that must not open a door, tried once each against the live deployment."""
    from coordinator.transport.tls import SiteTLS

    outcome: dict[str, str] = {}

    def etcd_attempt(name: str, tls: EtcdTLS | None) -> None:
        store = etcd_store(deployment, host, tls=tls, timeout=5.0) if tls is not None else EtcdControlStore(
            host.etcd_endpoint, deployment.namespace, deployment.hospitals, timeout=5.0)  # fmt: skip
        try:
            store.run(deployment.run_id)
            outcome[name] = "OPENED"
        except grpc.RpcError as error:
            outcome[name] = f"refused: {error.code().name}"
        finally:
            store.close()

    etcd_attempt("etcd_without_tls", None)
    site_tls = SiteTLS.from_dir(host.path("certs"), host.site)
    etcd_attempt("etcd_with_a_split_step_certificate", EtcdTLS(ca=host.path("etcd", "ca.crt").read_bytes(), cert=site_tls.cert, key=site_tls.key))
    attempts = [value[0] for key, value in records.items() if "/attempts/" in key]
    if attempts:
        assignment = Assignment.from_dict(attempts[0]["assignment"] if "assignment" in attempts[0] else attempts[0])
        genesis = next(value[0] for key, value in records.items() if key.endswith("versions/000000000000"))
        # this host's own certificate, after leadership was released: a hospital that is not the live leader
        try:
            RemoteSite(assignment.provider_id, deployment.agents[assignment.provider_id], site_tls).provide(
                assignment, ArtifactManifest(**genesis["artifact"]))  # fmt: skip
            outcome["provide_without_the_live_leadership"] = "OPENED"
        except (AgentRefused, SiteLost) as error:
            outcome["provide_without_the_live_leadership"] = f"refused: {getattr(error, 'code', type(error).__name__)}"
    return outcome


def collect(deployment: Deployment, host: Host, out: Path) -> None:
    sites = remotes(deployment, host)
    store = etcd_store(deployment, host)
    try:
        snapshot = store.snapshot()
        cursors = {site: store.cursor(deployment.run_id, site) for site in deployment.hospitals}
    finally:
        store.close()
    records = {key: value for key, value in snapshot["records"].items() if f"runs/{deployment.run_id}/" in key}
    sizes = {key: len(json.dumps(value[0])) for key, value in snapshot["records"].items()}
    evidence = {
        "deployment_digest": deployment.digest,
        "committed_private": {site: remote.committed_fingerprint() for site, remote in sites.items()},
        "layouts": {site: remote.layout() for site, remote in sites.items()},
        "audits": {site: remote.audit() for site, remote in sites.items()},
        "described": {site: remote.describe() for site, remote in sites.items()},
        "cursors": cursors,
        "etcd": {
            "revision": snapshot["revision"],
            "keys": len(sizes),
            "largest_value_bytes": max(sizes.values()),
            "key_kinds": sorted({key.split("/")[0] for key in sizes}),
        },
        "records": records,
        "refusals": refusals(deployment, host, records),
    }
    for remote in sites.values():
        remote.close()
    out.write_text(json.dumps(evidence, indent=2, default=str), encoding="utf-8")


def region_object(host: Host, run_id: str, digest: str) -> bytes:
    """A shared artifact from this hospital's own regional bucket."""
    import boto3

    key = f"runs/{run_id}/objects/sha256/{digest}"
    return boto3.client("s3", region_name=host.aws_region).get_object(Bucket=host.region_bucket, Key=key)["Body"].read()


def reference(deployment: Deployment, host: Host, plan: dict[str, Any], out: Path) -> None:
    """This hospital's own round-1 assignment trained alone in this process, from the same parent, on this host.

    Its private state is compared here with the committed checkpoint the run produced (never sent anywhere);
    its Backbone update goes to the operator, who merges the four and compares with the published version.
    """
    assignment = Assignment.from_dict(plan["assignment"])
    settings = deployment.settings()
    parent = read_backbone(region_object(host, deployment.run_id, plan["parent_object"]), deployment.run_id, int(assignment.base_version))
    scratch = host.path("reference")
    site = Site(assignment.owner_id, scratch, host.path("data"))
    torch.set_num_threads(host.threads)
    started = time.monotonic()
    institution = load_institution(site, settings, assignment.learning_rate, deployment.preset.config)
    peer = ComputePeer(deployment.preset.config, settings.optimizer_at(assignment.learning_rate))
    peer.load_backbone(parent, assignment.base_version)
    noise = GaussianActivationNoise(settings.noise_std, derive_seed(settings.noise_seed, assignment.owner_id, assignment.round_number))
    summary = train_batches(institution, peer, owner_batches(site, settings, assignment.as_turn(30.0), institution), perturb=noise)
    elapsed = time.monotonic() - started
    update = peer.backbone_update().state_dict
    committed = Site(host.site, host.path("state"), host.path("data")).checkpoint
    buffer = io.BytesIO()
    torch.save({key: tensor.cpu() for key, tensor in update.items()}, buffer)
    out.write_text(json.dumps({
        "site": host.site, "contribution": assignment.contribution_id, "samples": summary.num_samples, "batches": summary.num_batches,
        "seconds_alone": round(elapsed, 3), "threads": host.threads,
        "private_reference": fingerprint(institution_state(institution)),
        "private_committed": fingerprint(institution_checkpoint_state(committed)),
        "update": base64.b64encode(buffer.getvalue()).decode(),
    }), encoding="utf-8")  # fmt: skip


def evaluate_rounds(deployment: Deployment, host: Host, plan: dict[str, Any], eval_data: Path, out: Path) -> None:
    """Held-out accuracy of this hospital after each round: its archived Head and Tail with that round's Backbone."""
    torch.set_num_threads(host.threads)
    held_out = open_evaluation(eval_data, plan.get("split", "test"))
    settings = deployment.settings()
    results = []
    for entry in plan["rounds"]:
        institution = Institution(host.site, deployment.preset.config, settings.optimizer_at(deployment.base_rate))  # the run's optimizer
        load_institution_checkpoint(Path(entry["checkpoint"]), institution)
        backbone = read_backbone(region_object(host, deployment.run_id, entry["object"]), deployment.run_id, entry["version"])
        peer = ComputePeer(deployment.preset.config)
        peer.load_backbone(backbone, entry["version"])
        summary = evaluate(institution, peer, evaluation_loader(held_out, 256))
        results.append({"round": entry["round"], "version": entry["version"], "accuracy": summary.accuracy, "loss": summary.loss,
                        "samples": summary.num_samples})  # fmt: skip
    out.write_text(json.dumps({"site": host.site, "split": plan.get("split", "test"), "rounds": results}), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="One step of the AWS run on this host")
    parser.add_argument("step", choices=["calibrate", "collect", "reference", "evaluate"])
    parser.add_argument("--deployment", type=Path, required=True)
    parser.add_argument("--host", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--eval-data", type=Path)
    parser.add_argument("--every", type=float, default=15.0)
    parser.add_argument("--stop", type=Path)
    args = parser.parse_args(argv)
    deployment, host = Deployment.read(args.deployment), Host.read(args.host)
    if args.step == "calibrate":
        calibrate(deployment, host, args.out, args.every, args.stop)
    elif args.step == "collect":
        collect(deployment, host, args.out)
    elif args.step == "reference":
        reference(deployment, host, json.loads(args.plan.read_text()), args.out)
    else:
        evaluate_rounds(deployment, host, json.loads(args.plan.read_text()), args.eval_data, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
