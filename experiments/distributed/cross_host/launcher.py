"""Prepare, run and check the cross-host deployment on one machine (T5.5 readiness).

`prepare` builds what each host would receive:

- `hosts/<site>/`: its `site_bundle` (own certificate pair, CA, own shard), its etcd member and client
  pairs, `deployment.json`, `host.json`, and empty `state/` and `region/`;
- `hosts/witness-w/`: the etcd CA and its member pair only;
- `operator/`: the etcd PKI with its CA key, and the copies of `deployment.json`. Nothing on a host
  points into `operator/`.

`run` starts the five TLS voters, the four sites (`coordinator.agent.site_main`) and the coordinator on
the leader's host (`coordinator.agent.coordinator_main`), then collects the evidence. The launcher stands
in for the operator: it reads published artifacts from a region directory, computes the same-work
reference from the original data, and queries the agents with the leader's certificate.
"""

import hashlib
import json
import shutil
import socket
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import grpc

from coordinator.agent.audit import outside
from coordinator.agent.client import AgentRefused, RemoteSite
from coordinator.agent.deployment import Deployment, Host
from coordinator.control.etcd_store import EtcdControlStore
from coordinator.control.etcd_tls import EtcdTLS
from coordinator.control.records import ArtifactManifest
from coordinator.engine.fingerprint import fingerprint
from coordinator.engine.manifest import Assignment
from coordinator.session.hospital import SiteLost
from coordinator.session.payload import read_backbone
from coordinator.transport.tls import SiteTLS
from experiments.distributed.cross_host.etcd_tls import TLSCluster, TLSVoter
from experiments.distributed.four_process.harness import preset_layers, reference
from experiments.distributed.site_bundle import write_bundle

REPO = Path(__file__).resolve().parents[3]
SITES = ("inst-1", "inst-2", "inst-3", "inst-4")
MEMBERS = {"inst-1": "hospital-a", "inst-2": "hospital-b", "inst-3": "hospital-c", "inst-4": "hospital-d", "witness-w": "witness-w"}
ADDRESSES = {"inst-1": "127.0.0.11", "inst-2": "127.0.0.12", "inst-3": "127.0.0.13", "inst-4": "127.0.0.14", "witness-w": "127.0.0.15"}
LEADER = "inst-3"
WITNESS = "witness-w"


def free_port(address: str) -> int:
    with socket.socket() as sock:
        sock.bind((address, 0))
        return sock.getsockname()[1]


def bash() -> str:
    if sys.platform == "win32" and (git := shutil.which("git")):
        for parent in Path(git).parents:
            if (candidate := parent / "bin" / "bash.exe").is_file():
                return str(candidate)
    return shutil.which("bash") or "bash"


def copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)


def prepare(root: Path, certs: Path, data_dir: Path, deployment: dict[str, Any], threads: int = 1) -> dict[str, Any]:
    """Write every host directory; return the voters, hosts and deployment."""
    pki = root / "operator" / "etcd-pki"
    # On one machine a member dials its peers from 127.0.0.1, and etcd checks the dialling member's source
    # address against its certificate, so local member certificates also name 127.0.0.1. On AWS a member
    # dials from its own private address, which its certificate names.
    args = [a for h in (*SITES, WITNESS) for a in ("--member", f"{MEMBERS[h]}={ADDRESSES[h]},127.0.0.1")] + [a for s in SITES for a in ("--client", s)]
    subprocess.run([bash(), str(REPO / "infra" / "pki" / "make_etcd_certs.sh"), str(pki), *args], check=True, capture_output=True)

    hosts = root / "hosts"
    ports = {h: {"agent": free_port(ADDRESSES[h]), "split": free_port(ADDRESSES[h])} for h in SITES}
    voters = [TLSVoter(MEMBERS[h], hosts / h, ADDRESSES[h], free_port(ADDRESSES[h]), free_port(ADDRESSES[h]), free_port(ADDRESSES[h]))
              for h in (*SITES, WITNESS)]  # fmt: skip
    record = Deployment(agents={h: f"{ADDRESSES[h]}:{ports[h]['agent']}" for h in SITES}, leader=LEADER, **deployment)
    for site, voter in zip(SITES, voters, strict=False):
        write_bundle(certs, data_dir, site, hosts)
        host_dir = hosts / site
        copy(pki / "ca.crt", host_dir / "etcd" / "ca.crt")
        for kind, name in (("members", voter.name), ("clients", site)):
            for suffix in ("crt", "key"):
                copy(pki / kind / f"{name}.{suffix}", host_dir / "etcd" / kind / f"{name}.{suffix}")
        (host_dir / "state").mkdir(exist_ok=True)
        (host_dir / "region").mkdir(exist_ok=True)
        (host_dir / "deployment.json").write_text(json.dumps(asdict(record), indent=2))
        host = Host(site=site, root=str(host_dir), agent_listen=f"{ADDRESSES[site]}:{ports[site]['agent']}",
                    split_step_listen=f"{ADDRESSES[site]}:{ports[site]['split']}", advertise=ADDRESSES[site],
                    etcd_endpoint=voter.endpoint, threads=threads, audit=True, audit_root=str(root))  # fmt: skip
        (host_dir / "host.json").write_text(json.dumps(asdict(host), indent=2))
    witness = voters[-1]
    copy(pki / "ca.crt", witness.host_dir / "etcd" / "ca.crt")
    for suffix in ("crt", "key"):
        copy(pki / "members" / f"{witness.name}.{suffix}", witness.host_dir / "etcd" / "members" / f"{witness.name}.{suffix}")
    (root / "operator" / "deployment.json").write_text(json.dumps(asdict(record), indent=2))
    return {"voters": voters, "deployment": record, "pki": pki}


def wait_for(path: Path, process: subprocess.Popen, timeout: float, until=lambda text: True) -> str:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            text = path.read_text(encoding="utf-8")
            if until(text):
                return text
        except (FileNotFoundError, PermissionError):
            pass
        if process.poll() is not None:
            raise RuntimeError(f"{process.args[2]} exited {process.returncode} before {path} was ready")
        time.sleep(0.2)
    raise TimeoutError(f"{path} not ready after {timeout} s")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def files_under(root: Path) -> list[str]:
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())


def refusals(prepared: dict[str, Any], root: Path, assignment: Assignment, parent: dict[str, Any]) -> dict[str, str]:
    """Credentials that must not open a door, each tried once against the live deployment."""
    deployment: Deployment = prepared["deployment"]
    voters = {v.name: v for v in prepared["voters"]}
    endpoint = voters[MEMBERS[LEADER]].endpoint
    hosts, pki = root / "hosts", prepared["pki"]
    outcome: dict[str, str] = {}

    def etcd_attempt(name: str, tls: EtcdTLS | None) -> None:
        store = EtcdControlStore(endpoint, deployment.namespace, deployment.hospitals, timeout=5.0, tls=tls)
        try:
            store.run(deployment.run_id)
            outcome[name] = "OPENED"
        except grpc.RpcError as error:
            outcome[name] = f"refused: {error.code().name}"
        finally:
            store.close()

    etcd_attempt("etcd_without_tls", None)
    site_tls = SiteTLS.from_dir(hosts / "inst-1" / "certs", "inst-1")
    etcd_attempt("etcd_with_a_split_step_certificate", EtcdTLS(ca=(pki / "ca.crt").read_bytes(), cert=site_tls.cert, key=site_tls.key))
    witness_cert = (pki / "members" / f"{WITNESS}.crt").read_bytes(), (pki / "members" / f"{WITNESS}.key").read_bytes()
    as_witness = SiteTLS("inst-1", site_tls.ca, *witness_cert)  # the witness's etcd pair against a hospital agent
    try:
        outcome["agent_with_the_witness_certificate"] = "OPENED" if RemoteSite("inst-1", deployment.agents["inst-1"], as_witness, 5.0).clock() else ""
    except (SiteLost, AgentRefused) as error:
        outcome["agent_with_the_witness_certificate"] = f"refused: {type(error).__name__}"
    non_leader = SiteTLS.from_dir(hosts / "inst-1" / "certs", "inst-1")
    try:
        RemoteSite(assignment.provider_id, deployment.agents[assignment.provider_id], non_leader).provide(assignment, ArtifactManifest(**parent))
        outcome["provide_from_a_non_leader_hospital"] = "OPENED"
    except AgentRefused as error:
        outcome["provide_from_a_non_leader_hospital"] = f"refused: {error.code.name}"
    return outcome


def run(root: Path, certs: Path, data_dir: Path, etcd_bin: str, deployment: dict[str, Any], threads: int = 1, timeout: float = 600.0) -> dict[str, Any]:
    root.mkdir(parents=True, exist_ok=True)
    prepared = prepare(root, certs, data_dir, deployment, threads)
    hosts = root / "hosts"
    processes: dict[str, subprocess.Popen] = {}
    module = [sys.executable, "-m"]
    try:
        with TLSCluster(etcd_bin, prepared["voters"]):
            for site in SITES:
                with (hosts / site / "site.log").open("w") as log:
                    processes[site] = subprocess.Popen([*module, "coordinator.agent.site_main", "--deployment", str(hosts / site / "deployment.json"),
                                                        "--host", str(hosts / site / "host.json")], cwd=REPO, stdout=log, stderr=subprocess.STDOUT)  # fmt: skip
            ready = {site: json.loads(wait_for(hosts / site / "ready.json", processes[site], 180)) for site in SITES}
            report_path = hosts / LEADER / "coordinator.report.jsonl"
            with (hosts / LEADER / "coordinator.log").open("w") as log:
                processes["coordinator"] = subprocess.Popen([*module, "coordinator.agent.coordinator_main", "--deployment", str(hosts / LEADER / "deployment.json"),
                                                             "--host", str(hosts / LEADER / "host.json"), "--report", str(report_path)],
                                                            cwd=REPO, stdout=log, stderr=subprocess.STDOUT)  # fmt: skip
            wait_for(report_path, processes["coordinator"], timeout, until=lambda text: '"kind": "done"' in text)
            processes["coordinator"].wait(timeout=60)
            evidence = collect(prepared, root, ready, report_path, data_dir, threads)
    finally:
        for process in processes.values():
            if process.poll() is None:
                process.kill()
            process.wait(timeout=30)
    (root / "evidence.json").write_text(json.dumps(evidence, indent=2, default=str))
    return evidence


def collect(prepared: dict[str, Any], root: Path, ready: dict, report_path: Path, data_dir: Path, threads: int) -> dict[str, Any]:
    deployment: Deployment = prepared["deployment"]
    hosts = root / "hosts"
    report = [json.loads(line) for line in report_path.read_text(encoding="utf-8").splitlines()]
    by_kind = {entry["kind"]: entry for entry in report}
    head, genesis = by_kind["head"], by_kind["manifest"]["genesis"]

    def artifact(digest: str) -> tuple[bytes, list[str]]:
        holders = [h for h in SITES if (hosts / h / "region" / "runs" / deployment.run_id / "objects" / "sha256" / digest).is_file()]
        data = (hosts / holders[0] / "region" / "runs" / deployment.run_id / "objects" / "sha256" / digest).read_bytes()
        return data, holders

    parent_bytes, parent_regions = artifact(genesis["digest"])
    published_bytes, published_regions = artifact(head["artifact"]["digest"])
    parent = read_backbone(parent_bytes, deployment.run_id, 0)
    published = read_backbone(published_bytes, deployment.run_id, head["version"])
    trained = by_kind["trained"]["attempts"]
    assignments = [Assignment.from_dict(a["assignment"]) for a in sorted(trained, key=lambda a: a["owner"])]
    expected = reference(data_dir, root / "operator" / "reference", assignments, parent, threads, deployment.preset.config, deployment.settings())

    operator = SiteTLS.from_dir(hosts / LEADER / "certs", LEADER)  # read-only calls; any hospital may make them
    remotes = {site: RemoteSite(site, deployment.agents[site], operator) for site in SITES}
    private = {site: remote.committed_fingerprint() for site, remote in remotes.items()}
    layouts = {site: remote.layout() for site, remote in remotes.items()}
    audits = {site: remote.audit() for site, remote in remotes.items()}
    coordinator_audit = by_kind.get("audit", {}).get("opened", [])
    snapshot_store = EtcdControlStore(prepared["voters"][0].endpoint, deployment.namespace, deployment.hospitals,
                                      tls=EtcdTLS.from_dir(hosts / LEADER / "etcd", LEADER))  # fmt: skip
    try:
        snapshot = snapshot_store.snapshot()
        cursors = {site: snapshot_store.cursor(deployment.run_id, site) for site in SITES}
    finally:
        snapshot_store.close()
    values = {key: len(json.dumps(value[0])) for key, value in snapshot["records"].items()}
    refused = refusals(prepared, root, assignments[0], genesis)
    for remote in remotes.values():
        remote.close()

    layers = preset_layers(deployment.preset)
    region_files = {site: files_under(hosts / site / "region") for site in SITES}
    return {
        "deployment_digest": deployment.digest, "adapter": deployment.adapter, "addresses": ADDRESSES,
        "processes": {site: ready[site]["pid"] for site in SITES} | {"coordinator": by_kind["done"]["pid"]},
        "split_step": {site: ready[site]["split_step"] for site in SITES},
        "outcome": by_kind["outcome"], "settled": by_kind["settled"]["settled"],
        "published": {"version": head["version"], "digest": head["artifact"]["digest"], "verified_regions": head["artifact"]["regions"],
                      "copies": published_regions, "sha256_ok": sha256(published_bytes) == head["artifact"]["digest"]},
        "genesis": {"digest": genesis["digest"], "copies": parent_regions},
        "reference": expected,
        "matches": {
            "backbone": fingerprint(published) == expected["backbone"],
            "private": private == expected["private"],
            "cursors": cursors == dict.fromkeys(SITES, deployment.budget),
            "layers": layouts == dict.fromkeys(SITES, layers["private"]),
        },
        "isolation": {
            "sites": {site: {"opened": opened, "outside_own_host": outside(opened, hosts / site)} for site, opened in audits.items()},
            "coordinator": {"opened": coordinator_audit, "outside_own_host": outside(coordinator_audit, hosts / LEADER)},
            "region_files": region_files,
            "private_in_regions": [f for files in region_files.values() for f in files if not f.startswith(f"runs/{deployment.run_id}/")],
        },
        "witness": {"files": files_under(hosts / WITNESS),
                    "keys": len(values), "largest_value_bytes": max(values.values()), "key_kinds": sorted({k.split("/")[0] for k in values})},
        "refusals": refused,
    }  # fmt: skip
