"""The operator's side of the four-region AWS run: prepare, copy, and drive every host step through SSM.

    python -m experiments.distributed.aws_run.ops prepare --nodes nodes.json --work DIR --revision REV --data-dir D --official F
    python -m experiments.distributed.aws_run.ops upload  --nodes nodes.json --work DIR
    python -m experiments.distributed.aws_run.ops fetch   --nodes nodes.json --work DIR --run RUN

The host steps between upload and fetch are SSM scripts rendered here (`install_script`, `etcd_script`,
`wan_script`, `site_script`, `coordinator_script`, `finish_script`, `reference_script`, `evaluate_script`)
and sent with `Fleet`, in the order WORKLOG records for the run. `nodes.json` is `tofu output -json nodes`. Each hospital receives, through its own private bucket only, the
source archive at one revision, its own certificate pair and shard, its etcd member and client pairs and the
evaluation file (the official val and test splits only, no training images). The witness has no bucket and
no S3 permission: its etcd member pair arrives inside its SSM command. Host steps run as root under
`/opt/medweave`; long-running processes are transient systemd units so SSM commands return at once.
"""

import argparse
import base64
import hashlib
import json
import shutil
import subprocess
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from coordinator.agent.deployment import Deployment, Host
from experiments.distributed.cross_host.launcher import MEMBERS, bash
from experiments.distributed.site_bundle import write_bundle

REPO = Path(__file__).resolve().parents[3]
LEADER = "inst-3"
WITNESS = "witness-w"
HOSPITALS = ("inst-1", "inst-2", "inst-3", "inst-4")
PORTS = {"agent": 7400, "split_step": 7443, "etcd_client": 2379, "etcd_peer": 2380, "etcd_metrics": 2381}
ETCD_VERSION = "v3.6.17"
ETCD_URL = f"https://github.com/etcd-io/etcd/releases/download/{ETCD_VERSION}/etcd-{ETCD_VERSION}-linux-amd64.tar.gz"
ETCD_SHA256 = "5c6365e03d0c81f605458f3f9a115f6daaebca08d1fb42d3ab0f1a38fd30909c"  # release SHA256SUMS
TORCH = "torch==2.15.0"
TORCH_INDEX = "https://download.pytorch.org/whl/cpu"
HOST_EXTRAS = "boto3==1.44.17"
BASE = "/opt/medweave"

# The two jobs of the stage. Both use one epoch of each hospital's shard per round (351 full batches of 64).
RUNS = {
    "g3-parity": {"rounds": 1},
    "g3-train": {"rounds": 5},
}
RUN_SETTINGS = {"adapter": "v1", "budget": 351, "batch_size": 64, "floor": 3, "deadline": 2400.0, "lease_ttl": 10,
                "slot_ttl": 2400.0, "rpc_timeout": 60.0}  # fmt: skip
THREADS = 2  # each hospital process is owner and provider at once on 4 vCPUs


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_nodes(path: Path) -> dict[str, dict[str, Any]]:
    return json.loads(path.read_text())


def deployment_for(run: str, nodes: dict[str, dict[str, Any]]) -> Deployment:
    agents = {site: f"{nodes[site]['private_ip']}:{PORTS['agent']}" for site in HOSPITALS}
    return Deployment(run_id=run, namespace=f"mw/{run}", agents=agents, leader=LEADER, **RUNS[run], **RUN_SETTINGS)


def host_for(run: str, site: str, nodes: dict[str, dict[str, Any]]) -> Host:
    node = nodes[site]
    root = f"{BASE}/runs/{run}"
    return Host(site=site, root=root, agent_listen=f"0.0.0.0:{PORTS['agent']}", split_step_listen=f"0.0.0.0:{PORTS['split_step']}",
                advertise=node["private_ip"], etcd_endpoint=f"{node['private_ip']}:{PORTS['etcd_client']}", threads=THREADS,
                audit=True, audit_root=root, region_bucket=node["shared_bucket"], aws_region=node["region"])  # fmt: skip


def evaluation_file(official: Path, out: Path) -> Path:
    """The official val and test splits under the name `open_evaluation` reads, without any training image."""
    target = out / "pathmnist" / "pathmnist.npz"
    target.parent.mkdir(parents=True, exist_ok=True)
    with np.load(official) as archive:
        np.savez(target, **{key: archive[key] for key in ("val_images", "val_labels", "test_images", "test_labels")})
    return target


def prepare(nodes: dict[str, dict[str, Any]], work: Path, revision: str, data_dir: Path, official: Path) -> dict[str, Any]:
    work.mkdir(parents=True, exist_ok=True)
    certs, pki, staging = work / "certs", work / "etcd-pki", work / "staging"
    subprocess.run([bash(), str(REPO / "coordinator" / "flower_app" / "make_certs.sh"), str(certs),
                    *[a for site in HOSPITALS for a in ("--site", site)]], check=True, capture_output=True)  # fmt: skip
    members = [a for host in (*HOSPITALS, WITNESS) for a in ("--member", f"{MEMBERS[host]}={nodes[host]['private_ip']}")]
    subprocess.run([bash(), str(REPO / "infra" / "pki" / "make_etcd_certs.sh"), str(pki), *members,
                    *[a for site in HOSPITALS for a in ("--client", site)]], check=True, capture_output=True)  # fmt: skip
    source = work / "source.tar.gz"
    subprocess.run(["git", "-C", str(REPO), "archive", "--format=tar.gz", "-o", str(source), revision], check=True)
    commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", revision], check=True, capture_output=True, text=True).stdout.strip()
    evaluation = evaluation_file(official, work / "eval")
    if staging.exists():
        shutil.rmtree(staging)
    listing: dict[str, dict[str, str]] = {}
    for site in HOSPITALS:
        write_bundle(certs, data_dir, site, staging)
        site_dir = staging / site
        for name in ("ca.crt", f"clients/{site}.crt", f"clients/{site}.key"):
            (site_dir / "etcd" / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(pki / name, site_dir / "etcd" / name)
        for suffix in ("crt", "key"):
            (site_dir / "etcd-member").mkdir(exist_ok=True)
            shutil.copyfile(pki / "members" / f"{MEMBERS[site]}.{suffix}", site_dir / "etcd-member" / f"member.{suffix}")
        shutil.copyfile(pki / "ca.crt", site_dir / "etcd-member" / "ca.crt")
        (site_dir / "eval" / "pathmnist").mkdir(parents=True, exist_ok=True)
        shutil.copyfile(evaluation, site_dir / "eval" / "pathmnist" / "pathmnist.npz")
        for run in RUNS:
            run_dir = site_dir / "runs" / run
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / "deployment.json").write_text(json.dumps(asdict(deployment_for(run, nodes)), indent=2))
            (run_dir / "host.json").write_text(json.dumps(asdict(host_for(run, site, nodes)), indent=2))
        bundle = work / "bundles" / f"{site}.tar.gz"
        bundle.parent.mkdir(exist_ok=True)
        with tarfile.open(bundle, "w:gz") as archive:
            archive.add(site_dir, arcname="site")
        listing[site] = {"source.tar.gz": sha256_file(source), "site.tar.gz": sha256_file(bundle)}
    witness = work / "bundles" / "witness-w.tar.gz"
    with tarfile.open(witness, "w:gz") as archive:
        archive.add(pki / "ca.crt", arcname="etcd-member/ca.crt")
        for suffix in ("crt", "key"):
            archive.add(pki / "members" / f"{MEMBERS[WITNESS]}.{suffix}", arcname=f"etcd-member/member.{suffix}")
    record = {"revision": commit, "source_sha256": sha256_file(source), "bundles": listing,
              "deployments": {run: deployment_for(run, nodes).digest for run in RUNS}}  # fmt: skip
    (work / "prepared.json").write_text(json.dumps(record, indent=2))
    return record


def as_bash(script: str) -> str:
    """AWS-RunShellScript runs `sh` (dash on Ubuntu, no `pipefail`): hand the script to bash unexpanded."""
    if "\nMEDWEAVE_SCRIPT\n" in f"\n{script}\n":
        raise ValueError("the script contains the heredoc delimiter")
    # Written to a file first: bash reading the script from stdin would let a step that reads stdin eat the rest.
    return f"f=$(mktemp)\ncat > \"$f\" <<'MEDWEAVE_SCRIPT'\n{script}\nMEDWEAVE_SCRIPT\nbash \"$f\"; code=$?\nrm -f \"$f\"\nexit $code"


def aws_client(service: str, region: str) -> Any:
    import boto3  # the operator's machine only: pip install -r infra/requirements-operator.txt

    return boto3.client(service, region_name=region)


class Fleet:
    """SSM commands to the run's hosts, several at once, each waited for."""

    def __init__(self, nodes: dict[str, dict[str, Any]], log: Path) -> None:
        self.nodes, self.log = nodes, log
        self.clients = {site: aws_client("ssm", node["region"]) for site, node in nodes.items()}

    def run_one(self, site: str, script: str, timeout: int = 1800) -> dict[str, Any]:
        client, node = self.clients[site], self.nodes[site]
        command = client.send_command(InstanceIds=[node["instance_id"]], DocumentName="AWS-RunShellScript",
                                      Parameters={"commands": [as_bash(script)], "executionTimeout": [str(timeout)]},
                                      Comment=f"medweave g3 {site}"[:100])["Command"]["CommandId"]  # fmt: skip
        started = time.monotonic()
        while True:
            time.sleep(3)
            try:
                result = client.get_command_invocation(CommandId=command, InstanceId=node["instance_id"])
            except client.exceptions.InvocationDoesNotExist:
                continue
            if result["Status"] not in ("Pending", "InProgress", "Delayed"):
                break
            if time.monotonic() - started > timeout + 120:
                break
        entry = {"site": site, "command_id": command, "status": result["Status"], "code": result.get("ResponseCode"),
                 "stdout": result.get("StandardOutputContent", ""), "stderr": result.get("StandardErrorContent", ""),
                 "seconds": round(time.monotonic() - started, 1)}  # fmt: skip
        with self.log.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({**entry, "script": script[:2000]}) + "\n")
        return entry

    def run(self, scripts: dict[str, str], timeout: int = 1800) -> dict[str, dict[str, Any]]:
        with ThreadPoolExecutor(len(scripts)) as pool:
            futures = {site: pool.submit(self.run_one, site, script, timeout) for site, script in scripts.items()}
            return {site: future.result() for site, future in futures.items()}


def upload(nodes: dict[str, dict[str, Any]], work: Path) -> None:
    for site in HOSPITALS:
        s3 = aws_client("s3", nodes[site]["region"])
        bucket = nodes[site]["private_bucket"]
        s3.upload_file(str(work / "source.tar.gz"), bucket, "bootstrap/source.tar.gz")
        s3.upload_file(str(work / "bundles" / f"{site}.tar.gz"), bucket, "bootstrap/site.tar.gz")


def install_script(site: str, nodes: dict[str, dict[str, Any]], prepared: dict[str, Any], witness_bundle: str = "") -> str:
    etcd = f"""
mkdir -p {BASE}/etcd && cd {BASE}/etcd
curl -fsSL -o etcd.tar.gz {ETCD_URL}
echo "{ETCD_SHA256}  etcd.tar.gz" | sha256sum -c -
tar -xzf etcd.tar.gz --strip-components=1
"""
    if site == WITNESS:
        return f"""set -euo pipefail
mkdir -p {BASE}/site && cd {BASE}/site
echo '{witness_bundle}' | base64 -d | tar -xzf -
chmod 0600 {BASE}/site/etcd-member/member.key
{etcd}
echo installed {site}"""
    sums = prepared["bundles"][site]
    return f"""set -euo pipefail
mkdir -p {BASE}/bootstrap && cd {BASE}/bootstrap
aws s3 cp s3://{nodes[site]['private_bucket']}/bootstrap/ . --recursive --only-show-errors --region {nodes[site]['region']}
echo "{sums['source.tar.gz']}  source.tar.gz" | sha256sum -c -
echo "{sums['site.tar.gz']}  site.tar.gz" | sha256sum -c -
rm -rf {BASE}/app {BASE}/site && mkdir -p {BASE}/app
tar -xzf source.tar.gz -C {BASE}/app
tar -xzf site.tar.gz -C {BASE}
chmod -R go-rwx {BASE}/site
python3 -m venv {BASE}/venv
{BASE}/venv/bin/pip install -q --upgrade pip
{BASE}/venv/bin/pip install -q {TORCH} --index-url {TORCH_INDEX}
{BASE}/venv/bin/pip install -q -r {BASE}/app/requirements.txt {HOST_EXTRAS}
{etcd}
{BASE}/venv/bin/python -c "import torch, grpc, boto3; print('torch', torch.__version__, 'threads', torch.get_num_threads())"
echo installed {site}"""


def etcd_script(site: str, nodes: dict[str, dict[str, Any]], token: str) -> str:
    ip = nodes[site]["private_ip"]
    name = MEMBERS[site]
    cluster = ",".join(f"{MEMBERS[h]}=https://{nodes[h]['private_ip']}:{PORTS['etcd_peer']}" for h in (*HOSPITALS, WITNESS))
    member = f"{BASE}/site/etcd-member"
    return f"""set -euo pipefail
systemctl stop medweave-etcd 2>/dev/null || true
systemd-run --unit=medweave-etcd --property=Restart=on-failure {BASE}/etcd/etcd \\
  --name {name} --data-dir {BASE}/etcd-data \\
  --listen-client-urls https://{ip}:{PORTS['etcd_client']} --advertise-client-urls https://{ip}:{PORTS['etcd_client']} \\
  --listen-peer-urls https://{ip}:{PORTS['etcd_peer']} --initial-advertise-peer-urls https://{ip}:{PORTS['etcd_peer']} \\
  --initial-cluster {cluster} --initial-cluster-token {token} --initial-cluster-state new \\
  --cert-file {member}/member.crt --key-file {member}/member.key --trusted-ca-file {member}/ca.crt --client-cert-auth \\
  --peer-cert-file {member}/member.crt --peer-key-file {member}/member.key --peer-trusted-ca-file {member}/ca.crt --peer-client-cert-auth \\
  --listen-metrics-urls http://127.0.0.1:{PORTS['etcd_metrics']} \\
  --heartbeat-interval 250 --election-timeout 2500 \\
  --log-outputs {BASE}/etcd.log
echo started {name}"""


def health_script() -> str:
    return f"""for i in $(seq 1 60); do curl -fsS http://127.0.0.1:{PORTS['etcd_metrics']}/health && exit 0; sleep 2; done; tail -20 {BASE}/etcd.log; exit 1"""


def wan_script(site: str, nodes: dict[str, dict[str, Any]]) -> str:
    peers = [h for h in (*HOSPITALS, WITNESS) if h != site and (site in HOSPITALS or h in HOSPITALS)]
    lines = [f"echo '== {peer} {nodes[peer]['private_ip']}'; ping -q -c 50 -i 0.2 {nodes[peer]['private_ip']} | tail -2" for peer in peers]
    return "set -uo pipefail\n" + "\n".join(lines)


def run_root_script(run: str) -> str:
    """Copy this hospital's site files into the run's root (the `Host` layout) with an empty `state/`."""
    root = f"{BASE}/runs/{run}"
    return f"""set -euo pipefail
mkdir -p {root}
cp -r {BASE}/site/certs {BASE}/site/data {BASE}/site/etcd {root}/
cp {BASE}/site/runs/{run}/deployment.json {BASE}/site/runs/{run}/host.json {root}/
mkdir -p {root}/state {root}/region
chmod -R go-rwx {root}"""


def python(module: str, *args: str) -> str:
    return f"cd {BASE}/app && PYTHONPATH={BASE}/app {BASE}/venv/bin/python -m {module} {' '.join(args)}"


def site_script(run: str) -> str:
    root = f"{BASE}/runs/{run}"
    command = python("coordinator.agent.site_main", "--deployment", f"{root}/deployment.json", "--host", f"{root}/host.json")
    return f"""{run_root_script(run)}
systemctl stop mw-site 2>/dev/null || true
systemd-run --unit=mw-site --collect bash -c '{command} > {root}/site.log 2>&1'
for i in $(seq 1 90); do [ -f {root}/ready.json ] && cat {root}/ready.json && exit 0; sleep 2; done
tail -30 {root}/site.log; exit 1"""


def coordinator_script(run: str) -> str:
    root = f"{BASE}/runs/{run}"
    calibrate = python("experiments.distributed.aws_run.host", "calibrate", "--deployment", f"{root}/deployment.json",
                       "--host", f"{root}/host.json", "--out", f"{root}/calibration.jsonl", "--every", "15", "--stop", f"{root}/calibration.stop")  # fmt: skip
    coordinate = python("coordinator.agent.coordinator_main", "--deployment", f"{root}/deployment.json", "--host", f"{root}/host.json",
                        "--report", f"{root}/report.jsonl")  # fmt: skip
    return f"""set -euo pipefail
rm -f {root}/calibration.stop {root}/calibration.jsonl {root}/report.jsonl
systemd-run --unit=mw-calibrate --collect bash -c '{calibrate} > {root}/calibrate.log 2>&1'
for i in $(seq 1 60); do [ -s {root}/calibration.jsonl ] && break; sleep 2; done
systemd-run --unit=mw-coordinator --collect bash -c '{coordinate} > {root}/coordinator.log 2>&1'
echo coordinator started"""


def progress_script(run: str) -> str:
    root = f"{BASE}/runs/{run}"
    return f"""cd {root}; systemctl is-active mw-coordinator || true
{BASE}/venv/bin/python - <<'EOF'
import json, pathlib
lines = [json.loads(l) for l in pathlib.Path("report.jsonl").read_text().splitlines()] if pathlib.Path("report.jsonl").exists() else []
for e in lines:
    if e["kind"] in ("leader", "window-opened", "trained", "outcome", "paused", "head", "done"):
        brief = {{k: v for k, v in e.items() if k in ("kind", "version", "state", "closure", "included", "weights", "reason", "remaining")}}
        if e["kind"] == "trained":
            brief["attempts"] = [(a["owner"], a["provider"], a["completion"]) for a in e["attempts"]]
        print(json.dumps(brief)[:600])
EOF
tail -3 coordinator.log"""


def trace_progress_script(run: str) -> str:
    return f"""grep -c provider-step {BASE}/runs/{run}/trace.jsonl 2>/dev/null || echo 0"""


def finish_script(run: str, site: str, bucket: str, region: str) -> str:
    """Stop the calibrator (leader), collect evidence (leader) and copy this host's records to its private bucket."""
    root = f"{BASE}/runs/{run}"
    files = ["trace.jsonl", "site.log", "ready.json"]
    leader = ""
    if site == LEADER:
        collect = python("experiments.distributed.aws_run.host", "collect", "--deployment", f"{root}/deployment.json", "--host",
                         f"{root}/host.json", "--out", f"{root}/evidence.json")  # fmt: skip
        leader = f"""touch {root}/calibration.stop
for i in $(seq 1 60); do systemctl is-active --quiet mw-calibrate || break; sleep 2; done
{collect}"""
        files += ["report.jsonl", "calibration.jsonl", "coordinator.log", "evidence.json"]
    copies = "\n".join(f"aws s3 cp {root}/{name} s3://{bucket}/records/{run}/{name} --only-show-errors --region {region}" for name in files)
    return f"""set -euo pipefail
{leader}
{copies}
echo copied {site}"""


def reference_script(run: str, plan: dict[str, Any], bucket: str, region: str) -> str:
    root = f"{BASE}/runs/{run}"
    encoded = base64.b64encode(json.dumps(plan).encode()).decode()
    command = python("experiments.distributed.aws_run.host", "reference", "--deployment", f"{root}/deployment.json", "--host",
                     f"{root}/host.json", "--plan", f"{root}/reference.plan.json", "--out", f"{root}/reference.json")  # fmt: skip
    return f"""set -euo pipefail
echo '{encoded}' | base64 -d > {root}/reference.plan.json
{command}
aws s3 cp {root}/reference.json s3://{bucket}/records/{run}/reference.json --only-show-errors --region {region}
echo reference done"""


def evaluate_script(run: str, plan: dict[str, Any], bucket: str, region: str) -> str:
    root = f"{BASE}/runs/{run}"
    encoded = base64.b64encode(json.dumps(plan).encode()).decode()
    command = python("experiments.distributed.aws_run.host", "evaluate", "--deployment", f"{root}/deployment.json", "--host",
                     f"{root}/host.json", "--plan", f"{root}/evaluate.plan.json", "--eval-data", f"{BASE}/site/eval",
                     "--out", f"{root}/evaluation.json")  # fmt: skip
    return f"""set -euo pipefail
echo '{encoded}' | base64 -d > {root}/evaluate.plan.json
{command}
aws s3 cp {root}/evaluation.json s3://{bucket}/records/{run}/evaluation.json --only-show-errors --region {region}
cat {root}/evaluation.json"""


def fetch(nodes: dict[str, dict[str, Any]], work: Path, run: str) -> Path:
    """Copy every hospital's `records/<run>/` from its private bucket to `work/records/<run>/<site>/`."""
    target = work / "records" / run
    for site in HOSPITALS:
        s3 = aws_client("s3", nodes[site]["region"])
        listed = s3.list_objects_v2(Bucket=nodes[site]["private_bucket"], Prefix=f"records/{run}/").get("Contents", [])
        for item in listed:
            destination = target / site / Path(item["Key"]).name
            destination.parent.mkdir(parents=True, exist_ok=True)
            s3.download_file(nodes[site]["private_bucket"], item["Key"], str(destination))
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="The operator's steps of the four-region AWS run")
    parser.add_argument("step")
    parser.add_argument("--nodes", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--revision", default="HEAD")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--official", type=Path)
    parser.add_argument("--run")
    args = parser.parse_args(argv)
    nodes = read_nodes(args.nodes)
    if args.step == "prepare":
        print(json.dumps(prepare(nodes, args.work, args.revision, args.data_dir, args.official), indent=2))
    elif args.step == "upload":
        upload(nodes, args.work)
    elif args.step == "fetch":
        print(fetch(nodes, args.work, args.run))
    else:
        raise SystemExit(f"unknown step {args.step}; host steps are sent with Fleet (see the module docstring)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
