"""G1 on the four-region stage: the two-region data-path smoke on every ordered hospital pair.

Each of the 12 ordered pairs runs one `remote_turn` turn (owner → provider over their peering link, mutual
TLS, 60 batches) and records evidence E1–E6 and E8 of aws-readiness §4. Two disjoint pairs run at a time,
so no host is owner and provider at once. The witness links are measured by TCP connect to its etcd peer
port; ICMP comes from `ops.wan_script`. E7 is checked on each hospital: an `ArtifactStore` over its own and
one peer's real shared bucket must refuse to publish.

    python -m experiments.distributed.aws_run.links publication --run RUN --site inst-1=BUCKET@REGION --site inst-2=BUCKET@REGION
    python -m experiments.distributed.aws_run.links analyze --records DIR --out summary.json

The operator renders the host scripts below and sends them with `ops.Fleet`.
"""

import argparse
import base64
import json
import shutil
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

from coordinator.artifacts.store import ArtifactError, ArtifactStore
from experiments.distributed.aws_run.ops import (
    BASE,
    HOSPITALS,
    PORTS,
    WITNESS,
    aws_client,
    python,
)
from experiments.distributed.remote_turn import SmokeConfig, compare

RUN = "g1-links"
MATCHINGS = (
    (("inst-1", "inst-2"), ("inst-3", "inst-4")),
    (("inst-1", "inst-3"), ("inst-2", "inst-4")),
    (("inst-1", "inst-4"), ("inst-2", "inst-3")),
)


def slots() -> list[tuple[tuple[str, str], ...]]:
    """Six slots of two disjoint (owner, provider) pairs; every ordered hospital pair appears once."""
    out = []
    for matching in MATCHINGS:
        out.append(matching)
        out.append(tuple((b, a) for a, b in matching))
    return out


def pair_id(owner: str, provider: str) -> str:
    return f"{owner}--{provider}"


def config(owner: str, provider: str) -> SmokeConfig:
    return SmokeConfig(run_id=RUN, owner=owner, provider=provider, batches=60, warmup=3, rtt_samples=50, rpc_timeout=60.0, threads=2)


def _config_lines(owner: str, provider: str) -> str:
    work = f"{BASE}/g1/{pair_id(owner, provider)}"
    encoded = base64.b64encode(json.dumps(asdict(config(owner, provider))).encode()).decode()
    return f"mkdir -p {work}\necho '{encoded}' | base64 -d > {work}/config.json"


def provide_script(owner: str, provider: str) -> str:
    work = f"{BASE}/g1/{pair_id(owner, provider)}"
    command = python("experiments.distributed.remote_turn", "provide", "--config", f"{work}/config.json", "--site-dir", f"{BASE}/site",
                     "--listen", f"0.0.0.0:{PORTS['split_step']}", "--out", f"{work}/provider", "--audit-root", f"{BASE}/site")  # fmt: skip
    return f"""set -euo pipefail
{_config_lines(owner, provider)}
rm -rf {work}/provider
systemctl stop mw-provide 2>/dev/null || true
systemd-run --unit=mw-provide --collect bash -c '{command} > {work}/provider.log 2>&1'
for i in $(seq 1 90); do [ -f {work}/provider/ready.json ] && cat {work}/provider/ready.json && exit 0; sleep 2; done
tail -30 {work}/provider.log; exit 1"""


def _copy(local: str, bucket: str, region: str, name: str) -> str:
    return f"[ -f {local} ] && aws s3 cp {local} s3://{bucket}/records/{RUN}/{name} --only-show-errors --region {region} || true"


def own_script(owner: str, provider: str, provider_ip: str, bucket: str, region: str) -> str:
    pair = pair_id(owner, provider)
    work = f"{BASE}/g1/{pair}"
    command = python("experiments.distributed.remote_turn", "own", "--config", f"{work}/config.json", "--site-dir", f"{BASE}/site",
                     "--provider", f"{provider_ip}:{PORTS['split_step']}", "--out", f"{work}/owner", "--audit-root", f"{BASE}/site")  # fmt: skip
    copies = "\n".join(_copy(f"{work}/{local}", bucket, region, f"{pair}.{name}")
                       for local, name in (("owner/owner.json", "owner.json"), ("owner/reference-update.pt", "reference-update.pt"),
                                           ("owner.log", "owner.log")))  # fmt: skip
    return f"""set -uo pipefail
{_config_lines(owner, provider)}
rm -rf {work}/owner
{command} > {work}/owner.log 2>&1; code=$?
{copies}
tail -3 {work}/owner.log
exit $code"""


def provider_finish_script(owner: str, provider: str, bucket: str, region: str) -> str:
    pair = pair_id(owner, provider)
    work = f"{BASE}/g1/{pair}"
    copies = "\n".join(_copy(f"{work}/{local}", bucket, region, f"{pair}.{name}")
                       for local, name in (("provider/provider.json", "provider.json"), ("provider/provider-update.pt", "provider-update.pt"),
                                           ("provider.log", "provider.log")))  # fmt: skip
    return f"""set -uo pipefail
for i in $(seq 1 150); do [ -f {work}/provider/provider.json ] && break; sleep 2; done
{copies}
[ -f {work}/provider/provider.json ] && echo provider done || {{ tail -20 {work}/provider.log; exit 1; }}"""


def witness_script(nodes: dict[str, dict[str, Any]], bucket: str, region: str, site: str) -> str:
    """50 TCP connects to the witness's etcd peer port (one SYN/SYN-ACK round trip each)."""
    ip = nodes[WITNESS]["private_ip"]
    out = f"{BASE}/g1/{site}.witness.json"
    probe = ("import json; from experiments.distributed.remote_turn import summarize, tcp_rtt_ms; "
             f"print(json.dumps({{'from': '{site}', 'to': '{WITNESS}', 'port': {PORTS['etcd_peer']}, "
             f"'tcp_rtt_ms': summarize(tcp_rtt_ms('{ip}', {PORTS['etcd_peer']}, 50))}}))")  # fmt: skip
    return f"""set -euo pipefail
mkdir -p {BASE}/g1
cd {BASE}/app && PYTHONPATH={BASE}/app {BASE}/venv/bin/python -c "{probe}" > {out}
{_copy(out, bucket, region, f"{site}.witness.json")}
cat {out}"""


def publication_script(site: str, peer: str, nodes: dict[str, dict[str, Any]]) -> str:
    stores = " ".join(f"--site {s}={nodes[s]['shared_bucket']}@{nodes[s]['region']}" for s in (site, peer))
    out = f"{BASE}/g1/{site}.publication.json"
    command = python("experiments.distributed.aws_run.links", "publication", "--run", RUN, stores)
    bucket, region = nodes[site]["private_bucket"], nodes[site]["region"]
    return f"""set -euo pipefail
mkdir -p {BASE}/g1
{command} > {out}
{_copy(out, bucket, region, f"{site}.publication.json")}
cat {out}"""


# ---- host side: E7 ----------------------------------------------------------------------------------


def publication_attempt(run: str, stores: list[Any]) -> dict[str, Any]:
    """Try to open an artifact store over these regions. Every region is reached (its location read) before
    the count is checked, so a refusal here is about the number of regions, not an unreachable bucket."""
    record: dict[str, Any] = {"run": run, "hospitals": [s.hospital for s in stores]}
    try:
        record["locations"] = [s.location() for s in stores]
        ArtifactStore(run, stores, [s.hospital for s in stores])
    except ArtifactError as error:
        return record | {"refused": True, "reason": str(error)}
    return record | {"refused": False, "reason": None}


def s3_stores(sites: list[str]) -> list[Any]:
    from botocore.exceptions import ClientError

    from coordinator.artifacts.s3 import S3RegionStore

    stores = []
    for entry in sites:
        site, location = entry.split("=", 1)
        bucket, region = location.rsplit("@", 1)
        stores.append(S3RegionStore(aws_client("s3", region), bucket, site, ClientError))
    return stores


# ---- operator side: analysis -----------------------------------------------------------------------


def _load(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text()) if path.is_file() else None


def pair_summary(owner_record: dict[str, Any], provider_record: dict[str, Any], comparison: dict[str, Any]) -> dict[str, Any]:
    latency, compute = owner_record.get("latency_ms", {}), provider_record.get("compute_ms", {})
    sent = owner_record.get("bytes_per_batch", {})
    to_provider = sent.get("owner_to_provider", {}).get("message_bytes")
    to_owner = sent.get("provider_to_owner", {}).get("message_bytes")
    batches = owner_record["config"]["batches"]
    seconds = owner_record.get("turn_seconds")
    out: dict[str, Any] = {
        "owner": owner_record["site"],
        "provider": provider_record["site"],
        "passed": comparison.get("passed", False),
        "update_identical": comparison.get("update", {}).get("identical"),
        "update_max_abs_delta": comparison.get("update", {}).get("max_abs_delta"),
        "private_identical": comparison.get("private", {}).get("identical"),
        "failures": comparison.get("failures", []),
        "retries": owner_record.get("retries"),
        "tcp_rtt_ms": owner_record.get("rtt_ms"),
        "channel_setup_ms": owner_record.get("channel_setup_ms"),
        "turn_seconds": seconds,
        "bytes_per_batch": {
            "owner_to_provider": to_provider,
            "provider_to_owner": to_owner,
            "tensor_owner_to_provider": sent.get("owner_to_provider", {}).get("tensor_bytes"),
            "tensor_provider_to_owner": sent.get("provider_to_owner", {}).get("tensor_bytes"),
        },
    }
    for step in ("forward", "backward"):
        if step in latency and step in compute:
            out[f"{step}_ms"] = {"p50": latency[step]["p50"], "p95": latency[step]["p95"],
                                 "compute_p50": compute[step]["p50"], "compute_p95": compute[step]["p95"],
                                 "network_p50": latency[step]["p50"] - compute[step]["p50"]}  # fmt: skip
    if seconds and to_provider and to_owner:
        out["goodput_mbit_s"] = 8 * batches * (to_provider + to_owner) / seconds / 1e6
    return out


def isolation(owner_record: dict[str, Any], provider_record: dict[str, Any]) -> dict[str, Any]:
    """E8, from the `open` audits under the host's site bundle: the provider reads no data, the owner only its own shard."""
    provider_data = [p for p in provider_record.get("audit") or [] if "/data/" in p]
    owner_foreign = [p for p in owner_record.get("audit") or [] if p.endswith(".npz") and Path(p).name != f"{owner_record['site']}.npz"]
    return {"provider_opened_data": provider_data, "owner_opened_foreign_data": owner_foreign,
            "isolated": not provider_data and not owner_foreign}  # fmt: skip


def analyze(records: Path) -> dict[str, Any]:
    """`records` is `fetch`'s `records/<RUN>/`: one directory per hospital holding `<pair>.<file>`."""
    files = {p.name: p for p in records.rglob("*") if p.is_file()}
    pairs = []
    for slot in slots():
        for owner, provider in slot:
            pair = pair_id(owner, provider)
            owner_record, provider_record = _load(files.get(f"{pair}.owner.json", Path())), _load(files.get(f"{pair}.provider.json", Path()))
            if owner_record is None or provider_record is None:
                pairs.append({"owner": owner, "provider": provider, "passed": False, "missing": True})
                continue
            with tempfile.TemporaryDirectory() as scratch:
                owner_dir, provider_dir = Path(scratch, "owner"), Path(scratch, "provider")
                owner_dir.mkdir(), provider_dir.mkdir()
                for name, target in (("owner.json", owner_dir), ("reference-update.pt", owner_dir), ("provider.json", provider_dir),
                                     ("provider-update.pt", provider_dir)):  # fmt: skip
                    if f"{pair}.{name}" in files:
                        shutil.copyfile(files[f"{pair}.{name}"], target / name)
                comparison = compare(owner_dir, provider_dir)
            pairs.append(pair_summary(owner_record, provider_record, comparison) | {"isolation": isolation(owner_record, provider_record)})
    witness = [r for site in HOSPITALS if (r := _load(files.get(f"{site}.witness.json", Path()))) is not None]
    publication = {site: r for site in HOSPITALS if (r := _load(files.get(f"{site}.publication.json", Path()))) is not None}
    return {
        "run": RUN,
        "pairs": pairs,
        "witness": witness,
        "publication": publication,
        "all_passed": all(p.get("passed") for p in pairs) and len(pairs) == 12,
        "all_isolated": all(p.get("isolation", {}).get("isolated") for p in pairs),
        "all_refused": len(publication) == len(HOSPITALS) and all(r["refused"] for r in publication.values()),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="G1 links on the four-region stage")
    commands = parser.add_subparsers(dest="command", required=True)
    publication = commands.add_parser("publication")
    publication.add_argument("--run", required=True)
    publication.add_argument("--site", action="append", required=True, help="SITE=BUCKET@REGION")
    analysis = commands.add_parser("analyze")
    analysis.add_argument("--records", type=Path, required=True)
    analysis.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "publication":
        result = publication_attempt(args.run, s3_stores(args.site))
        print(json.dumps(result))
        return 0 if result["refused"] else 1
    summary = analyze(args.records)
    args.out.write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in ("all_passed", "all_isolated", "all_refused")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
