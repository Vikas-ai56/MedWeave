"""Copy one AWS run's operator records into `evidences/raw/aws/<run-id>/`, without secrets or tensors.

    python evidences/scripts/collect/import_aws_run.py --source .medweave_local/aws/g3-1216 --run-id g3-1216 \
        --extra .medweave_local/aws/full-4r.plan.txt .medweave_local/aws/full-4r.apply.log

Kept: host records (traces, reports, calibrations, collected etcd evidence, evaluations, logs), summaries,
WAN output, the prepared revision and digests, the post-destroy inventory and the SSM log.
Removed or replaced:
- certificates, keys, etcd PKI, bundles, source archives, staging and data;
- the `script` field of each SSM entry (some carry base64 bundles with keys);
- `update` in `reference.json` (a Backbone tensor payload), replaced by its SHA-256;
- the AWS account id (read from `aws sts get-caller-identity`, or `--account-id`) becomes `<account>`, and
  the `public_ip` / `public_dns` values in the stage logs become `<public>`: the repository is public.

Each copied file is listed with its SHA-256 in `SHA256SUMS`. An existing destination is never
overwritten: rerunning needs a new run id.
"""

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import RAW, sha256_file

TOP_LEVEL = ("prepared.json", "wan.json", "wan.out", "install.out", "inventory-after-destroy.txt")
SKIP_DIRS = {"certs", "etcd-pki", "bundles", "staging", "eval", "report"}
SKIP_SUFFIXES = {".key", ".crt", ".pem", ".tar.gz", ".gz", ".npz", ".pt", ".tfplan", ".py"}
PUBLIC_ADDRESS = re.compile(r'(public_(?:ip|dns)\s*=\s*")[^"]+(")')


def caller_account() -> str:
    result = subprocess.run(
        ["aws", "sts", "get-caller-identity", "--query", "Account", "--output", "text"],
        capture_output=True, text=True, check=False,
    )  # fmt: skip
    account = result.stdout.strip()
    if result.returncode or not re.fullmatch(r"\d{12}", account):
        raise SystemExit("cannot read the AWS account id to redact; pass --account-id")
    return account


def scrubbed(text: str, account: str) -> str:
    return PUBLIC_ADDRESS.sub(r"\1<public>\2", text.replace(account, "<account>"))


def write(text: str, destination: Path, account: str) -> None:
    destination.write_bytes(scrubbed(text, account).encode("utf-8"))


def copy(path: Path, destination: Path, account: str) -> None:
    try:
        write(path.read_bytes().decode("utf-8"), destination, account)
    except UnicodeDecodeError:
        if account.encode() in path.read_bytes():
            raise SystemExit(f"{path}: binary file holds the account id") from None
        shutil.copyfile(path, destination)


def sanitized_reference(path: Path) -> str:
    record = json.loads(path.read_text(encoding="utf-8"))
    if "update" in record:
        record["update_sha256"] = hashlib.sha256(record.pop("update").encode()).hexdigest()
        record["update_removed"] = "Backbone tensor payload, not archived"
    return json.dumps(record, indent=2)


def sanitized_ssm(path: Path) -> str:
    lines = []
    for line in path.read_text(encoding="utf-8").splitlines():
        entry = json.loads(line)
        entry.pop("script", None)
        lines.append(json.dumps(entry))
    return "\n".join(lines) + "\n"


def keep(path: Path, source: Path) -> bool:
    parts = path.relative_to(source).parts
    if parts[0] in SKIP_DIRS or any(path.name.endswith(s) for s in SKIP_SUFFIXES):
        return False
    return parts[0] == "records" or path.name in TOP_LEVEL or path.name.startswith("summary-") or path.name == "ssm.jsonl"


def collect(source: Path, run_id: str, extra: list[Path], account: str) -> Path:
    target = RAW / "aws" / run_id
    if target.exists():
        raise SystemExit(f"{target} exists; raw evidence is never overwritten")
    for path in sorted(p for p in source.rglob("*") if p.is_file() and keep(p, source)):
        destination = target / path.relative_to(source)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if path.name == "reference.json":
            write(sanitized_reference(path), destination, account)
        elif path.name == "ssm.jsonl":
            write(sanitized_ssm(path), destination, account)
        else:
            copy(path, destination, account)
    for path in extra:
        destination = target / "stage" / path.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        copy(path, destination, account)
    sums = [f"{sha256_file(p)}  {p.relative_to(target).as_posix()}" for p in sorted(target.rglob("*")) if p.is_file()]
    (target / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")
    return target


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--extra", type=Path, nargs="*", default=[])
    parser.add_argument("--account-id", help="defaults to the caller's account from aws sts")
    args = parser.parse_args()
    print(collect(args.source, args.run_id, args.extra, args.account_id or caller_account()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
