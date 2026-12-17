"""Copy local run records (G0–G3 evidence produced before `evidences/` existed) into `evidences/raw/`.

    python evidences/scripts/collect/import_local.py

Sources and destinations:
- `.medweave_local/logs/` → raw/training/local-suite-logs (full-suite and focused test logs);
- `.medweave_local/{c1,c2,t53,t54,t55}` → raw/consensus/c1, raw/consensus/c2 and raw/training/t5.3, t5.4, t5.5
  (only .json, .jsonl, .log and .stdout files);
- `experiments/results/sync_backbone_avg` → raw/training/t2.1-sync-avg-original (the original negative
  result, kept unchanged);
- `experiments/results/etcd_probe` and `etcd_cluster` → raw/consensus/.

Excluded everywhere: certificates, keys, data shards, model tensors and etcd member directories. Paths
under the operator's `AppData` (PATH dumps, editor and temp directories) become `<appdata>`; the files
are otherwise unchanged. Every destination gets a `SHA256SUMS`, and an existing destination is never
overwritten.
"""

import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import RAW, ROOT, sha256_file

LOCAL = ROOT / ".medweave_local"
SOURCES = {
    LOCAL / "logs": RAW / "training" / "local-suite-logs",
    LOCAL / "c1": RAW / "consensus" / "c1",
    LOCAL / "c2": RAW / "consensus" / "c2",
    LOCAL / "t53": RAW / "training" / "t5.3",
    LOCAL / "t54": RAW / "training" / "t5.4",
    LOCAL / "t55": RAW / "training" / "t5.5",
    ROOT / "experiments" / "results" / "sync_backbone_avg": RAW / "training" / "t2.1-sync-avg-original",
    ROOT / "experiments" / "results" / "etcd_probe": RAW / "consensus" / "etcd_probe",
    ROOT / "experiments" / "results" / "etcd_cluster": RAW / "consensus" / "etcd_cluster",
}
KEEP = {".json", ".jsonl", ".log", ".stdout", ".txt", ".csv"}
SKIP_PARTS = {"certs", "data", "member", "etcd-pki", "pki", "member.d", "wal", "snap", "Lib", "site-packages"}
APPDATA = re.compile(r"""[^\s:;"'=]*AppData[\\/][^\s:;"']*""")


def redacted(path: Path) -> str:
    return APPDATA.sub("<appdata>", path.read_bytes().decode("utf-8", errors="replace"))


def keep(path: Path, source: Path) -> bool:
    parts = path.relative_to(source).parts[:-1]
    toolchain = any(part.startswith("etcd-v") for part in parts)
    return (
        path.suffix in KEEP
        and not set(parts) & SKIP_PARTS
        and not toolchain
        and "PRIVATE KEY" not in path.read_text(errors="ignore")
    )


def copy(source: Path, target: Path) -> int:
    if target.exists():
        print(f"skip {target}: exists")
        return 0
    files = sorted(p for p in source.rglob("*") if p.is_file() and keep(p, source))
    for path in files:
        destination = target / path.relative_to(source)
        destination.parent.mkdir(parents=True, exist_ok=True)
        text = redacted(path)
        if "<appdata>" not in text:
            shutil.copyfile(path, destination)
        else:
            destination.write_bytes(text.encode("utf-8"))
            print(f"  redacted {destination.relative_to(ROOT)}")
    sums = [f"{sha256_file(p)}  {p.relative_to(target).as_posix()}" for p in sorted(target.rglob("*")) if p.is_file()]
    (target / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")
    return len(files)


def main() -> int:
    for source, target in SOURCES.items():
        if source.exists():
            print(f"{source.relative_to(ROOT)} -> {target.relative_to(ROOT)}: {copy(source, target)} files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
