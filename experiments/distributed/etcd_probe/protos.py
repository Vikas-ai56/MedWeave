"""Python bindings from etcd's own protos at one release tag, built with the repo's pinned generator.

etcd publishes no Python package. Its protos carry Go-only options (gogoproto, grpc-gateway HTTP
rules, OpenAPI annotations, etcd version markers). None of them change the wire format, so they are
stripped before `grpc_tools.protoc` (grpcio-tools 1.81.2, the T3.1 pin) generates the stubs.

    python -m experiments.distributed.etcd_probe.protos <work-dir>

downloads the sources into `<work-dir>/protos-raw`, checks each against its pinned SHA-256 and writes
the stubs to `<work-dir>/stubs/py`.
"""

import argparse
import hashlib
import re
import subprocess
import sys
import urllib.request
from pathlib import Path

ETCD_TAG = "v3.6.17"
SOURCE_URL = "https://raw.githubusercontent.com/etcd-io/etcd/{tag}/{path}"

# etcd repository path -> (import path the protos use, SHA-256 at ETCD_TAG)
PROTOS = {
    "api/etcdserverpb/rpc.proto": (
        "etcd/api/etcdserverpb/rpc.proto",
        "c57117e8f4764667be927d862f4fb01fbf1faaf0f725bf2eecc3a523e12aacc6",
    ),
    "api/mvccpb/kv.proto": (
        "etcd/api/mvccpb/kv.proto",
        "7416acaac7c76524c717df9107a8020d3c4eda92a490a35f1f211592ce8cfa1d",
    ),
    "api/authpb/auth.proto": (
        "etcd/api/authpb/auth.proto",
        "e2b6936f3aee307f0f183c99613983e7d5d66e5daaf6da3cd2f4b6976db0a0a1",
    ),
    "server/etcdserver/api/v3election/v3electionpb/v3election.proto": (
        "etcd/server/etcdserver/api/v3election/v3electionpb/v3election.proto",
        "8e6b703401deb3a9a73cc399e768341c0297153655e84b223ad84218ebdc2b7f",
    ),
}
DROPPED_IMPORTS = ("gogoproto/", "google/api/", "protoc-gen-openapiv2/", "etcd/api/versionpb/")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fetch(raw_dir: Path, tag: str = ETCD_TAG) -> dict[str, str]:
    """Download any missing source and verify every one; returns repository path -> digest."""
    digests = {}
    for source, (_, expected) in PROTOS.items():
        path = raw_dir / source
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with urllib.request.urlopen(SOURCE_URL.format(tag=tag, path=source), timeout=30) as response:
                path.write_bytes(response.read())
        actual = sha256(path.read_bytes())
        if actual != expected:
            raise ValueError(f"{source}: sha256 {actual} does not match the pinned {expected}")
        digests[source] = actual
    return digests


def _skip_string(text: str, start: int) -> int:
    """Index just past the string literal opening at `start`."""
    quote, i = text[start], start + 1
    while text[i] != quote:
        i += 2 if text[i] == "\\" else 1
    return i + 1


def remove_comments(text: str) -> str:
    out, i = [], 0
    while i < len(text):
        if text[i] in "\"'":
            end = _skip_string(text, i)
            out.append(text[i:end])
            i = end
        elif text.startswith("//", i):
            i = text.find("\n", i) if "\n" in text[i:] else len(text)
        elif text.startswith("/*", i):
            i = text.index("*/", i) + 2
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


def _statement_end(text: str, start: int) -> int:
    """Index of the `;` that closes the statement starting at `start`, skipping `{...}` and strings."""
    depth, i = 0, start
    while True:
        char = text[i]
        if char in "\"'":
            i = _skip_string(text, i)
            continue
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
        elif char == ";" and depth == 0:
            return i
        i += 1


def remove_custom_option_statements(text: str) -> str:
    """Drop `option (ext.name) = ...;` at file, message, enum and rpc level; keeps `option go_package`."""
    while match := re.search(r"\boption\s*\(", text):
        text = text[: match.start()] + text[_statement_end(text, match.start()) + 1 :]
    return text


def _split_top_level(inner: str) -> list[str]:
    parts, depth, current, i = [], 0, [], 0
    while i < len(inner):
        char = inner[i]
        if char in "\"'":
            end = _skip_string(inner, i)
            current.append(inner[i:end])
            i = end
            continue
        if char in "({":
            depth += 1
        elif char in ")}":
            depth -= 1
        if char == "," and depth == 0:
            parts.append("".join(current))
            current = []
        else:
            current.append(char)
        i += 1
    parts.append("".join(current))
    return parts


def remove_custom_field_options(text: str) -> str:
    """Drop `(ext.name) = value` entries from `[...]` field and enum-value options; keep standard ones."""
    out, i = [], 0
    while i < len(text):
        char = text[i]
        if char in "\"'":
            end = _skip_string(text, i)
            out.append(text[i:end])
            i = end
            continue
        if char != "[":
            out.append(char)
            i += 1
            continue
        end = i + 1
        while text[end] != "]":
            end = _skip_string(text, end) if text[end] in "\"'" else end + 1
        kept = [part.strip() for part in _split_top_level(text[i + 1 : end]) if not part.strip().startswith("(")]
        if kept:
            out.append(f"[{', '.join(kept)}]")
        else:
            while out and out[-1] in " \t":
                out.pop()
        i = end + 1
    return "".join(out)


def strip_go_options(text: str) -> str:
    text = remove_comments(text)
    dropped = "|".join(re.escape(prefix) for prefix in DROPPED_IMPORTS)
    text = re.sub(rf'^\s*import\s+"(?:{dropped})[^"]*";[ \t]*$', "", text, flags=re.MULTILINE)
    return remove_custom_field_options(remove_custom_option_statements(text))


def generate(raw_dir: Path, stubs_dir: Path) -> list[str]:
    """Write the stripped protos under `stubs_dir/src` and their Python stubs under `stubs_dir/py`."""
    src, py = stubs_dir / "src", stubs_dir / "py"
    py.mkdir(parents=True, exist_ok=True)
    targets = []
    for source, (import_path, _) in PROTOS.items():
        stripped = src / import_path
        stripped.parent.mkdir(parents=True, exist_ok=True)
        stripped.write_text(strip_go_options((raw_dir / source).read_text(encoding="utf-8")), encoding="utf-8")
        targets.append(import_path)
    command = [sys.executable, "-m", "grpc_tools.protoc", f"-I{src}", f"--python_out={py}", f"--grpc_python_out={py}"]
    subprocess.run([*command, *targets], check=True)
    return targets


def prepare(work_dir: Path) -> Path:
    fetch(work_dir / "protos-raw")
    generate(work_dir / "protos-raw", work_dir / "stubs")
    return work_dir / "stubs" / "py"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("work_dir", type=Path)
    print(prepare(parser.parse_args().work_dir))


if __name__ == "__main__":
    main()
