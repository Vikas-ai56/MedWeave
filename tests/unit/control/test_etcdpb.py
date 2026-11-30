"""The committed etcd bindings live in MedWeave's package and need no top-level `etcd` package."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parents[3]
GENERATED = ROOT / "coordinator" / "control" / "etcdpb"


def test_the_etcd_store_imports_without_any_top_level_etcd_module():
    code = "import sys, coordinator.control.etcd_store; print(sorted(m for m in sys.modules if m == 'etcd' or m.startswith('etcd.')))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, cwd=ROOT).stdout
    assert out.strip() == "[]"


def test_generated_modules_import_each_other_through_the_medweave_package():
    sources = {path.name: path.read_text() for path in GENERATED.glob("*_pb2*.py")}
    assert sorted(sources) == sorted(f"{name}{suffix}" for name in ("auth", "kv", "rpc", "v3election") for suffix in ("_pb2.py", "_pb2_grpc.py"))
    assert not [name for name, text in sources.items() if "from etcd" in text or "import etcd" in text]
    assert "from coordinator.control.etcdpb import kv_pb2" in sources["rpc_pb2.py"]
    assert "/etcdserverpb.KV/Txn" in sources["rpc_pb2_grpc.py"]  # wire names unchanged
