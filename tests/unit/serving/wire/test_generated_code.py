"""The generated inference_pb2.py and inference_pb2_grpc.py match the .proto, and messages carry only the listed fields."""

import re
import subprocess
import sys
from importlib import metadata
from pathlib import Path

from serving.wire import inference_pb2 as pb

ROOT = Path(__file__).resolve().parents[4]
PROTO = "protos/serving/wire/inference.proto"
GENERATED = ("serving/wire/inference_pb2.py", "serving/wire/inference_pb2_grpc.py")


def pinned_generator() -> str:
    text = (ROOT / "protos/requirements.txt").read_text()
    return re.search(r"^grpcio-tools==(\S+)$", text, re.MULTILINE).group(1)


def test_the_committed_file_matches_a_fresh_generation(tmp_path):
    assert metadata.version("grpcio-tools") == pinned_generator()
    command = [
        sys.executable,
        "-m",
        "grpc_tools.protoc",
        "-Iprotos",
        f"--python_out={tmp_path}",
        f"--grpc_python_out={tmp_path}",
        PROTO,
    ]
    subprocess.run(command, cwd=ROOT, check=True, capture_output=True)
    for generated in GENERATED:
        committed = (ROOT / generated).read_bytes().replace(b"\r\n", b"\n")
        assert (tmp_path / generated).read_bytes() == committed, "run the command in protos/README.md"


def test_messages_carry_only_ids_and_tensor_bytes():
    fields = {name: [field.name for field in message.fields] for name, message in pb.DESCRIPTOR.message_types_by_name.items()}
    assert fields == {
        "ForwardRequest": ["request_id", "release_id", "tensors", "request_class"],
        "ForwardReply": ["request_id", "release_id", "tensors"],
        "StatusRequest": [],
        "StatusReply": ["releases", "load"],
        "NodeLoad": [
            "running",
            "capacity",
            "queued_urgent",
            "queued_routine",
            "queued_batch",
            "service_seconds",
        ],
        "ReleaseStatus": ["model_name", "release_id", "latest", "criticality"],
        "RelayRequest": ["request", "site_id"],
        "ReportRequest": [],
        "PeerReport": ["load", "serving"],
    }
