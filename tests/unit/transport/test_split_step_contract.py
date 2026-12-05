"""Split-step wire contract: generated stubs, regeneration, step identity and tensor metadata."""

import hashlib
import re
import subprocess
import sys
from dataclasses import replace
from importlib import metadata
from pathlib import Path

import grpc
import pytest
import torch
from packaging.version import Version

from coordinator.engine.manifest import Assignment
from coordinator.engine.turn import MODEL_CONFIG
from coordinator.transport import split_step_pb2 as pb
from coordinator.transport import split_step_pb2_grpc as pb_grpc
from coordinator.transport.contract import (
    PROTOCOL,
    ContractError,
    decode_tensor,
    encode_tensor,
    operation_key,
    resend,
    step_reply,
    step_request,
)

ROOT = Path(__file__).resolve().parents[3]
PROTO = "coordinator/transport/split_step.proto"
GENERATED = ("split_step_pb2.py", "split_step_pb2.pyi", "split_step_pb2_grpc.py")
HEAD_OUTPUT = MODEL_CONFIG.head_output_shape  # what Forward sends and Backward returns, per sample
BACKBONE_OUTPUT = MODEL_CONFIG.backbone_output_shape  # what Forward returns and Backward sends


@pytest.fixture
def assignment() -> Assignment:
    return Assignment(
        run_id="run-1",
        manifest_id="manifest-a",
        task_id="r1-inst-1",
        attempt=1,
        round_number=1,
        owner_id="inst-1",
        provider_id="inst-2",
        base_version="3",
        lease_epoch=0,
        work_budget=8,
        sampler_cursor=16,
        learning_rate=1e-3,
    )


def pinned(requirements: Path, package: str) -> str:
    match = re.search(rf"^{re.escape(package)}==(\S+)$", requirements.read_text(), re.MULTILINE)
    assert match, f"{package} is not pinned in {requirements}"
    return match.group(1)


def wire(message):
    """Send a message through its protobuf encoding and back."""
    return type(message).FromString(message.SerializeToString())


def test_stubs_import_and_run_on_the_pinned_runtime():
    requirements = ROOT / "requirements.txt"
    assert metadata.version("grpcio") == pinned(requirements, "grpcio")
    assert metadata.version("protobuf") == pinned(requirements, "protobuf")
    assert Version(pb_grpc.GRPC_GENERATED_VERSION) <= Version(pinned(requirements, "grpcio"))
    gencode = re.search(r"Protobuf Python Version: (\S+)", (ROOT / "coordinator/transport/split_step_pb2.py").read_text())
    assert Version(gencode.group(1)) <= Version(pinned(requirements, "protobuf"))

    service = pb.DESCRIPTOR.services_by_name["SplitStep"]
    assert PROTOCOL == "medweave.splitstep.v1"
    assert {method.name: (method.input_type.name, method.output_type.name) for method in service.methods} == {
        "Forward": ("StepRequest", "StepReply"),
        "Backward": ("StepRequest", "StepReply"),
    }
    with grpc.insecure_channel("localhost:9") as channel:  # creating a stub does not connect
        stub = pb_grpc.SplitStepStub(channel)
        assert callable(stub.Forward) and callable(stub.Backward)
    assert hasattr(pb_grpc, "add_SplitStepServicer_to_server")


def test_regeneration_with_the_pinned_generator_gives_the_committed_stubs(tmp_path):
    assert metadata.version("grpcio-tools") == pinned(ROOT / "protos/requirements.txt", "grpcio-tools")
    subprocess.run(
        [sys.executable, "-m", "grpc_tools.protoc", "-Iprotos",
         f"--python_out={tmp_path}", f"--pyi_out={tmp_path}", f"--grpc_python_out={tmp_path}", PROTO],
        cwd=ROOT, check=True, capture_output=True,
    )  # fmt: skip
    for name in GENERATED:
        committed = (ROOT / "coordinator/transport" / name).read_bytes().replace(b"\r\n", b"\n")
        assert (tmp_path / "coordinator/transport" / name).read_bytes() == committed, f"{name} is stale"


@pytest.mark.parametrize(
    ("kind", "sent", "returned"),
    [(pb.FORWARD, HEAD_OUTPUT, BACKBONE_OUTPUT), (pb.BACKWARD, BACKBONE_OUTPUT, HEAD_OUTPUT)],
    ids=["forward", "backward"],
)
def test_steps_round_trip_with_identity_and_tensor_metadata(assignment, kind, sent, returned):
    sent_tensor, returned_tensor = torch.randn(4, *sent), torch.randn(4, *returned)
    request = wire(step_request(assignment, 5, kind, sent_tensor))
    reply = wire(step_reply(request, returned_tensor))

    assert (request.attempt.run_id, request.attempt.task_id, request.attempt.attempt) == ("run-1", "r1-inst-1", 1)
    assert request.attempt.base_version == reply.attempt.base_version == "3"
    assert (request.sequence, request.kind, request.delivery) == (5, kind, 1)
    assert operation_key(reply) == operation_key(request)

    for message, tensor in ((request.tensor, sent_tensor), (reply.tensor, returned_tensor)):
        assert tuple(message.shape) == tuple(tensor.shape)
        assert (message.dtype, message.codec) == (pb.FLOAT32, pb.RAW_LE)
        assert message.data_sha256 == hashlib.sha256(message.data).digest()
        assert torch.equal(decode_tensor(message), tensor)


def test_a_resend_after_a_lost_reply_is_the_same_operation_with_the_same_bytes(assignment):
    first = step_request(assignment, 2, pb.FORWARD, torch.randn(4, *HEAD_OUTPUT))
    again = wire(resend(first))
    assert operation_key(again) == operation_key(first)
    assert again.tensor == first.tensor
    assert (first.delivery, again.delivery, resend(again).delivery) == (1, 2, 3)


def test_backward_for_the_same_batch_is_a_different_operation(assignment):
    forward = step_request(assignment, 2, pb.FORWARD, torch.randn(4, *HEAD_OUTPUT))
    backward = step_request(assignment, 2, pb.BACKWARD, torch.randn(4, *BACKBONE_OUTPUT))
    assert operation_key(forward).sequence == operation_key(backward).sequence
    assert operation_key(forward) != operation_key(backward)


def test_a_reassigned_attempt_is_a_different_operation_for_the_same_batch(assignment):
    tensor = torch.randn(4, *HEAD_OUTPUT)
    reassigned = replace(assignment, attempt=2, provider_id="inst-3")
    first = operation_key(step_request(assignment, 2, pb.FORWARD, tensor))
    second = operation_key(step_request(reassigned, 2, pb.FORWARD, tensor))
    assert first != second
    assert (first.contribution_id, second.contribution_id) == (assignment.contribution_id, reassigned.contribution_id)


def test_owners_training_from_the_same_base_never_share_an_operation(assignment):
    other_owner = replace(assignment, task_id="r1-inst-4", owner_id="inst-4", provider_id="inst-2")
    tensor = torch.randn(4, *HEAD_OUTPUT)
    first, second = (operation_key(step_request(a, 0, pb.FORWARD, tensor)) for a in (assignment, other_owner))
    assert first != second


def test_base_version_is_checked_not_part_of_identity(assignment):
    tensor = torch.randn(4, *HEAD_OUTPUT)
    request = step_request(assignment, 0, pb.FORWARD, tensor)
    other_base = step_request(replace(assignment, base_version="4"), 0, pb.FORWARD, tensor)
    # Same operation naming another base: a mismatch for the server to reject, not a new step.
    assert operation_key(other_base) == operation_key(request)
    assert other_base.attempt.base_version != request.attempt.base_version


def test_digest_covers_exactly_the_little_endian_data_bytes():
    tensor = torch.randn(4, *HEAD_OUTPUT)
    message = encode_tensor(tensor)
    assert message.data == tensor.numpy().astype("<f4").tobytes()
    assert message.data_sha256 == hashlib.sha256(message.data).digest()
    assert len(message.data) == tensor.numel() * 4

    reshaped = pb.Tensor()
    reshaped.CopyFrom(message)
    reshaped.shape[:] = [4, HEAD_OUTPUT[0], HEAD_OUTPUT[1] * HEAD_OUTPUT[2]]
    assert reshaped.data_sha256 == message.data_sha256  # layout is not covered: the server checks the schema
    assert decode_tensor(reshaped).shape == (4, HEAD_OUTPUT[0], HEAD_OUTPUT[1] * HEAD_OUTPUT[2])

    corrupted = pb.Tensor()
    corrupted.CopyFrom(message)
    corrupted.data = bytes([message.data[0] ^ 1]) + message.data[1:]
    with pytest.raises(ContractError, match="data_sha256"):
        decode_tensor(corrupted)


def test_malformed_steps_and_tensors_are_refused(assignment):
    tensor = torch.randn(2, *HEAD_OUTPUT)
    with pytest.raises(ContractError, match="work budget"):
        step_request(assignment, assignment.work_budget, pb.FORWARD, tensor)
    with pytest.raises(ContractError, match="kind"):
        step_request(assignment, 0, pb.STEP_KIND_UNSPECIFIED, tensor)
    with pytest.raises(ContractError, match="float32"):
        encode_tensor(tensor.double())

    missing = step_request(assignment, 0, pb.FORWARD, tensor)
    missing.ClearField("sequence")
    with pytest.raises(ContractError, match="no sequence"):
        operation_key(wire(missing))

    short = encode_tensor(tensor)
    short.data = short.data[:-4]
    with pytest.raises(ContractError, match="bytes"):
        decode_tensor(short)
    unknown = encode_tensor(tensor)
    unknown.dtype = pb.DTYPE_UNSPECIFIED
    with pytest.raises(ContractError, match="encoding"):
        decode_tensor(unknown)


def test_a_production_batch_fits_the_default_grpc_message_limit(assignment):
    for shape in (HEAD_OUTPUT, BACKBONE_OUTPUT):
        request = step_request(assignment, 0, pb.FORWARD, torch.zeros(64, *shape))
        assert len(request.tensor.data) == 1_605_632
        assert request.ByteSize() < 4 * 1024 * 1024
