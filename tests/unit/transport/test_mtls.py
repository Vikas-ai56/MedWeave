"""T3.4 per-site mutual TLS on real loopback gRPC connections.

Two kinds of refusal are told apart in every test:

- TLS handshake failure: the provider's application never sees the request (`handled == []`), and the
  owner gets UNAVAILABLE, resent within the T3.3 budget like any transport failure.
- Authorization failure: the handshake succeeds, the provider sees the authenticated caller, and
  refuses with PERMISSION_DENIED before any check, cache lookup or compute; the owner stops after one
  send.
"""

import subprocess
from dataclasses import replace

import grpc
import pytest
import torch
from cryptography import x509
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

from coordinator.engine.fingerprint import compute_peer_state, fingerprint
from coordinator.engine.manifest import Assignment
from coordinator.engine.turn import MODEL_CONFIG, RunSettings
from coordinator.transport import server as server_module
from coordinator.transport import split_step_pb2 as pb
from coordinator.transport import split_step_pb2_grpc as pb_grpc
from coordinator.transport.client import (
    CHANNEL_OPTIONS,
    RETRYABLE,
    RetryPolicy,
    SplitStepClient,
    StepFailed,
)
from coordinator.transport.contract import resend, step_request
from coordinator.transport.server import (
    SplitStepPeer,
    StepRejected,
    StepSchema,
    start_server,
)
from coordinator.transport.tls import TARGET_NAME_OPTION, SiteTLS
from split_learning.backbone import build_backbone
from split_learning.compute_peer import ComputePeer

SITES = ("inst-1", "inst-2", "inst-3", "inst-4")
BATCH = 4
HEAD, BACKBONE = MODEL_CONFIG.head_output_shape, MODEL_CONFIG.backbone_output_shape
SETTINGS = RunSettings("adamw", 1e-4, 0, BATCH, True, 0.2, 0.15, 0)
SCHEMA = StepSchema(BATCH, HEAD, BACKBONE)
BASE = {name: tensor.clone() for name, tensor in build_backbone(MODEL_CONFIG).state_dict().items()}
FAST = RetryPolicy(max_sends=3, step_deadline=20.0, rpc_timeout=5.0, initial_backoff=0.01, max_backoff=0.05)
Code = grpc.StatusCode


def loaded_peer() -> ComputePeer:
    peer = ComputePeer(MODEL_CONFIG, SETTINGS.optimizer_at(1e-3))
    peer.load_backbone(BASE, "3")
    return peer


def head_output(seed: int) -> torch.Tensor:
    return torch.randn(BATCH, *HEAD, generator=torch.Generator().manual_seed(seed))


def backbone_gradient(seed: int) -> torch.Tensor:
    return torch.randn(BATCH, *BACKBONE, generator=torch.Generator().manual_seed(1000 + seed))


@pytest.fixture(scope="module")
def certs(tmp_path_factory, make_certs):
    return make_certs(tmp_path_factory.mktemp("deployment"), *(arg for site in SITES for arg in ("--site", site)))


@pytest.fixture(scope="module")
def rogue(tmp_path_factory, make_certs):
    """Another CA issuing certificates for the same site names."""
    return make_certs(tmp_path_factory.mktemp("rogue"), "--site", "inst-1", "--site", "inst-2")


@pytest.fixture(scope="module")
def site(certs):
    return lambda site_id: SiteTLS.from_dir(certs, site_id)


def assignment_for(owner: str, provider: str, task: str = "r1") -> Assignment:
    return Assignment(
        run_id="run-1", manifest_id="manifest-a", task_id=f"{task}-{owner}", attempt=1, round_number=1,
        owner_id=owner, provider_id=provider, base_version="3", lease_epoch=0, work_budget=2,
        sampler_cursor=0, learning_rate=1e-3,
    )  # fmt: skip


class Provider:
    """A real provider on a loopback mTLS port, recording what reached its application."""

    def __init__(self, tls: SiteTLS, assignment: Assignment) -> None:
        self.peer = loaded_peer()
        self.steps = SplitStepPeer(site_id=tls.site_id)
        self.steps.open_attempt(assignment, self.peer, SCHEMA)
        self.handled: list[str | None] = []  # caller of every request that got past the handshake
        self.computed: list[str] = []
        self.outcomes: list[str] = []
        handle, forward, backward = self.steps.handle, self.peer.forward, self.peer.backward

        def recorded_handle(request, method, caller=None):
            self.handled.append(caller)
            try:
                reply = handle(request, method, caller)
            except StepRejected as rejection:
                self.outcomes.append(rejection.code.name)
                raise
            self.outcomes.append("OK")
            return reply

        def computed(name, step):
            def run(*args):
                self.computed.append(name)
                return step(*args)

            return run

        self.steps.handle = recorded_handle
        self.peer.forward, self.peer.backward = computed("forward", forward), computed("backward", backward)
        self.server, port = start_server(self.steps, tls=tls)
        self.target = f"127.0.0.1:{port}"

    def stop(self) -> None:
        self.server.stop(None)


@pytest.fixture
def providers():
    started: list[Provider] = []

    def start(tls: SiteTLS, assignment: Assignment) -> Provider:
        started.append(Provider(tls, assignment))
        return started[-1]

    yield start
    for provider in started:
        provider.stop()


@pytest.fixture
def decoded(monkeypatch) -> list[int]:
    calls: list[int] = []
    real = server_module.decode_tensor

    def spy(message):
        calls.append(1)
        return real(message)

    monkeypatch.setattr(server_module, "decode_tensor", spy)
    return calls


def owner_client(target: str, provider_id: str, tls: SiteTLS) -> SplitStepClient:
    return SplitStepClient.connect_tls(target, provider_id, tls, policy=FAST, jitter=lambda cap: 0.0)


def raw_stub(target: str, provider_id: str, credentials: grpc.ChannelCredentials) -> tuple[grpc.Channel, pb_grpc.SplitStepStub]:
    channel = grpc.secure_channel(target, credentials, options=(*CHANNEL_OPTIONS, (TARGET_NAME_OPTION, provider_id)))
    return channel, pb_grpc.SplitStepStub(channel)


def run_batches(client: SplitStepClient, assignment: Assignment) -> list[torch.Tensor]:
    steps = client.attempt(assignment)
    returned = []
    for sequence in range(assignment.work_budget):
        returned.append(steps.forward(sequence, head_output(sequence)))
        returned.append(steps.backward(sequence, backbone_gradient(sequence)))
    return returned


def test_the_assigned_pair_completes_forward_and_backward_over_mtls(providers, site):
    assignment = assignment_for("inst-1", "inst-2")
    provider = providers(site("inst-2"), assignment)
    with owner_client(provider.target, "inst-2", site("inst-1")) as client:
        returned = run_batches(client, assignment)

    assert provider.handled == ["inst-1"] * 4  # the caller's identity came from its certificate
    assert provider.computed == ["forward", "backward"] * 2
    reference = loaded_peer()
    for sequence in range(2):
        assert torch.equal(returned[2 * sequence], reference.forward(f"r{sequence}", head_output(sequence), "3").detach())
        assert torch.equal(returned[2 * sequence + 1], reference.backward(f"r{sequence}", backbone_gradient(sequence), "3"))
    assert fingerprint(compute_peer_state(provider.peer)) == fingerprint(compute_peer_state(reference))


def handshake_case(case: str, certs, rogue) -> tuple[str, SiteTLS | grpc.ChannelCredentials]:
    """The site serving the address the owner dials, and the owner's credentials."""
    owner, rogue_owner = SiteTLS.from_dir(certs, "inst-1"), SiteTLS.from_dir(rogue, "inst-1")
    return {
        "no client certificate": ("inst-2", grpc.ssl_channel_credentials(root_certificates=owner.ca)),
        "owner does not trust the provider's CA": ("inst-2", replace(owner, ca=rogue_owner.ca)),
        "provider does not trust the owner's CA": ("inst-2", replace(rogue_owner, ca=owner.ca)),
        "trusted certificate for the wrong provider": ("inst-3", owner),
    }[case]


@pytest.mark.parametrize(
    "case",
    [
        "no client certificate",
        "owner does not trust the provider's CA",
        "provider does not trust the owner's CA",
        "trusted certificate for the wrong provider",
    ],
)
def test_handshake_failures_never_reach_the_provider_and_stay_within_the_retry_budget(providers, site, certs, rogue, case):
    serving, credentials = handshake_case(case, certs, rogue)
    assignment = assignment_for("inst-1", "inst-2")
    # "wrong provider": the address the owner dials is served by inst-3, with its own trusted certificate
    provider = providers(site(serving), assignment if serving == "inst-2" else replace(assignment, provider_id=serving))

    if isinstance(credentials, SiteTLS):
        client = owner_client(provider.target, "inst-2", credentials)
    else:
        client = SplitStepClient(
            raw_stub(provider.target, "inst-2", credentials)[0], policy=FAST, jitter=lambda cap: 0.0,
            owner_id="inst-1", provider_id="inst-2",
        )  # fmt: skip
    with client, pytest.raises(StepFailed) as caught:
        client.attempt(assignment).forward(0, head_output(0))

    failure = caught.value
    assert failure.status in RETRYABLE and failure.status == Code.UNAVAILABLE
    assert 1 <= failure.sends <= FAST.max_sends  # resent only within the T3.3 budget
    assert (provider.handled, provider.computed) == ([], [])  # no request reached the application


def test_a_trusted_site_that_is_not_the_owner_is_denied_after_one_send(providers, site, decoded):
    assignment = assignment_for("inst-1", "inst-2")
    provider = providers(site("inst-2"), assignment)
    claimed = replace(assignment, owner_id="inst-3")  # inst-3 believes it owns this attempt
    with owner_client(provider.target, "inst-2", site("inst-3")) as client, pytest.raises(StepFailed) as caught:
        client.attempt(claimed).forward(0, head_output(0))

    failure = caught.value
    assert (failure.status, failure.sends, failure.may_have_run) == (Code.PERMISSION_DENIED, 1, False)
    assert provider.handled == ["inst-3"]  # authenticated: the handshake succeeded
    assert provider.outcomes == ["PERMISSION_DENIED"]
    assert (provider.computed, decoded) == ([], [])


def test_another_trusted_site_resending_the_owners_exact_request_gets_no_cached_tensor(providers, site, decoded):
    assignment = assignment_for("inst-1", "inst-2")
    provider = providers(site("inst-2"), assignment)
    request = step_request(assignment, 0, pb.FORWARD, head_output(0))

    owner_channel, owner = raw_stub(provider.target, "inst-2", site("inst-1").channel_credentials())
    other_channel, other = raw_stub(provider.target, "inst-2", site("inst-3").channel_credentials())
    with owner_channel, other_channel:
        original = owner.Forward(request, timeout=10)  # the reply is now cached
        computed, built = list(provider.computed), len(decoded)

        with pytest.raises(grpc.RpcError) as caught:
            other.Forward(resend(request), timeout=10)  # the same bytes from inst-3
        assert caught.value.code() == Code.PERMISSION_DENIED
        assert "inst-3" in caught.value.details()
        assert (provider.computed, len(decoded)) == (computed, built) == (["forward"], 1)

        again = owner.Forward(resend(request), timeout=10)  # the owner still gets its cached reply
    assert again.SerializeToString() == original.SerializeToString()
    assert provider.handled == ["inst-1", "inst-3", "inst-1"]
    assert provider.outcomes == ["OK", "PERMISSION_DENIED", "OK"]


def test_a_site_can_provide_for_one_attempt_and_own_a_later_one(providers, site):
    first = assignment_for("inst-1", "inst-2", task="r1")  # inst-2 provides
    later = assignment_for("inst-2", "inst-3", task="r2")  # inst-2 owns, with the same certificate
    as_provider = providers(site("inst-2"), first)
    with owner_client(as_provider.target, "inst-2", site("inst-1")) as client:
        run_batches(client, first)
    as_owner_target = providers(site("inst-3"), later)
    with owner_client(as_owner_target.target, "inst-3", site("inst-2")) as client:
        run_batches(client, later)

    assert as_provider.handled == ["inst-1"] * 4
    assert as_owner_target.handled == ["inst-2"] * 4
    assert as_owner_target.computed == ["forward", "backward"] * 2


def test_each_end_refuses_an_assignment_for_another_pair_before_sending(site):
    with owner_client("127.0.0.1:9", "inst-2", site("inst-1")) as client:
        with pytest.raises(ValueError, match="provider inst-3"):
            client.attempt(assignment_for("inst-1", "inst-3"))
        with pytest.raises(ValueError, match="owner inst-4"):
            client.attempt(assignment_for("inst-4", "inst-2"))
    with pytest.raises(ValueError, match="assigned to inst-2, not inst-3"):
        SplitStepPeer(site_id="inst-3").open_attempt(assignment_for("inst-1", "inst-2"), loaded_peer(), SCHEMA)
    with pytest.raises(ValueError, match="certificate is for inst-3"):
        start_server(SplitStepPeer(site_id="inst-2"), tls=site("inst-3"))


def test_a_site_bound_provider_without_tls_denies_every_caller():
    assignment = assignment_for("inst-1", "inst-2")
    steps = SplitStepPeer(site_id="inst-2")
    steps.open_attempt(assignment, loaded_peer(), SCHEMA)
    with pytest.raises(StepRejected) as caught:
        steps.handle(step_request(assignment, 0, pb.FORWARD, head_output(0)), pb.FORWARD)
    assert caught.value.code == Code.PERMISSION_DENIED


def test_make_certs_issues_a_distinct_identity_per_site_and_keeps_existing_files(certs, make_certs, tmp_path):
    keys = {site_id: (certs / "sites" / f"{site_id}.key").read_bytes() for site_id in SITES}
    assert len(set(keys.values())) == len(SITES)
    ca = x509.load_pem_x509_certificate((certs / "ca.crt").read_bytes())
    for site_id in SITES:
        cert = x509.load_pem_x509_certificate((certs / "sites" / f"{site_id}.crt").read_bytes())
        names = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
        usages = cert.extensions.get_extension_for_class(x509.ExtendedKeyUsage).value
        assert cert.subject.get_attributes_for_oid(NameOID.COMMON_NAME)[0].value == site_id
        assert names.get_values_for_type(x509.DNSName) == [site_id] and not names.get_values_for_type(x509.IPAddress)
        assert {ExtendedKeyUsageOID.SERVER_AUTH, ExtendedKeyUsageOID.CLIENT_AUTH} <= set(usages)
        assert cert.issuer == ca.subject

    out = make_certs(tmp_path / "grow", "--site", "inst-1")
    before = {name: (out / name).read_bytes() for name in ("ca.crt", "server.crt", "sites/inst-1.key")}
    make_certs(out, "--site", "inst-1", "--site", "inst-2")
    assert {name: (out / name).read_bytes() for name in before} == before  # nothing reissued
    assert (out / "sites" / "inst-2.crt").is_file()
    with pytest.raises(subprocess.CalledProcessError):
        make_certs(out, "--site", "Not_A_Label")
