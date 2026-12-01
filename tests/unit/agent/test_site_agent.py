"""The site agent (T5.5 readiness): who may call what, the wire format, and refusal over real mutual TLS."""

import subprocess
from dataclasses import replace
from types import SimpleNamespace

import grpc
import pytest

from coordinator.agent.client import AgentRefused, RemoteSite
from coordinator.agent.service import LEADER_ONLY, Refused, SiteAgent, serve_agent
from coordinator.agent.wire import (
    WireError,
    frame,
    manifest_of,
    manifest_record,
    result_of,
    result_record,
    unframe,
)
from coordinator.artifacts.regions import LocalRegionStore
from coordinator.control.fence import Fence
from coordinator.control.records import ArtifactManifest, AttemptState, AttemptStatus
from coordinator.engine.manifest import Assignment
from coordinator.session.hospital import OwnerResult, SiteLost
from coordinator.transport.tls import SiteTLS
from split_learning.training import Summary

HOSPITALS = frozenset({"inst-1", "inst-2", "inst-3", "inst-4"})
LEADER = Fence("inst-3", "g1", 2, 10)
ASSIGNMENT = Assignment(
    run_id="run-1", manifest_id="m" * 64, task_id="r1-inst-1", attempt=1, round_number=1, owner_id="inst-1",
    provider_id="inst-2", base_version="0", lease_epoch=2, work_budget=4, sampler_cursor=0, learning_rate=1e-3,
)  # fmt: skip
PARENT = ArtifactManifest("d" * 64, "runs/run-1/manifests/sha256/" + "d" * 64 + ".json", ("inst-1", "inst-2", "inst-3"))


class FakeStore:
    def __init__(self, status: AttemptStatus = AttemptStatus.OPEN, leader: Fence | None = LEADER) -> None:
        self.status, self._leader = status, leader

    def leader(self):
        return self._leader

    def attempt(self, run_id, ref):
        if (run_id, ref.task_id, ref.attempt) != (ASSIGNMENT.run_id, ASSIGNMENT.task_id, ASSIGNMENT.attempt):
            return None
        return AttemptState(ASSIGNMENT, self.status)


def fake_hospital(site: str = "inst-2") -> SimpleNamespace:
    calls: list[tuple] = []
    return SimpleNamespace(
        site_id=site, address="10.0.2.10:7443", calls=calls,
        provide=lambda a, p: calls.append(("provide", a, p)),
        own=lambda a, addr, timeout: OwnerResult(a, "p" * 64, Summary(1.0, 0.5, 4, 16)),
        deliver_update=lambda a: b"update-bytes", reconcile=lambda store: {}, staged_digest=lambda cid: None,
        committed_fingerprint=lambda: "f" * 64,
    )  # fmt: skip


@pytest.fixture
def agent(tmp_path):
    def make(store=None, hospital=None):
        hospital = hospital or fake_hospital()
        return SiteAgent(hospital, store or FakeStore(), LocalRegionStore(tmp_path / "region", hospital.site_id), HOSPITALS)

    return make


def call(agent: SiteAgent, method: str, caller: str | None, header: dict | None = None, body: bytes = b"") -> tuple[dict, bytes]:
    return unframe(agent.handle(method, frame(header or {}, body), caller))


def refused(agent: SiteAgent, method: str, caller: str | None, header: dict | None = None, body: bytes = b"") -> grpc.StatusCode:
    with pytest.raises(Refused) as caught:
        call(agent, method, caller, header, body)
    return caught.value.code


def test_frames_and_records_round_trip_and_malformed_frames_are_refused():
    header, body = unframe(frame({"key": "runs/x"}, b"\x00\x01"))
    assert (header, body) == ({"key": "runs/x"}, b"\x00\x01")
    assert manifest_of(manifest_record(PARENT)) == PARENT
    result = OwnerResult(ASSIGNMENT, "p" * 64, Summary(1.0, 0.5, 4, 16))
    assert result_of(result_record(result)) == result
    for bad in (b"", b"\x00\x00\x00\x09{}", b"\x00\x00\x00\x02[]"):
        with pytest.raises(WireError):
            unframe(bad)


def test_callers_without_a_hospital_certificate_are_refused_everything(agent):
    site = agent()
    for method in site.handlers:
        assert refused(site, method, None) is grpc.StatusCode.PERMISSION_DENIED  # no verified certificate
        assert refused(site, method, "witness-w") is grpc.StatusCode.PERMISSION_DENIED


def test_only_the_live_leader_may_start_work_write_regions_or_take_an_update(agent):
    site = agent()
    for method in LEADER_ONLY:
        assert refused(site, method, "inst-1", {"assignment": ASSIGNMENT.to_dict(), "key": "runs/x"}) is grpc.StatusCode.PERMISSION_DENIED
    assert call(site, "RegionGet", "inst-1", {"key": "runs/run-1/missing"})[0] == {"found": False}  # reads: any hospital
    leaderless = agent(store=FakeStore(leader=None))
    assert refused(leaderless, "Provide", "inst-3", {"assignment": ASSIGNMENT.to_dict()}) is grpc.StatusCode.PERMISSION_DENIED


def test_the_leader_may_start_only_the_recorded_open_assignment_of_its_epoch(agent):
    hospital = fake_hospital()
    site = agent(hospital=hospital)
    header = {"assignment": ASSIGNMENT.to_dict(), "parent": manifest_record(PARENT)}
    assert call(site, "Provide", "inst-3", header) == ({}, b"")
    assert hospital.calls == [("provide", ASSIGNMENT, PARENT)]

    other = {"assignment": replace(ASSIGNMENT, attempt=2).to_dict(), "parent": manifest_record(PARENT)}
    assert refused(site, "Provide", "inst-3", other) is grpc.StatusCode.FAILED_PRECONDITION  # never recorded
    forged = {"assignment": replace(ASSIGNMENT, work_budget=400).to_dict(), "parent": manifest_record(PARENT)}
    assert refused(site, "Provide", "inst-3", forged) is grpc.StatusCode.FAILED_PRECONDITION  # differs from the record
    aborted = agent(store=FakeStore(AttemptStatus.ABORTED), hospital=fake_hospital())
    assert refused(aborted, "Provide", "inst-3", header) is grpc.StatusCode.FAILED_PRECONDITION
    newer = agent(store=FakeStore(leader=replace(LEADER, epoch=3)), hospital=fake_hospital())
    assert refused(newer, "Provide", "inst-3", header) is grpc.StatusCode.FAILED_PRECONDITION  # an older epoch's assignment

    admitted = agent(store=FakeStore(AttemptStatus.ADMITTED), hospital=fake_hospital())
    assert call(admitted, "DeliverUpdate", "inst-3", {"assignment": ASSIGNMENT.to_dict()}) == ({}, b"update-bytes")


def test_region_calls_stay_under_runs_and_round_trip_bytes(agent):
    site = agent()
    for key in ("institutions/inst-2.pt", "runs/../state/x", "runs\\x", ""):
        assert refused(site, "RegionGet", "inst-1", {"key": key}) is grpc.StatusCode.INVALID_ARGUMENT
    assert call(site, "RegionPut", "inst-3", {"key": "runs/run-1/objects/a"}, b"\x00payload")[0] == {"created": True}
    assert call(site, "RegionPut", "inst-3", {"key": "runs/run-1/objects/a"}, b"other")[0] == {"created": False}
    assert call(site, "RegionGet", "inst-4", {"key": "runs/run-1/objects/a"}) == ({"found": True}, b"\x00payload")


@pytest.fixture(scope="module")
def pki(tmp_path_factory, make_certs):
    certs = make_certs(tmp_path_factory.mktemp("certs"), *(a for s in sorted(HOSPITALS) for a in ("--site", s)))
    foreign = tmp_path_factory.mktemp("foreign")  # another CA, as the etcd PKI is
    subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "1", "-subj", "/CN=inst-1",
                    "-addext", "subjectAltName=DNS:inst-1", "-keyout", str(foreign / "k.pem"), "-out", str(foreign / "c.pem")],
                   check=True, capture_output=True)  # fmt: skip
    return certs, foreign


def test_over_mutual_tls_the_certificate_decides(pki, agent):
    certs, foreign = pki
    site = agent()
    server, port = serve_agent(site, SiteTLS.from_dir(certs, "inst-2"), "127.0.0.1:0")
    target = f"127.0.0.1:{port}"
    try:
        assert RemoteSite("inst-2", target, SiteTLS.from_dir(certs, "inst-1")).clock()[1] > 0
        with pytest.raises(AgentRefused) as caught:
            RemoteSite("inst-2", target, SiteTLS.from_dir(certs, "inst-1")).provide(ASSIGNMENT, PARENT)
        assert caught.value.code is grpc.StatusCode.PERMISSION_DENIED  # a hospital, not the leader
        RemoteSite("inst-2", target, SiteTLS.from_dir(certs, "inst-3")).provide(ASSIGNMENT, PARENT)  # the leader
        stranger = SiteTLS("inst-1", (certs / "ca.crt").read_bytes(), (foreign / "c.pem").read_bytes(), (foreign / "k.pem").read_bytes())
        with pytest.raises(SiteLost):
            RemoteSite("inst-2", target, stranger, timeout=5.0).clock()  # the handshake fails: not this CA
    finally:
        server.stop(None)
