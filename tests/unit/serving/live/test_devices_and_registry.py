"""One certificate per hospital PC, the deny list, and the registry a node follows, over real sockets and certificates:
a blocked PC is refused before any worker is called while another PC of its hospital is served; a newer serving
manifest takes effect while the node runs; an older or unreadable one changes nothing."""

import hashlib

import grpc
import pytest
from cryptography import x509
from cryptography.hazmat.primitives import serialization

from serving.client import Rejected
from serving.node.registry import ManifestFollower


def device_id(certificate_path) -> str:
    certificate = x509.load_pem_x509_certificate(certificate_path.read_bytes())
    return hashlib.sha256(certificate.public_bytes(serialization.Encoding.DER)).hexdigest()


def publish(path, manifest) -> None:
    staged = path.with_suffix(".next")
    staged.write_text(manifest.model_dump_json())
    staged.replace(path)


def image(live_release):
    return {"image": live_release.images[:1]}


def client_for(stack, address, device):
    from serving.client import InferenceClient

    client = InferenceClient(
        release_folder=stack.release.folder,
        site_id="inst-1",
        head="tile",
        tail="tissue-class",
        nodes=[address],
        credentials=stack.credentials("inst-1", device),
    )
    stack.clients.append(client)
    return client


def test_a_blocked_pc_is_refused_while_another_pc_of_its_hospital_is_served(stack, live_release, tmp_path):
    address, recorder, _ = stack.node("node-a")
    blocked, other = client_for(stack, address, "pc-1"), client_for(stack, address, "pc-2")
    path = tmp_path / "serving-manifest.json"
    current = stack.catalog.manifest
    publish(path, current.model_copy(update={
        "version": current.version + 1,
        "denied_devices": frozenset({device_id(stack.credentials("inst-1", "pc-1").certificate)}),
    }))

    assert ManifestFollower(path, stack.catalog).check()
    with pytest.raises(Rejected) as refused:
        blocked.predict(image(live_release))
    served_before = len(recorder.requests)
    prediction = other.predict(image(live_release))

    assert refused.value.code == grpc.StatusCode.PERMISSION_DENIED
    assert served_before == 0
    assert prediction.release_id == live_release.manifest.release_id
    assert len(recorder.requests) == 1


def test_a_newer_manifest_takes_effect_while_the_node_runs_and_an_older_one_does_not(stack, live_release, tmp_path):
    address, _, _ = stack.node("node-a")
    client = client_for(stack, address, "pc-1")
    path = tmp_path / "serving-manifest.json"
    current = stack.catalog.manifest
    [model] = current.models
    withdrawn = model.model_copy(update={"latest": model.latest.model_copy(update={"site_ids": ("inst-2",)})})
    follower = ManifestFollower(path, stack.catalog)

    publish(path, current.model_copy(update={"version": current.version + 1, "models": (withdrawn,)}))
    assert follower.check()
    with pytest.raises(Rejected) as refused:
        client.predict(image(live_release))
    publish(path, current)
    assert not follower.check()

    assert refused.value.code == grpc.StatusCode.PERMISSION_DENIED
    assert stack.catalog.manifest.version == current.version + 1
    assert "older" in follower.skipped


@pytest.mark.parametrize("content", [b"", b"{not json", b'{"version": 0, "models": []}'])
def test_an_unreadable_manifest_keeps_the_last_good_one(stack, tmp_path, content):
    path = tmp_path / "serving-manifest.json"
    path.write_bytes(content)
    before = stack.catalog.manifest
    follower = ManifestFollower(path, stack.catalog)

    assert not follower.check()
    assert stack.catalog.manifest is before
    assert follower.skipped is not None


def test_a_missing_manifest_file_keeps_the_last_good_one(stack, tmp_path):
    before = stack.catalog.manifest
    follower = ManifestFollower(tmp_path / "absent.json", stack.catalog)
    assert not follower.check()
    assert stack.catalog.manifest is before


def test_a_changed_file_that_keeps_its_version_changes_nothing(stack, tmp_path):
    current = stack.catalog.manifest
    path = tmp_path / "serving-manifest.json"
    publish(path, current.model_copy(update={"sites": ()}))
    assert not ManifestFollower(path, stack.catalog).check()
    assert stack.catalog.manifest is current


def hostile_client(stack, address, certificate, key):
    from serving.client import Credentials, InferenceClient

    client = InferenceClient(
        release_folder=stack.release.folder,
        site_id="inst-1",
        head="tile",
        tail="tissue-class",
        nodes=[address],
        credentials=Credentials(stack.authority / "ca.crt", certificate, key),
    )
    stack.clients.append(client)
    return client


@pytest.mark.parametrize(
    ("unit", "sites"),
    [("node", ["inst-1"]), ("peer", ["inst-1"]), ("device", ["inst-1", "inst-2"])],
    ids=["another-unit-named-like-a-site", "peer-named-like-a-site", "device-naming-two-sites"],
)
def test_only_a_device_certificate_naming_exactly_one_site_passes_as_a_hospital(stack, live_release, unit, sites):
    from cryptography.x509.oid import ExtendedKeyUsageOID

    from serving.pki.authority import issue

    address, recorder, _ = stack.node("node-a")
    usage = x509.ExtendedKeyUsage([ExtendedKeyUsageOID.CLIENT_AUTH])
    names = x509.SubjectAlternativeName([x509.DNSName(site) for site in sites])
    certificate, key = issue(stack.authority, f"hostile/{unit}", "pc-9", unit, usage, names)
    with pytest.raises(Rejected) as refused:
        hostile_client(stack, address, certificate, key).predict(image(live_release))
    assert refused.value.code == grpc.StatusCode.UNAUTHENTICATED
    assert not recorder.requests
