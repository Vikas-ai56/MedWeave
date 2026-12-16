"""The inference authority issues certificates a hospital device and a node cannot swap, and keeps keys private."""

import os
import stat

import pytest
from cryptography import x509
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

from serving.pki import PkiError, create_authority, issue_device, issue_node


@pytest.fixture
def authority(tmp_path):
    create_authority(tmp_path)
    return tmp_path


def load(path):
    return x509.load_pem_x509_certificate(path.read_bytes())


def common_name(certificate):
    return certificate.subject.get_attributes_for_oid(NameOID.COMMON_NAME)[0].value


def test_a_device_certificate_names_its_site_and_may_only_authenticate_a_client(authority):
    certificate_path, _ = issue_device(authority, "inst-1", "device-a")
    certificate = load(certificate_path)
    usage = certificate.extensions.get_extension_for_class(x509.ExtendedKeyUsage).value
    names = certificate.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    units = certificate.subject.get_attributes_for_oid(NameOID.ORGANIZATIONAL_UNIT_NAME)
    assert common_name(certificate) == "device-a"
    assert names.get_values_for_type(x509.DNSName) == ["inst-1"]
    assert [unit.value for unit in units] == ["device"]
    assert list(usage) == [ExtendedKeyUsageOID.CLIENT_AUTH]
    assert certificate.issuer == load(authority / "ca.crt").subject


def test_a_node_certificate_may_only_authenticate_a_server_and_lists_its_hosts(authority):
    certificate_path, _ = issue_node(authority, "node-a", ["localhost", "127.0.0.1"])
    certificate = load(certificate_path)
    usage = certificate.extensions.get_extension_for_class(x509.ExtendedKeyUsage).value
    names = certificate.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    assert list(usage) == [ExtendedKeyUsageOID.SERVER_AUTH]
    assert names.get_values_for_type(x509.DNSName) == ["localhost"]
    assert [str(address) for address in names.get_values_for_type(x509.IPAddress)] == ["127.0.0.1"]


@pytest.mark.skipif(os.name != "posix", reason="Unix mode bits do not describe Windows ACLs")
def test_private_keys_are_readable_by_their_owner_only(authority):
    _, key_path = issue_device(authority, "inst-1")
    for path in (authority / "ca.key", key_path):
        assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_an_authority_is_never_overwritten(authority):
    with pytest.raises(PkiError, match="already holds"):
        create_authority(authority)


@pytest.mark.parametrize("name", ["", "Inst-1", "inst_1", "inst 1", "-inst", "a" * 64])
def test_site_names_that_are_not_plain_are_refused(authority, name):
    with pytest.raises(PkiError):
        issue_device(authority, name)


def test_a_node_needs_a_host(authority):
    with pytest.raises(PkiError, match="at least one host"):
        issue_node(authority, "node-a", [])
