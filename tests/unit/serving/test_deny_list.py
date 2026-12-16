from cryptography import x509
from cryptography.hazmat.primitives import hashes

from serving.gateway.deny import DenyListLoadError
from serving.node.deny import DenyList
from serving.pki import create_authority, issue_device


def test_deny_list_matches_certificate_fingerprint_and_reloads(tmp_path):
    create_authority(tmp_path / "pki")
    certificate_path, _ = issue_device(tmp_path / "pki", "inst-1")
    certificate = x509.load_pem_x509_certificate(certificate_path.read_bytes())
    fingerprint = certificate.fingerprint(hashes.SHA256()).hex()
    deny_path = tmp_path / "deny.txt"
    deny_path.write_text("# lost device\n", encoding="utf-8")
    denied = DenyList(deny_path)
    assert not denied.denies(certificate_path.read_bytes())
    deny_path.write_text(f"{fingerprint[:32]}:{fingerprint[32:]}\n", encoding="utf-8")
    assert denied.denies(certificate_path.read_bytes())


def test_configured_but_missing_deny_list_fails_closed(tmp_path):
    try:
        DenyList(tmp_path / "missing.txt").denies(b"certificate")
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("missing deny-list should stop serving rather than allow every device")


def test_polling_deny_list_applies_updates_and_keeps_last_good_value(tmp_path):
    class Source:
        text = ""

        def load(self):
            if isinstance(self.text, Exception):
                raise self.text
            return self.text

    create_authority(tmp_path / "pki")
    certificate_path, _ = issue_device(tmp_path / "pki", "inst-1")
    certificate = x509.load_pem_x509_certificate(certificate_path.read_bytes())
    fingerprint = certificate.fingerprint(hashes.SHA256()).hex()
    source, clock = Source(), [0.0]
    denied = DenyList(source=source, poll_seconds=30, clock=lambda: clock[0])
    assert not denied.denies(certificate_path.read_bytes())

    source.text = fingerprint
    clock[0] = 30.0
    assert denied.denies(certificate_path.read_bytes())
    source.text = DenyListLoadError("SSM unavailable")
    clock[0] = 60.0
    assert denied.denies(certificate_path.read_bytes())
