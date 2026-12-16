"""A certificate authority used only for inference, and the certificates it issues.

Each certificate's organisational unit says what it is for, and nodes read identity only from that and the
names below (`serving/node/identity.py`):
- **device**, one per hospital PC: common name the PC's name, exactly one DNS name, the hospital's site id; it
  may only authenticate a client. Its SHA-256 is the PC's device id, which the deny list holds, so one lost
  PC can be shut out without touching the others at its hospital. Written to `devices/<site>/<pc>.crt`.
- **node**: a server certificate listing the node's host names and addresses, so a node's key can never
  pass as a hospital.
- **peer**: the client certificate a node shows when it calls a neighbour; its unit is never a hospital's.
Training certificates come from another authority and do not open this service. Keys are ECDSA P-256 and
are written readable by their owner only.
"""

import ipaddress
import re
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

AUTHORITY_YEARS = 10
LEAF_DAYS = 365
BACKDATE = timedelta(minutes=5)
NAME_PATTERN = re.compile(r"^[a-z0-9][a-z0-9-]{0,62}$")
ORGANISATION = "medweave-inference"


class PkiError(ValueError):
    pass


def create_authority(folder: Path) -> None:
    if (folder / "ca.crt").exists() or (folder / "ca.key").exists():
        raise PkiError(f"{folder} already holds an authority")
    key = ec.generate_private_key(ec.SECP256R1())
    name = subject("medweave-inference-ca", "authority")
    now = datetime.now(UTC)
    certificate = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - BACKDATE)
        .not_valid_after(now + timedelta(days=365 * AUTHORITY_YEARS))
        .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
        .add_extension(
            x509.KeyUsage(
                digital_signature=True,
                key_cert_sign=True,
                crl_sign=True,
                content_commitment=False,
                key_encipherment=False,
                data_encipherment=False,
                key_agreement=False,
                encipher_only=False,
                decipher_only=False,
            ),
            critical=True,
        )
        .sign(key, hashes.SHA256())
    )
    folder.mkdir(parents=True, exist_ok=True)
    write_key(folder / "ca.key", key)
    (folder / "ca.crt").write_bytes(certificate.public_bytes(serialization.Encoding.PEM))


def issue_node(authority: Path, node_name: str, hosts: Sequence[str]) -> tuple[Path, Path]:
    check_name(node_name)
    if not hosts:
        raise PkiError("a node certificate needs at least one host name or address")
    usage = x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH])
    names = x509.SubjectAlternativeName([general_name(host) for host in hosts])
    return issue(authority, "nodes", node_name, "node", usage, names)


def issue_peer(authority: Path, node_name: str) -> tuple[Path, Path]:
    check_name(node_name)
    usage = x509.ExtendedKeyUsage([ExtendedKeyUsageOID.CLIENT_AUTH])
    return issue(authority, "peers", node_name, "peer", usage, None)


def issue_device(authority: Path, site_id: str, device_name: str) -> tuple[Path, Path]:
    check_name(site_id)
    check_name(device_name)
    usage = x509.ExtendedKeyUsage([ExtendedKeyUsageOID.CLIENT_AUTH])
    names = x509.SubjectAlternativeName([x509.DNSName(site_id)])
    return issue(authority, f"devices/{site_id}", device_name, "device", usage, names)


def issue(
    authority: Path,
    folder: str,
    common_name: str,
    unit: str,
    usage: x509.ExtendedKeyUsage,
    names: x509.SubjectAlternativeName | None,
) -> tuple[Path, Path]:
    ca_certificate = x509.load_pem_x509_certificate((authority / "ca.crt").read_bytes())
    ca_key = serialization.load_pem_private_key((authority / "ca.key").read_bytes(), password=None)
    key = ec.generate_private_key(ec.SECP256R1())
    now = datetime.now(UTC)
    builder = (
        x509.CertificateBuilder()
        .subject_name(subject(common_name, unit))
        .issuer_name(ca_certificate.subject)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - BACKDATE)
        .not_valid_after(now + timedelta(days=LEAF_DAYS))
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(x509.ExtendedKeyUsage(list(usage)), critical=False)
    )
    if names is not None:
        builder = builder.add_extension(names, critical=False)
    certificate = builder.sign(ca_key, hashes.SHA256())
    target = authority / folder
    target.mkdir(parents=True, exist_ok=True)
    certificate_path, key_path = target / f"{common_name}.crt", target / f"{common_name}.key"
    write_key(key_path, key)
    certificate_path.write_bytes(certificate.public_bytes(serialization.Encoding.PEM))
    return certificate_path, key_path


def subject(common_name: str, unit: str) -> x509.Name:
    return x509.Name(
        [
            x509.NameAttribute(NameOID.ORGANIZATION_NAME, ORGANISATION),
            x509.NameAttribute(NameOID.ORGANIZATIONAL_UNIT_NAME, unit),
            x509.NameAttribute(NameOID.COMMON_NAME, common_name),
        ]
    )


def general_name(host: str) -> x509.GeneralName:
    try:
        return x509.IPAddress(ipaddress.ip_address(host))
    except ValueError:
        return x509.DNSName(host)


def check_name(name: str) -> None:
    if not NAME_PATTERN.match(name):
        raise PkiError(f"{name!r} must be lower-case letters, digits and hyphens, at most 63 characters")


def write_key(path: Path, key: ec.EllipticCurvePrivateKey) -> None:
    pem = key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
    )
    path.touch(mode=0o600)
    path.write_bytes(pem)
