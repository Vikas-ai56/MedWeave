"""Who is calling a node, read only from the certificate the mutual TLS handshake proved, never from a header.

Every certificate is issued by the inference authority (`serving/pki`), and its organisational unit says what
it is for. A hospital PC's certificate has unit `device`, exactly one DNS name, which is its site id, and a
common name for the PC; the PC's device id is the SHA-256 of the certificate (DER), the value the deny list
holds. A node's certificate for calling its neighbours has unit `peer` and the node's name as its common name.
`device_caller` returns nothing for any other certificate, so a peer or node certificate can never pass as a
hospital whatever its names are, and `peer_caller` returns nothing unless the certificate is a peer
certificate of a configured neighbour. Design: docs/inference/04-gateway-protection.md.
"""

import hashlib

import grpc
from cryptography import x509
from cryptography.hazmat.primitives import serialization
from cryptography.x509.oid import NameOID

from serving.contract.base import FrozenModel

DEVICE_UNIT = "device"
PEER_UNIT = "peer"


class Caller(FrozenModel):
    site_id: str
    device_id: str


def device_caller(context: grpc.ServicerContext) -> Caller | None:
    certificate = proved_certificate(context)
    if certificate is None or units(certificate) != [DEVICE_UNIT]:
        return None
    try:
        names = certificate.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    except x509.ExtensionNotFound:
        return None
    sites = names.get_values_for_type(x509.DNSName)
    if len(sites) != 1 or names.get_values_for_type(x509.IPAddress):
        return None
    der = certificate.public_bytes(serialization.Encoding.DER)
    return Caller(site_id=sites[0], device_id=hashlib.sha256(der).hexdigest())


def peer_caller(context: grpc.ServicerContext, known: frozenset[str]) -> str | None:
    certificate = proved_certificate(context)
    if certificate is None or units(certificate) != [PEER_UNIT]:
        return None
    names = [attribute.value for attribute in certificate.subject.get_attributes_for_oid(NameOID.COMMON_NAME)]
    if len(names) != 1 or names[0] not in known:
        return None
    return str(names[0])


def proved_certificate(context: grpc.ServicerContext) -> x509.Certificate | None:
    pems = context.auth_context().get("x509_pem_cert")
    if not pems or len(pems) != 1:
        return None
    return x509.load_pem_x509_certificate(pems[0])


def units(certificate: x509.Certificate) -> list[str]:
    return [str(unit.value) for unit in certificate.subject.get_attributes_for_oid(NameOID.ORGANIZATIONAL_UNIT_NAME)]
