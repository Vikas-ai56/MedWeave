"""Mutual TLS for the etcd client API (T5.5 readiness).

The etcd PKI is separate from the split-step one (`infra/pki/make_etcd_certs.sh`): its own CA, a member
pair per voter (peer and client serving) and a client pair per hospital. A hospital's split-step
certificate therefore cannot open etcd, and the witness's member certificate cannot open a hospital's
agent or split-step port. Without `EtcdTLS` the channel is plaintext, which the local loopback
harnesses use.
"""

from dataclasses import dataclass
from pathlib import Path

import grpc

TARGET_NAME_OPTION = "grpc.ssl_target_name_override"


@dataclass(frozen=True)
class EtcdTLS:
    ca: bytes
    cert: bytes
    key: bytes
    server_name: str | None = None  # the member name to verify when the endpoint is an address it does not carry

    @classmethod
    def from_dir(cls, etcd_dir: str | Path, client: str, server_name: str | None = None) -> "EtcdTLS":
        """`ca.crt`, `clients/<client>.crt` and `clients/<client>.key` as `make_etcd_certs.sh` writes them."""
        root = Path(etcd_dir)
        return cls((root / "ca.crt").read_bytes(), (root / "clients" / f"{client}.crt").read_bytes(),
                   (root / "clients" / f"{client}.key").read_bytes(), server_name)  # fmt: skip


def etcd_channel(endpoint: str, tls: EtcdTLS | None = None) -> grpc.Channel:
    if tls is None:
        return grpc.insecure_channel(endpoint)
    credentials = grpc.ssl_channel_credentials(root_certificates=tls.ca, private_key=tls.key, certificate_chain=tls.cert)
    options = [(TARGET_NAME_OPTION, tls.server_name)] if tls.server_name else []
    return grpc.secure_channel(endpoint, credentials, options=options)
