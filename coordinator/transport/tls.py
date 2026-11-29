"""Per-site mutual TLS for the split-step channel.

Every site has one certificate from the deployment CA (`make_certs.sh --site <id>`), whose only
subject alternative name is `DNS:<site id>`. The certificate says which site is on the other end; the
assignment says which role that site may play for an attempt, because a hospital owns one turn and
provides compute for another.

- The owner dials the provider with the target name set to the assignment's `provider_id`, so the
  handshake fails unless the server's certificate names that provider. No step is sent before it.
- The provider requires a client certificate from the same CA and reads the caller's site id from the
  authenticated connection (`caller_site`); `SplitStepPeer` then checks it against the assignment's
  `owner_id`.
"""

from dataclasses import dataclass
from pathlib import Path

import grpc

TARGET_NAME_OPTION = "grpc.ssl_target_name_override"


@dataclass(frozen=True)
class SiteTLS:
    """One site's certificate, private key and the deployment CA, as PEM bytes."""

    site_id: str
    ca: bytes
    cert: bytes
    key: bytes

    @classmethod
    def from_dir(cls, certs_dir: str | Path, site_id: str) -> "SiteTLS":
        """Read `ca.crt`, `sites/<id>.crt` and `sites/<id>.key` as written by `make_certs.sh`."""
        root = Path(certs_dir)
        return cls(
            site_id,
            (root / "ca.crt").read_bytes(),
            (root / "sites" / f"{site_id}.crt").read_bytes(),
            (root / "sites" / f"{site_id}.key").read_bytes(),
        )

    def server_credentials(self) -> grpc.ServerCredentials:
        return grpc.ssl_server_credentials([(self.key, self.cert)], root_certificates=self.ca, require_client_auth=True)

    def channel_credentials(self) -> grpc.ChannelCredentials:
        return grpc.ssl_channel_credentials(root_certificates=self.ca, private_key=self.key, certificate_chain=self.cert)


def caller_site(context: grpc.ServicerContext) -> str | None:
    """The site id in the caller's verified certificate, or None without TLS or a single DNS name."""
    auth = context.auth_context()
    if auth.get("transport_security_type") != [b"ssl"]:
        return None
    names = auth.get("peer_dns", [])
    return names[0].decode() if len(names) == 1 else None
