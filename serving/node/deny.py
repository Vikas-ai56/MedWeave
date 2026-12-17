"""Read a local SHA-256 deny-list and match it against the authenticated device certificate."""

import hmac
import threading
import time
from collections.abc import Callable
from pathlib import Path

from cryptography import x509
from cryptography.hazmat.primitives import hashes

from serving.gateway.deny import DenyListLoadError, TextSource


class DenyList:
    def __init__(
        self,
        path: Path | None = None,
        *,
        source: TextSource | None = None,
        poll_seconds: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if path is not None and source is not None:
            raise ValueError("choose a deny-list path or source")
        if poll_seconds <= 0:
            raise ValueError("deny-list poll interval must be positive")
        self.path = path
        self.source = source
        self.poll_seconds = poll_seconds
        self.clock = clock
        self.lock = threading.Lock()
        self.last_poll = clock()
        self.text = source.load() if source is not None else None

    def denies(self, certificate_pem: bytes) -> bool:
        if self.path is None and self.source is None:
            return False
        if self.source is None:
            if self.path is None or not self.path.is_file():
                raise FileNotFoundError(f"device deny-list is not a file: {self.path}")
            text = self.path.read_text(encoding="utf-8")
        else:
            text = self.read_source()
        certificate = x509.load_pem_x509_certificate(certificate_pem)
        fingerprint = certificate.fingerprint(hashes.SHA256()).hex()
        denied = {
            line.strip().lower().replace(":", "")
            for line in text.splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        }
        return any(hmac.compare_digest(fingerprint, item) for item in denied)

    def read_source(self) -> str:
        if self.source is None:
            return ""
        if self.clock() - self.last_poll >= self.poll_seconds:
            with self.lock:
                moment = self.clock()
                if moment - self.last_poll >= self.poll_seconds:
                    self.last_poll = moment
                    try:
                        self.text = self.source.load()
                    except DenyListLoadError:
                        pass
        if self.text is None:
            raise DenyListLoadError("device deny-list has no cached value")
        return self.text
