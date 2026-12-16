"""The three files a node needs for mutual TLS: the authority's certificate and its own certificate and key."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Tls:
    authority: Path
    certificate: Path
    key: Path
