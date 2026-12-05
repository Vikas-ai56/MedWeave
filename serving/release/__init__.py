"""Operator tool for releases: `assemble` builds `release.json` (02); publish and withdraw come in 06. No torch."""

from serving.release.assemble import ReleaseError, assemble

__all__ = ["ReleaseError", "assemble"]
