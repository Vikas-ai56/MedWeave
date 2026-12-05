"""One storage destination per hospital region, and the local-filesystem backend.

A `RegionStore` is configured for one eligible hospital (`hospital`) and knows its physical identity
(`location()`): the resolved directory for the local backend, the bucket and its AWS region for S3. The
artifact store refuses two destinations with the same hospital label or the same location, so one
physical copy can never count as two regions.
"""

import os
import uuid
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Protocol


@dataclass(frozen=True)
class ObjectInfo:
    key: str
    modified: float  # seconds since the epoch, as the backend reports it


class RegionStore(Protocol):
    hospital: str

    def location(self) -> str: ...

    def put_if_absent(self, key: str, data: bytes) -> bool:
        """Create `key` holding `data` unless it exists. True if this call created it."""
        ...

    def get(self, key: str) -> bytes | None: ...

    def list(self, prefix: str) -> list[ObjectInfo]: ...

    def delete(self, key: str) -> None: ...


class LocalRegionStore:
    """A directory standing in for one hospital region's object store."""

    def __init__(self, root: Path, hospital: str) -> None:
        Path(root).mkdir(parents=True, exist_ok=True)
        self.root, self.hospital = Path(root).resolve(), hospital

    def location(self) -> str:
        return self.root.as_uri()

    def _path(self, key: str) -> Path:
        """Lexical, so it holds while other writers create directories: no absolute keys, no `..`."""
        parts = PurePosixPath(key).parts
        if not parts or PurePosixPath(key).is_absolute() or ".." in parts or "\\" in key or ":" in key:
            raise ValueError(f"key {key!r} escapes the region root")
        return self.root.joinpath(*parts)

    def put_if_absent(self, key: str, data: bytes) -> bool:
        """Write to a temporary file, then hard-link it into place: the link fails if the key exists,
        and a reader never sees a partly written object."""
        final = self._path(key)
        final.parent.mkdir(parents=True, exist_ok=True)
        staging = self.root / ".staging"
        staging.mkdir(exist_ok=True)
        temporary = staging / uuid.uuid4().hex
        try:
            with open(temporary, "wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            try:
                os.link(temporary, final)
            except FileExistsError:
                return False
            return True
        finally:
            temporary.unlink(missing_ok=True)

    def get(self, key: str) -> bytes | None:
        try:
            return self._path(key).read_bytes()
        except FileNotFoundError:
            return None

    def list(self, prefix: str) -> list[ObjectInfo]:
        base = self._path(prefix) if prefix else self.root
        if not base.exists():
            return []
        return sorted(
            (ObjectInfo(path.relative_to(self.root).as_posix(), path.stat().st_mtime) for path in base.rglob("*") if path.is_file()),
            key=lambda info: info.key,
        )

    def delete(self, key: str) -> None:
        self._path(key).unlink(missing_ok=True)
