"""The release registry a node follows: its serving manifest file, read again every few seconds while it runs.

A newer manifest (a higher `version`) replaces the catalog's in one step, so a new release, a withdrawn one, a
changed entitlement or a newly blocked PC takes effect without restarting the node. A file that cannot be read
or parsed, or whose version is not higher, changes nothing: the node keeps serving the last good manifest and
the follower remembers why the file was skipped. MedWeave publishes a manifest by writing a new file and
renaming it over the old one, so a node never reads half a file. Design: docs/inference/06-release-lifecycle.md.
"""

import logging
import threading
from pathlib import Path

from pydantic import ValidationError

from serving.contract import ServingManifest
from serving.node.catalog import Catalog

log = logging.getLogger(__name__)
DEFAULT_INTERVAL = 5.0


class ManifestFollower:
    def __init__(self, path: Path, catalog: Catalog, interval: float = DEFAULT_INTERVAL) -> None:
        self.path = path
        self.catalog = catalog
        self.interval = interval
        self.skipped: str | None = None
        self.stopped = threading.Event()
        self.thread = threading.Thread(target=self.follow, name="manifest-follower", daemon=True)

    def start(self) -> None:
        self.thread.start()

    def close(self) -> None:
        self.stopped.set()
        self.thread.join()

    def follow(self) -> None:
        while not self.stopped.wait(self.interval):
            self.check()

    def check(self) -> bool:
        try:
            manifest = ServingManifest.model_validate_json(self.path.read_bytes())
        except (OSError, ValidationError) as error:
            return self.skip(f"cannot use {self.path}: {type(error).__name__}")
        current = self.catalog.manifest.version
        if manifest.version <= current:
            if manifest.version < current:
                return self.skip(f"{self.path} holds version {manifest.version}, older than {current}")
            self.skipped = None
            return False
        self.catalog.manifest = manifest
        self.skipped = None
        log.info("serving manifest version %d in use (was %d)", manifest.version, current)
        return True

    def skip(self, reason: str) -> bool:
        if reason != self.skipped:
            log.warning("%s; keeping version %d", reason, self.catalog.manifest.version)
        self.skipped = reason
        return False
