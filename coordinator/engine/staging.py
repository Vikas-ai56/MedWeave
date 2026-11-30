"""An institution's private checkpoint lifecycle: stage, then promote or discard on the outcome.

The committed checkpoint (`Site.checkpoint`) is what the institution trains and
evaluates from. A finished owner turn does not touch it: its Head, Tail and
optimizer state are staged under the contribution id (`run/task/attempt`) in
`<state>/institutions/pending/<institution>/`. Only the authoritative outcome of
that contribution decides what happens next:

- committed: promote the pending state to the committed checkpoint, recording the
  contribution and the Backbone version it belongs to;
- aborted: discard it;
- unknown (no evidence yet, e.g. after a timeout): keep it and decide later.

Every promotion also keeps a copy in `<state>/institutions/archive/<institution>/`, named by the
contribution id: the site's own backup of each committed private state, used to roll back after the
control history is restored from an earlier snapshot (C6). `quarantine` moves a file aside instead of
deleting it, for state that a restored history does not contain.

Every file is written to a temporary name and moved into place with `os.replace`,
so a crash leaves either the old or the new file, never a half-written one.
Promotion is safe to repeat: a crash between replacing the committed checkpoint
and removing the pending file is finished by the next `recover`. A promotion
whose Backbone version is not newer than the committed checkpoint's is refused,
so a late outcome for an old attempt can never overwrite newer state.

The outcome comes from an `OutcomeSource`. `ManagerOutcomes` reads it from the
coordinator's Backbone commit records: a contribution trained from version B is
committed if version B + 1 names it, aborted if B + 1 names other work (a commit
only succeeds on the latest version, so it can never be accepted), and unknown
while B + 1 does not exist.
"""

import os
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol
from urllib.parse import quote

import torch

from coordinator.checkpoint_manager.manager import CheckpointManager
from split_learning.checkpoint import institution_state, read_checkpoint
from split_learning.institution import Institution

if TYPE_CHECKING:
    from coordinator.engine.handlers import Site

INSTITUTION_KEYS = ("institution_id", "optimizer", "head", "tail", "head_optimizer", "tail_optimizer")
PENDING_KEYS = (*INSTITUTION_KEYS, "contribution_id", "base_version")


class OutcomeKind(StrEnum):
    COMMITTED = "committed"
    ABORTED = "aborted"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class Outcome:
    kind: OutcomeKind
    version: int | None = None  # the Backbone version a committed contribution produced

    def __post_init__(self) -> None:
        if (self.kind is OutcomeKind.COMMITTED) != (self.version is not None):
            raise ValueError("a committed outcome needs its Backbone version, and only a committed one has it")


ABORTED = Outcome(OutcomeKind.ABORTED)
UNKNOWN = Outcome(OutcomeKind.UNKNOWN)


def committed(version: int) -> Outcome:
    return Outcome(OutcomeKind.COMMITTED, version)


class OutcomeSource(Protocol):
    def outcome(self, contribution_id: str, base_version: str) -> Outcome: ...


class ManagerOutcomes:
    """Outcomes from the coordinator's Backbone commit records."""

    def __init__(self, manager: CheckpointManager) -> None:
        self.manager = manager

    def outcome(self, contribution_id: str, base_version: str) -> Outcome:
        next_version = int(base_version) + 1
        if self.manager.latest_version is None or self.manager.latest_version < next_version:
            return UNKNOWN
        record = self.manager.commit_record(next_version)
        if record is not None and record.get("contribution_id") == contribution_id:
            return committed(next_version)
        return ABORTED


class Settlement(StrEnum):
    PROMOTED = "promoted"
    ALREADY_PROMOTED = "already_promoted"  # a repeated settlement or a recovery after a crash mid-promotion
    SUPERSEDED = "superseded"  # committed, but the checkpoint already holds a newer version: discarded
    DISCARDED = "discarded"
    KEPT = "kept"  # outcome unknown
    MISSING = "missing"  # nothing staged under this id and the checkpoint is not from it


@dataclass(frozen=True)
class Pending:
    contribution_id: str
    base_version: str
    path: Path


@dataclass(frozen=True)
class CommittedFrom:
    contribution_id: str | None
    version: int | None


class InstitutionCheckpoints:
    def __init__(self, site: "Site") -> None:
        self.site = site
        self.committed_path = site.checkpoint
        self.pending_dir = site.state_dir / "institutions" / "pending" / site.institution_id
        self.archive_dir = site.state_dir / "institutions" / "archive" / site.institution_id
        self.quarantine_dir = site.state_dir / "institutions" / "quarantine" / site.institution_id

    def stage(self, contribution_id: str, base_version: str, institution: Institution) -> Pending:
        """Save the institution's state as pending for this contribution; the committed checkpoint is untouched."""
        if institution.institution_id != self.site.institution_id:
            raise ValueError(f"{institution.institution_id} cannot stage into {self.site.institution_id}'s state")
        path = self._pending_path(contribution_id)
        state = {**institution_state(institution), "contribution_id": contribution_id, "base_version": base_version}
        _write_atomically(path, state)
        return Pending(contribution_id, base_version, path)

    def pending(self) -> list[Pending]:
        if not self.pending_dir.exists():
            return []
        found = []
        for path in sorted(self.pending_dir.rglob("*.pt")):
            checkpoint = read_checkpoint(path, PENDING_KEYS)
            found.append(Pending(str(checkpoint["contribution_id"]), str(checkpoint["base_version"]), path))
        return found

    def find(self, contribution_id: str) -> Pending | None:
        path = self._pending_path(contribution_id)
        if not path.exists():
            return None
        checkpoint = read_checkpoint(path, PENDING_KEYS)
        return Pending(contribution_id, str(checkpoint["base_version"]), path)

    def committed_from(self) -> CommittedFrom:
        """Which contribution and Backbone version the committed checkpoint was promoted from."""
        if not self.committed_path.exists():
            return CommittedFrom(None, None)
        checkpoint = read_checkpoint(self.committed_path, INSTITUTION_KEYS)
        version = checkpoint.get("committed_version")
        return CommittedFrom(checkpoint.get("contribution_id"), None if version is None else int(version))

    def settle(self, contribution_id: str, outcome: Outcome) -> Settlement:
        """Apply the outcome of one contribution. Repeating a settlement is safe."""
        current = self.committed_from()
        pending = self.find(contribution_id)
        if outcome.kind is OutcomeKind.UNKNOWN:
            return Settlement.KEPT if pending is not None else Settlement.MISSING
        if outcome.kind is OutcomeKind.ABORTED:
            if pending is None:
                return Settlement.MISSING
            pending.path.unlink()
            return Settlement.DISCARDED

        if current.contribution_id == contribution_id and current.version == outcome.version:
            if pending is not None:
                pending.path.unlink()  # crashed after promoting, before removing the pending file
            return Settlement.ALREADY_PROMOTED
        if pending is None:
            return Settlement.MISSING
        if current.version is not None and outcome.version <= current.version:
            pending.path.unlink()
            return Settlement.SUPERSEDED
        promoted = {**read_checkpoint(pending.path, PENDING_KEYS), "committed_version": outcome.version}
        _write_atomically(self._contribution_path(self.archive_dir, contribution_id), promoted)
        _write_atomically(self.committed_path, promoted)
        pending.path.unlink()
        return Settlement.PROMOTED

    def recover(self, outcomes: OutcomeSource) -> dict[str, Settlement]:
        """Settle every pending contribution from the authoritative outcomes; safe to run again."""
        leftovers = list(self.committed_path.parent.glob(f"{self.committed_path.name}.*.tmp"))
        for directory in (self.pending_dir, self.archive_dir):
            if directory.exists():
                leftovers += directory.rglob("*.tmp")
        for leftover in leftovers:  # temporary files of writes a crash interrupted
            leftover.unlink()
        return {
            pending.contribution_id: self.settle(
                pending.contribution_id, outcomes.outcome(pending.contribution_id, pending.base_version)
            )
            for pending in self.pending()
        }

    def archived(self) -> list[Path]:
        """Every promoted private state this site kept, oldest contribution id first."""
        return sorted(self.archive_dir.rglob("*.pt")) if self.archive_dir.exists() else []

    def quarantine(self, path: Path) -> Path:
        """Move a committed, pending or archived file aside, keeping it for inspection; never deleted."""
        base = self.site.state_dir / "institutions"
        target = self.quarantine_dir / path.relative_to(base)
        target.parent.mkdir(parents=True, exist_ok=True)
        os.replace(path, target)
        return target

    def reinstate(self, archived: Path) -> None:
        """Make an archived private state the committed checkpoint again (a rollback)."""
        _write_atomically(self.committed_path, read_checkpoint(archived, (*INSTITUTION_KEYS, "contribution_id", "committed_version")))

    def _pending_path(self, contribution_id: str) -> Path:
        return self._contribution_path(self.pending_dir, contribution_id)

    def _contribution_path(self, directory: Path, contribution_id: str) -> Path:
        parts = contribution_id.split("/")
        if not contribution_id or any(part in ("", ".", "..") for part in parts):
            raise ValueError(f"invalid contribution id {contribution_id!r}")
        *directories, name = (quote(part, safe="") for part in parts)
        return directory.joinpath(*directories, f"{name}.pt")


def _write_atomically(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)
