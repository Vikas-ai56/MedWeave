"""The PC's request queue on disk: one SQLite file that outlives the process, the PC's restarts and crashes.

A row is one request. It holds a ticket (the request id, kept across every attempt), the site and release
it is for, its class, references to the input files (never the input's bytes, and never a tensor), when
it was made, when it stops being worth answering, how many attempts it has had, when to try next, and
one of four states:

- `pending`: waiting for its next attempt.
- `sending`: claimed by a sender, which holds it until `lease_until`. A sender that dies leaves the row
  to be claimed again when the lease runs out; inference is safe to repeat, so a second attempt costs
  nothing but time.
- `done`: answered; the prediction is kept (as the caller's own JSON) until the caller takes it.
- `failed`: refused, expired or unreadable; the reason is kept until the caller takes it.

Every change is one transaction that is on disk before the call returns (WAL with `synchronous=FULL`), and
claiming a row is atomic, so several senders, in this process or others on the PC, never take the same
row. The file and its journal are readable by their owner only. Design: docs/inference/05-client-queue.md.
"""

import json
import os
import sqlite3
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from serving.contract import RANK, RequestClass

PENDING, SENDING, DONE, FAILED = "pending", "sending", "done", "failed"
FINISHED = (DONE, FAILED)

SCHEMA = """
CREATE TABLE IF NOT EXISTS requests (
    ticket TEXT PRIMARY KEY,
    site_id TEXT NOT NULL,
    release_id TEXT NOT NULL,
    request_class TEXT NOT NULL,
    class_rank INTEGER NOT NULL,
    inputs TEXT NOT NULL,
    created_at REAL NOT NULL,
    valid_until REAL NOT NULL,
    state TEXT NOT NULL,
    attempts INTEGER NOT NULL DEFAULT 0,
    next_try REAL NOT NULL,
    lease_until REAL NOT NULL DEFAULT 0,
    reason TEXT,
    result TEXT,
    finished_at REAL
);
CREATE INDEX IF NOT EXISTS requests_due ON requests (site_id, release_id, state, class_rank, created_at);
"""


@dataclass(frozen=True)
class Row:
    ticket: str
    site_id: str
    release_id: str
    request_class: RequestClass
    inputs: dict[str, str]
    created_at: float
    valid_until: float
    state: str
    attempts: int
    next_try: float
    lease_until: float
    reason: str | None
    result: str | None
    finished_at: float | None


class Store:
    def __init__(self, path: Path, clock: Callable[[], float] = time.time) -> None:
        self.path = path
        self.clock = clock
        self.local = threading.local()
        path.parent.mkdir(parents=True, exist_ok=True)
        os.close(os.open(path, os.O_CREAT | os.O_RDWR, 0o600))
        connection = self.connection()
        connection.execute("PRAGMA journal_mode=WAL")
        connection.executescript(SCHEMA)

    def connection(self) -> sqlite3.Connection:
        connection = getattr(self.local, "connection", None)
        if connection is None:
            connection = sqlite3.connect(self.path, timeout=30, isolation_level=None)
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA synchronous=FULL")
            connection.execute("PRAGMA secure_delete=ON")
            self.local.connection = connection
        return connection

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        connection = self.connection()
        connection.execute("BEGIN IMMEDIATE")
        try:
            yield connection
        except BaseException:
            connection.execute("ROLLBACK")
            raise
        connection.execute("COMMIT")

    def add(
        self,
        ticket: str,
        site_id: str,
        release_id: str,
        request_class: RequestClass,
        inputs: dict[str, str],
        valid_for: float,
    ) -> None:
        now = self.clock()
        with self.transaction() as database:
            database.execute(
                "INSERT INTO requests (ticket, site_id, release_id, request_class, class_rank, inputs, created_at,"
                " valid_until, state, next_try) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    ticket,
                    site_id,
                    release_id,
                    request_class.value,
                    RANK[request_class],
                    json.dumps(inputs),
                    now,
                    now + valid_for,
                    PENDING,
                    now,
                ),
            )

    def claim(self, site_id: str, release_id: str, lease: float) -> Row | None:
        now = self.clock()
        with self.transaction() as database:
            found = database.execute(
                "SELECT * FROM requests WHERE site_id = ? AND release_id = ? AND valid_until > ?"
                " AND ((state = ? AND next_try <= ?) OR (state = ? AND lease_until <= ?))"
                " ORDER BY class_rank, created_at LIMIT 1",
                (site_id, release_id, now, PENDING, now, SENDING, now),
            ).fetchone()
            if found is None:
                return None
            database.execute(
                "UPDATE requests SET state = ?, attempts = attempts + 1, lease_until = ? WHERE ticket = ?",
                (SENDING, now + lease, found["ticket"]),
            )
            return row_of(database.execute("SELECT * FROM requests WHERE ticket = ?", (found["ticket"],)).fetchone())

    def retry(self, ticket: str, next_try: float, reason: str | None = None) -> None:
        with self.transaction() as database:
            database.execute(
                "UPDATE requests SET state = ?, next_try = ?, reason = ? WHERE ticket = ? AND state = ?",
                (PENDING, next_try, reason, ticket, SENDING),
            )

    def switch_release(self, site_id: str, old_release: str, new_release: str) -> int:
        """Retarget uncompleted rows so their next attempt runs the newly selected Head and Backbone."""
        now = self.clock()
        with self.transaction() as database:
            changed = database.execute(
                "UPDATE requests SET release_id = ?, next_try = CASE WHEN state = ? THEN ? ELSE next_try END"
                " WHERE site_id = ? AND release_id = ? AND state IN (?, ?)",
                (new_release, PENDING, now, site_id, old_release, PENDING, SENDING),
            )
            return changed.rowcount

    def finish(self, ticket: str, result: str) -> None:
        with self.transaction() as database:
            database.execute(
                "UPDATE requests SET state = ?, result = ?, reason = NULL, finished_at = ? WHERE ticket = ?"
                " AND state NOT IN (?, ?)",
                (DONE, result, self.clock(), ticket, DONE, FAILED),
            )

    def fail(self, ticket: str, reason: str) -> bool:
        with self.transaction() as database:
            changed = database.execute(
                "UPDATE requests SET state = ?, reason = ?, finished_at = ? WHERE ticket = ? AND state NOT IN (?, ?)",
                (FAILED, reason, self.clock(), ticket, DONE, FAILED),
            )
            return changed.rowcount == 1

    def expire(self) -> list[Row]:
        now = self.clock()
        with self.transaction() as database:
            late = [
                row_of(found)
                for found in database.execute(
                    "SELECT * FROM requests WHERE valid_until <= ? AND state IN (?, ?)"
                    " AND NOT (state = ? AND lease_until > ?)",
                    (now, PENDING, SENDING, SENDING, now),
                )
            ]
            for row in late:
                database.execute(
                    "UPDATE requests SET state = ?, reason = ?, finished_at = ? WHERE ticket = ?",
                    (FAILED, "expired: no node answered before the request stopped being worth answering", now, row.ticket),
                )
            return late

    def get(self, ticket: str) -> Row | None:
        found = self.connection().execute("SELECT * FROM requests WHERE ticket = ?", (ticket,)).fetchone()
        return None if found is None else row_of(found)

    def take(self, ticket: str) -> Row | None:
        """Hand over a finished row and forget it; an unfinished row stays where it is."""
        with self.transaction() as database:
            found = database.execute(
                "SELECT * FROM requests WHERE ticket = ? AND state IN (?, ?)", (ticket, DONE, FAILED)
            ).fetchone()
            if found is None:
                return None
            database.execute("DELETE FROM requests WHERE ticket = ?", (ticket,))
            return row_of(found)

    def tickets(self, site_id: str, release_ids: str | set[str]) -> list[str]:
        releases = {release_ids} if isinstance(release_ids, str) else release_ids
        if not releases:
            return []
        placeholders = ",".join("?" for _ in releases)
        found = self.connection().execute(
            f"SELECT ticket FROM requests WHERE site_id = ? AND release_id IN ({placeholders}) ORDER BY created_at",
            (site_id, *sorted(releases)),
        )
        return [row["ticket"] for row in found]

    def next_due(self, site_id: str, release_id: str) -> float | None:
        found = self.connection().execute(
            "SELECT MIN(CASE WHEN state = ? THEN next_try ELSE lease_until END) AS due FROM requests"
            " WHERE site_id = ? AND release_id = ? AND state IN (?, ?)",
            (PENDING, site_id, release_id, PENDING, SENDING),
        ).fetchone()
        return None if found is None else found["due"]

    def purge(self, keep: float) -> int:
        with self.transaction() as database:
            return database.execute(
                "DELETE FROM requests WHERE state IN (?, ?) AND finished_at <= ?", (DONE, FAILED, self.clock() - keep)
            ).rowcount

    def counts(self) -> dict[str, int]:
        found = self.connection().execute("SELECT state, COUNT(*) AS n FROM requests GROUP BY state")
        return {row["state"]: row["n"] for row in found}

    def close(self) -> None:
        connection = getattr(self.local, "connection", None)
        if connection is not None:
            connection.close()
            self.local.connection = None


def row_of(found: sqlite3.Row) -> Row:
    return Row(
        ticket=found["ticket"],
        site_id=found["site_id"],
        release_id=found["release_id"],
        request_class=RequestClass(found["request_class"]),
        inputs=json.loads(found["inputs"]),
        created_at=found["created_at"],
        valid_until=found["valid_until"],
        state=found["state"],
        attempts=found["attempts"],
        next_try=found["next_try"],
        lease_until=found["lease_until"],
        reason=found["reason"],
        result=found["result"],
        finished_at=found["finished_at"],
    )
