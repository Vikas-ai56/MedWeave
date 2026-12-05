"""The two scenarios that decide the client: stale-coordinator rejection and watch resume.

Each returns the revisions it saw, timings, and named checks. The fenced write here compares only
the creation revision of the fence key (`CREATE(key) == rev`), the usual etcd election fence. It
exercises the clients; what production writes compare is decided separately for the ControlStore
(T4.1 / C3).
"""

import time
from collections.abc import Callable

from experiments.distributed.etcd_probe.routes import (
    Event,
    LeaderKey,
    Route,
    Watch,
    WatchMessage,
)

TTL = 3  # seconds; above etcd's minimum lease TTL with the default heartbeat and election timeout
EXPIRY_TIMEOUT = 15.0
STEP_TIMEOUT = 5.0


def acquire(route: Route, mode: str, election: bytes, lease: int, value: bytes) -> tuple[LeaderKey, dict]:
    """Take leadership. `record`: one fixed key created only if absent. `campaign`: etcd's Election API."""
    if mode == "campaign":
        leader = route.campaign(election, lease, value, timeout=STEP_TIMEOUT)
        return leader, {"key": leader.key.decode(), "rev": leader.rev}
    txn = route.create_if_absent(election, value, lease)
    read = route.get(election)
    if not txn.succeeded or read.kv is None or read.kv.lease != lease:
        raise RuntimeError(f"record not acquired: {txn} {read}")
    return LeaderKey(election, election, read.kv.create_revision, lease), {
        "key": election.decode(),
        "rev": read.kv.create_revision,
        "txn_revision": txn.revision,
    }


def _wait_for_expiry(route: Route, lease: int, key: bytes) -> dict:
    start = time.monotonic()
    while time.monotonic() - start < EXPIRY_TIMEOUT:
        remaining, _ = route.time_to_live(lease)
        read = route.get(key)
        if remaining == -1 and read.kv is None:
            return {"seconds_after_stop": round(time.monotonic() - start, 2), "observed_at_revision": read.revision}
        time.sleep(0.1)
    raise TimeoutError(f"lease {lease} did not expire within {EXPIRY_TIMEOUT} s")


def stale_coordinator(open_route: Callable[[], Route], mode: str, prefix: bytes) -> dict:
    """A leads and writes, loses its lease, B takes over; A's old fence must not write."""
    election, protected = prefix + b"leader", prefix + b"protected"
    a, b = open_route(), open_route()
    try:
        lease_a, granted = a.grant(TTL)
        granted_at = time.monotonic()
        fence_a, acquired_a = acquire(a, mode, election, lease_a, b"hospital-a")

        keeper = a.start_keepalive(lease_a, interval=TTL / 3)
        time.sleep(max(0.0, 2 * TTL - (time.monotonic() - granted_at)))
        remaining, _ = a.time_to_live(lease_a)
        held_for = time.monotonic() - granted_at
        write_a = a.fenced_put(fence_a.key, fence_a.rev, protected, b"a-1")
        after_a = a.get(protected)

        refreshes = keeper.stop()
        expiry = _wait_for_expiry(a, lease_a, fence_a.key)
        keepalive_after_expiry = a.keepalive_once(lease_a)

        lease_b, _ = b.grant(TTL)
        fence_b, acquired_b = acquire(b, mode, election, lease_b, b"hospital-b")
        holder = b.get(fence_b.key)
        leader_b = b.leader(election) if mode == "campaign" else holder.kv

        stale = a.fenced_put(fence_a.key, fence_a.rev, protected, b"a-stale")  # A's client is still connected
        unchanged = b.get(protected)
        write_b = b.fenced_put(fence_b.key, fence_b.rev, protected, b"b-1")
        final = a.get(protected)
        b.revoke(lease_b)
    finally:
        a.close()
        b.close()

    record = {
        "mode": mode,
        "ttl_requested": TTL,
        "ttl_granted": granted,
        "a": {
            "lease": lease_a,
            "fence": acquired_a,
            "keepalive_ttls": refreshes,
            "held_seconds_at_write": round(held_for, 2),
            "remaining_ttl_at_write": remaining,
            "fenced_write": {"succeeded": write_a.succeeded, "revision": write_a.revision},
            "expiry": expiry,
            "keepalive_ttl_after_expiry": keepalive_after_expiry,
        },
        "b": {
            "lease": lease_b,
            "fence": acquired_b,
            "authoritative_holder": {"lease": holder.kv.lease, "create_revision": holder.kv.create_revision} if holder.kv else None,
            "fenced_write": {"succeeded": write_b.succeeded, "revision": write_b.revision},
        },
        "stale_write": {"succeeded": stale.succeeded, "header_revision": stale.revision},
        "protected": {
            "after_a": [after_a.kv.value.decode(), after_a.kv.mod_revision],
            "after_stale": [unchanged.kv.value.decode(), unchanged.kv.mod_revision, unchanged.revision],
            "final": [final.kv.value.decode(), final.kv.mod_revision],
        },
    }
    record["checks"] = {
        "a_held_past_original_ttl": held_for > granted and remaining > 0,
        "keepalive_restored_full_ttl": bool(refreshes) and set(refreshes) == {granted},
        "a_fenced_write_succeeded": write_a.succeeded and after_a.kv.value == b"a-1",
        "a_lease_expired_and_key_gone": expiry["observed_at_revision"] > write_a.revision,
        "keepalive_after_expiry_reports_ttl_0": keepalive_after_expiry == 0,
        "b_fence_newer_than_a": fence_b.rev > fence_a.rev,
        "b_is_authoritative_holder": holder.kv is not None and holder.kv.lease == lease_b and leader_b.lease == lease_b,
        "stale_compare_failed": not stale.succeeded,
        "protected_unchanged_by_stale_write": (unchanged.kv.value, unchanged.kv.mod_revision) == (b"a-1", after_a.kv.mod_revision)
        and unchanged.revision == stale.revision,
        "b_fenced_write_succeeded": write_b.succeeded and (final.kv.value, final.kv.mod_revision) == (b"b-1", write_b.revision),
    }
    return record


def _events(watch: Watch, count: int) -> tuple[list[Event], list[WatchMessage]]:
    """Read until `count` events arrived or the watch was canceled."""
    events, messages = [], []
    while len(events) < count:
        message = watch.next(STEP_TIMEOUT)
        messages.append(message)
        events.extend(message.events)
        if message.canceled:
            break
    return events, messages


def _pairs(events: list[Event]) -> list[list]:
    return [[event.value.decode(), event.mod_revision] for event in events]


def watch_resume(route: Route, prefix: bytes) -> dict:
    """Disconnect a watch, change the key, resume from last observed revision + 1; then past a compaction."""
    folder, key = prefix + b"watch/", prefix + b"watch/k"
    r0 = route.put(key, b"v0")
    first = route.watch(folder, r0 + 1)
    created = first.next(STEP_TIMEOUT)
    r1 = route.put(key, b"v1")
    seen, _ = _events(first, 1)
    last_seen = seen[-1].mod_revision
    first.close()

    r2, r3 = route.put(key, b"v2"), route.put(key, b"v3")  # while no watch is connected
    resumed = route.watch(folder, last_seen + 1)
    missed, _ = _events(resumed, 2)
    resumed.close()
    after_resume = route.get(key)

    r4 = route.put(key, b"v4")
    route.compact(r4)
    too_old = route.watch(folder, last_seen + 1)
    _, cancel_messages = _events(too_old, 1)
    too_old.close()
    canceled = cancel_messages[-1]
    rebuilt = route.get(key)
    fresh = route.watch(folder, rebuilt.revision + 1)
    r5 = route.put(key, b"v5")
    after_rebuild, _ = _events(fresh, 1)
    fresh.close()

    record = {
        "revisions": {"r0": r0, "r1": r1, "r2": r2, "r3": r3, "r4": r4, "r5": r5},
        "first_watch": {"start_revision": r0 + 1, "created": created.created, "events": _pairs(seen)},
        "last_observed_revision": last_seen,
        "resumed_watch": {"start_revision": last_seen + 1, "events": _pairs(missed)},
        "authoritative_after_resume": [after_resume.kv.value.decode(), after_resume.kv.mod_revision],
        "compacted_at": r4,
        "watch_from_compacted_revision": {
            "start_revision": last_seen + 1,
            "canceled": canceled.canceled,
            "compact_revision": canceled.compact_revision,
            "events": _pairs([e for m in cancel_messages for e in m.events]),
        },
        "rebuild": {"read": [rebuilt.kv.value.decode(), rebuilt.kv.mod_revision, rebuilt.revision], "events": _pairs(after_rebuild)},
    }
    record["checks"] = {
        "first_watch_saw_r1": created.created and _pairs(seen) == [["v1", r1]],
        "resume_delivered_exactly_the_missed_changes": _pairs(missed) == [["v2", r2], ["v3", r3]],
        "authoritative_read_matches_resume": (after_resume.kv.value, after_resume.kv.mod_revision) == (b"v3", r3),
        "compacted_resume_is_canceled_with_compact_revision": canceled.canceled and canceled.compact_revision == r4,
        "rebuild_from_read_then_watch_resumes": (rebuilt.kv.value, rebuilt.kv.mod_revision) == (b"v4", r4)
        and _pairs(after_rebuild) == [["v5", r5]],
    }
    return record
