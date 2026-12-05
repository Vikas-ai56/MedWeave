"""C2 acceptance: five voters, a leader change with two voters down, and recovery on original data.

This shows etcd's own quorum behaviour on loopback. MedWeave coordinator failover (C3 / C5) and
model publication (three artifact regions plus a cohort) have their own gates.
"""

import time
import uuid
from collections.abc import Callable, Sequence

import grpc

from experiments.distributed.etcd_cluster.client import MemberClient, Status
from experiments.distributed.etcd_cluster.cluster import VOTERS, Cluster

POLL = 0.05
LEASE_TTL = 60
RECOVERY_TIMEOUT = 30.0


def hex_id(member_id: int) -> str:
    return f"{member_id:x}"


def wait_until(probe: Callable[[], object], timeout: float, what: str) -> tuple[object, float]:
    """Poll `probe` until it returns something truthy; returns it and the seconds it took."""
    start = time.monotonic()
    while time.monotonic() - start < timeout:
        if result := probe():
            return result, time.monotonic() - start
        time.sleep(POLL)
    raise TimeoutError(f"{what} not observed within {timeout} s")


def statuses(clients: dict[str, MemberClient], names: Sequence[str]) -> dict[str, Status] | None:
    """Status of every named member, or None if any of them does not answer."""
    try:
        return {name: clients[name].status() for name in names}
    except grpc.RpcError:
        return None


def agreed(clients: dict[str, MemberClient], names: Sequence[str]) -> dict[str, Status] | None:
    """Statuses when all named members answer, share one cluster ID and name the same leader among them."""
    seen = statuses(clients, names)
    if seen is None:
        return None
    ids = {status.member_id for status in seen.values()}
    leaders = {status.leader for status in seen.values()}
    clusters = {status.cluster_id for status in seen.values()}
    if len(leaders) == 1 and len(clusters) == 1 and leaders <= ids:
        return seen
    return None


def commit_marker(clients: dict[str, MemberClient], names: Sequence[str], key: bytes, value: bytes) -> dict:
    """Create `key` through any named member, retrying through elections; confirm by reading it back."""
    start, attempts, errors = time.monotonic(), 0, []
    while time.monotonic() - start < RECOVERY_TIMEOUT:
        name = names[attempts % len(names)]
        attempts += 1
        try:
            created, _ = clients[name].create(key, value)
            stored = clients[name].get(key)
        except grpc.RpcError as error:
            errors.append(f"{name}: {error.code().name} {error.details()}")
            time.sleep(POLL)
            continue
        if stored.value != value:
            raise RuntimeError(f"{key!r} holds {stored.value!r}, not this run's marker")
        return {
            "key": key.decode(),
            "value": value.decode(),
            "revision": stored.mod_revision,
            "created_by_this_attempt": created,  # False: an earlier attempt that reported an error had committed
            "via": name,
            "attempts": attempts,
            "errors": errors,
            "seconds": round(time.monotonic() - start, 3),
        }
    raise TimeoutError(f"marker {key!r} not committed within {RECOVERY_TIMEOUT} s: {errors[-3:]}")


def read_markers(clients: dict[str, MemberClient], names: Sequence[str], keys: Sequence[bytes], serializable: bool = False) -> dict:
    """{member: {key: [value, mod revision, header revision]}}; linearizable unless `serializable`."""

    def entry(name: str, key: bytes) -> list:
        read = clients[name].get(key, serializable)
        return [read.value.decode() if read.value is not None else None, read.mod_revision, read.revision]

    return {name: {key.decode(): entry(name, key) for key in keys} for name in names}


def _view(seen: dict[str, Status]) -> dict:
    return {
        name: {"member_id": hex_id(s.member_id), "leader": hex_id(s.leader), "term": s.raft_term, "applied": s.raft_applied_index, "revision": s.revision}
        for name, s in seen.items()
    }


def _unreachable(clients: dict[str, MemberClient], names: Sequence[str]) -> bool:
    return all(statuses(clients, [name]) is None for name in names)


def quorum_failover(cluster: Cluster, stubs) -> dict:
    names = list(cluster.voters)
    clients = {name: MemberClient(cluster.voters[name].endpoint, stubs) for name in names}
    run = uuid.uuid4().hex
    first_key, second_key = f"/medweave-c2/{run}/marker-1".encode(), f"/medweave-c2/{run}/marker-2".encode()
    try:
        before, _ = wait_until(lambda: agreed(clients, names), RECOVERY_TIMEOUT, "leader agreement at start")
        members = clients[names[0]].members()
        ids = {name: status.member_id for name, status in before.items()}
        old_leader = next(name for name, status in before.items() if status.member_id == status.leader)
        old_term = before[old_leader].raft_term

        first = commit_marker(clients, names, first_key, f"first-{run}".encode())
        first_reads = read_markers(clients, names, [first_key])
        lease = clients[names[0]].grant(LEASE_TTL)

        other = next(name for name in names if name != old_leader)  # first other voter in A..W order
        survivors = [name for name in names if name not in (old_leader, other)]
        cluster.stop(old_leader, other)
        stopped_at = time.monotonic()
        running_after_stop = cluster.running()

        def new_leader():
            seen = agreed(clients, survivors)
            if seen and (s := next(iter(seen.values()))).leader != before[old_leader].leader and s.raft_term > old_term:
                return seen
            return None

        during, _ = wait_until(new_leader, RECOVERY_TIMEOUT, "new leader among the three survivors")
        elected_after = time.monotonic() - stopped_at
        second = commit_marker(clients, survivors, second_key, f"second-{run}".encode())
        committed_after = time.monotonic() - stopped_at
        stopped_unreachable = _unreachable(clients, [old_leader, other])  # after timing: each probe waits out its deadline
        survivor_reads = read_markers(clients, survivors, [first_key, second_key])
        members_during = clients[survivors[0]].members()
        lease_after = clients[survivors[0]].time_to_live(lease)

        restart_started = time.monotonic()
        cluster.start(old_leader, other)

        def converged():
            seen = agreed(clients, names)
            if not seen or len({(s.revision, s.raft_applied_index) for s in seen.values()}) != 1:
                return None
            local = read_markers(clients, names, [first_key, second_key], serializable=True)
            return seen if all(None not in (v[0] for v in reads.values()) for reads in local.values()) else None

        after, converged_after = wait_until(converged, RECOVERY_TIMEOUT, "all five converged")
        converged_total = time.monotonic() - restart_started
        final_linearizable = read_markers(clients, names, [first_key, second_key])
        final_local = read_markers(clients, names, [first_key, second_key], serializable=True)
        members_after = clients[names[0]].members()
    finally:
        for client in clients.values():
            client.close()

    new_leader_id = next(iter(during.values())).leader
    expected = {first_key.decode(): first["value"], second_key.decode(): second["value"]}

    def holds_both(reads: dict) -> bool:
        return all({key: value[0] for key, value in by_member.items()} == expected for by_member in reads.values())

    record = {
        "members": [{"name": m.name, "id": hex_id(m.id), "is_learner": m.is_learner} for m in members],
        "cluster_id": hex_id(next(iter(before.values())).cluster_id),
        "before": {"leader": old_leader, "leader_id": hex_id(before[old_leader].leader), "term": old_term, "status": _view(before)},
        "first_marker": first,
        "first_marker_reads": first_reads,
        "stopped": [old_leader, other],
        "running_after_stop": running_after_stop,
        "during": {
            "leader": next(n for n in survivors if ids[n] == new_leader_id),
            "leader_id": hex_id(new_leader_id),
            "term": next(iter(during.values())).raft_term,
            "status": _view(during),
            "leader_observed_after_s": round(elected_after, 3),
            "second_marker_committed_after_s": round(committed_after, 3),
            "members": [hex_id(m.id) for m in members_during],
            "lease_ttl_after_leader_change": {"remaining": lease_after[0], "granted": lease_after[1]},
        },
        "second_marker": second,
        "survivor_reads": survivor_reads,
        "after_restart": {
            "leader_id": hex_id(next(iter(after.values())).leader),
            "status": _view(after),
            "healthy_and_converged_after_s": round(converged_total, 3),
            "converged_after_healthy_s": round(converged_after, 3),
            "linearizable_reads": final_linearizable,
            "local_reads": final_local,
        },
    }
    record["checks"] = {
        "five_distinct_voting_members": [m.name for m in members] == sorted(VOTERS)
        and len({m.id for m in members}) == 5
        and not any(m.is_learner for m in members)
        and {m.name: m.id for m in members} == ids,
        "one_cluster_id": len({s.cluster_id for s in before.values()}) == 1,
        "all_agree_on_the_leader": len({s.leader for s in before.values()}) == 1,
        "first_marker_read_by_all_five": all(r[first_key.decode()][0] == first["value"] for r in first_reads.values()),
        "exactly_three_alive": running_after_stop == survivors and stopped_unreachable,
        "new_leader_among_survivors": new_leader_id in {ids[n] for n in survivors} and new_leader_id != before[old_leader].leader,
        "second_marker_committed_with_three": second["revision"] > first["revision"],
        "both_markers_linearizable_on_survivors": holds_both(survivor_reads),
        "membership_unchanged_while_two_down": sorted(members_during, key=lambda m: m.id) == sorted(members, key=lambda m: m.id),
        "lease_survived_leader_change": lease_after[0] > 0 and lease_after[1] == LEASE_TTL,
        "restarted_on_original_identity": {n: s.member_id for n, s in after.items()} == ids,
        "all_five_converged": holds_both(final_linearizable)
        and holds_both(final_local)
        and len({(s.revision, s.raft_applied_index) for s in after.values()}) == 1
        and members_after == members,
    }
    return record
