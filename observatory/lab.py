"""The live half of the demo: five etcd voters, four hospital processes, and coordinator rounds on them.

Nothing here is simulated. The voters are `experiments.distributed.etcd_cluster.Cluster`; the hospitals and the
coordinator are the T5.3 processes started through `four_process.harness.Launch`; the publish round is
`overlap_run`; the recovery is `kill_run` split in two, so a person decides when the coordinator dies.
An observer thread reads each voter's raft status and the MedWeave leader record from etcd every 300 ms.

One operation runs at a time. Each round gets fresh hospital processes and its own etcd namespace, as in
the T5.3 launcher, because a run's history cannot be replayed into a second round.
"""

import json
import tempfile
import threading
import time
import traceback
import uuid
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

import grpc

from coordinator.control import codec
from coordinator.control.etcd_store import EtcdControlStore
from coordinator.control.etcdpb import rpc_pb2 as rpc
from coordinator.control.etcdpb import rpc_pb2_grpc
from coordinator.control.fence import Fence
from coordinator.control.records import LeadershipHeld, Publication, StaleLeader
from coordinator.engine.manifest import Assignment
from coordinator.session.aggregation import SyncBackboneFedAvg
from coordinator.session.driver import SessionDriver
from coordinator.session.hospital import OwnerResult
from coordinator.session.payload import read_backbone
from experiments.distributed.etcd_cluster.cluster import Cluster
from experiments.distributed.four_process.common import (
    HOSPITALS,
    RUN,
    artifacts,
    manifest,
    plan,
)
from experiments.distributed.four_process.harness import (
    LEADER,
    SUCCESSOR,
    Launch,
    committed,
    overlap_run,
    reference,
    trained_attempts,
)
from observatory.environment import STATE, environment
from observatory.narration import EventLog, letter, letters, name, report_line
from split_learning.training import Summary

VOTER_LETTER = {"hospital-a": "A", "hospital-b": "B", "hospital-c": "C", "hospital-d": "D", "witness-w": "W"}
RING = {"inst-1": "inst-2", "inst-2": "inst-3", "inst-3": "inst-4", "inst-4": "inst-1"}
RECOVER_DEADLINE = 20.0  # seconds the window waits for the held-back update before it closes with three
WITHHELD = "inst-4"


class Busy(Exception):
    pass


class Tail:
    """Follows a JSON-lines report as the coordinator appends to it."""

    def __init__(self, path: Path, on_line: Callable[[dict], None]) -> None:
        self.path, self.on_line, self.read = path, on_line, 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.wait(0.1):
            self.drain()

    def drain(self) -> None:
        if not self.path.exists():
            return
        lines = self.path.read_text(encoding="utf-8").splitlines()
        for line in lines[self.read :]:
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                return  # a line still being written; read it next time
            self.read += 1
            self.on_line(entry)

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2)
        self.drain()


class Lab:
    def __init__(self) -> None:
        self.events = EventLog()
        self.phase = "off"  # off · starting · ready · busy · stopping · failed
        self.operation: str | None = None
        self.error: str | None = None
        self.cluster: Cluster | None = None
        self.launch: Launch | None = None
        self.launch_used = False
        self.successor: EtcdControlStore | None = None  # A's store after a recovery: it keeps the role visible
        self.publish: dict | None = None
        self.recover: dict | None = None
        self.view: dict = {"voters": [], "coordinator": None, "run": None}
        self._lock = threading.RLock()
        self._channels: dict[str, tuple] = {}
        self._observers: dict[tuple[str, str], EtcdControlStore] = {}
        self._closing = threading.Event()
        threading.Thread(target=self._observe, daemon=True).start()

    # operations

    def _run(self, operation: str, work: Callable[[], None], phase_after: str = "ready") -> None:
        with self._lock:
            if self.operation is not None:
                raise Busy(f"{self.operation} is still running")
            self.operation, self.error = operation, None
            if self.phase != "starting":
                self.phase = "busy"

        def body() -> None:
            try:
                work()
                with self._lock:
                    self.phase = phase_after
            except Exception as failure:  # noqa: BLE001 — shown to the person running the demo, with the trace in the record
                with self._lock:
                    self.phase, self.error = ("failed" if self.cluster is None else "ready"), f"{type(failure).__name__}: {failure}"
                self.events.add(f"{operation} failed: {failure}", tone="error", record=traceback.format_exc())
            finally:
                with self._lock:
                    self.operation = None

        threading.Thread(target=body, daemon=True, name=operation).start()

    def start(self) -> None:
        env = environment()
        if env.etcd is None:
            raise RuntimeError("no etcd binary: set MEDWEAVE_ETCD_BIN to an etcd 3.6 server")
        with self._lock:
            if self.cluster is not None:
                raise Busy("the lab is already running")
            self.phase = "starting"
        self._run("start the lab", self._start)

    def _start(self) -> None:
        env = environment()
        self.events.add("Starting five etcd voters: one inside each hospital and one at the witness, W. "
                        "They keep a single shared history, and any three of them can agree on a write.", screen="cluster")
        STATE.mkdir(parents=True, exist_ok=True)
        cluster = Cluster([env.etcd], Path(tempfile.mkdtemp(prefix="etcd-", dir=STATE)))
        try:
            cluster.start_all()
        except Exception:
            cluster.close()
            raise
        self.cluster = cluster
        pids = ", ".join(f"{VOTER_LETTER[n]} {p.pid}" for n, p in cluster.processes.items())
        self.events.add(f"All five voters are up and agree on one cluster (process ids {pids}).", tone="teal", screen="cluster")
        self._new_launch("publish")

    def _new_launch(self, kind: str) -> None:
        env = environment()
        self._close_launch()
        root = STATE / "runs" / f"{time.strftime('%Y%m%dT%H%M%S')}-{kind}"
        endpoints = [voter.endpoint for voter in self.cluster.voters.values()]
        self.events.add("Starting four hospital processes. Each one loads only its own data shard, its own certificate "
                        "and its own private Head and Tail.", screen="cluster")
        launch = Launch(root, env.data_dir, env.certs, endpoints, f"obs-{kind}-{uuid.uuid4().hex[:8]}", threads=1)
        try:
            launch.__enter__()
        except Exception:
            launch.__exit__(None, None, None)
            raise
        self.launch, self.launch_used = launch, False
        pids = ", ".join(f"{letter(s)} {e['pid']}" for s, e in launch.hospitals.items())
        self.events.add(f"Hospitals A–D are running (process ids {pids}) and listening for split-step requests over mutual TLS.",
                        tone="teal", screen="cluster")

    def _close_launch(self) -> None:
        if self.successor is not None:
            self.successor.close()
            self.successor = None
        if self.launch is not None:
            self.launch.__exit__(None, None, None)
            self.launch = None

    def stop(self) -> None:
        def work() -> None:
            self._close_launch()
            if self.cluster is not None:
                self.cluster.close()
                self.cluster = None
            self.events.add("The lab is stopped: every process it started has exited.")

        with self._lock:
            self.phase = "stopping"
        self._run("stop the lab", work, phase_after="off")

    def shutdown(self) -> None:
        self._closing.set()
        self._close_launch()
        if self.cluster is not None:
            self.cluster.close()

    def toggle_voter(self, voter: str) -> None:
        def work() -> None:
            letter_ = VOTER_LETTER[voter]
            if self.cluster.is_running(voter):
                was_leader, term = self.view.get("raft_leader") == letter_, self.view.get("term")
                stopped = time.monotonic()
                self.cluster.stop(voter)
                alive = len(self.cluster.running())
                verdict = "still enough to agree" if alive >= 3 else "not enough to agree: writes now wait"
                self.events.add(f"Stopped voter {letter_}. {alive} of 5 are up, {verdict}.", tone="warn" if alive >= 3 else "error", screen="cluster")
                if was_leader and alive >= 3:
                    self._report_election(letter_, term, stopped)
            else:
                self.cluster.start(voter)
                self.events.add(f"Voter {letter_} is back on its old data and caught up with the others.", tone="teal", screen="cluster")

        self._require_lab(idle=True)
        if voter not in VOTER_LETTER:
            raise Busy(f"no voter named {voter}")
        self._run(f"toggle voter {VOTER_LETTER[voter]}", work)

    def _report_election(self, old: str, term: int | None, since: float, timeout: float = 10.0) -> None:
        """After etcd's own leader is stopped: wait until the survivors report a new one, and say how long it took."""
        while time.monotonic() - since < timeout:
            view = self.view
            if view.get("raft_leader") not in (None, old) and (term is None or (view.get("term") or 0) > term):
                self.events.add(f"{old} was etcd's own leader. The remaining voters elected {view['raft_leader']} within "
                                f"{time.monotonic() - since:.1f} s (term {term} → {view['term']}); the shared history kept going.",
                                tone="teal", screen="cluster")
                return
            time.sleep(0.1)
        self.events.add(f"No new etcd leader seen within {timeout:.0f} s of stopping {old}.", tone="error", screen="cluster")

    def _require_lab(self, idle: bool = False, all_voters: bool = False) -> None:
        if self.cluster is None or self.launch is None:
            raise Busy("start the lab first")
        if idle and self.recover and self.recover.get("stage") == "armed":
            raise Busy("finish the recovery scenario first")
        if all_voters and len(self.cluster.running()) < 5:
            raise Busy("bring every voter back first: a round needs all five")

    # the publish round: four updates, one new version

    def run_publish(self) -> None:
        self._require_lab(idle=True, all_voters=True)
        self._run("publish round", self._publish)

    def _publish(self) -> None:
        env = environment()
        if self.launch_used:
            self._new_launch("publish")
        launch, self.launch_used = self.launch, True
        self.publish = {"stage": "training", "lines": [], "result": None, "root": str(launch.root), "budget": env.budget, "data": env.describe()["data"]}
        self.events.add(f"Round started: every hospital trains {env.budget} batches of its own images from v0 while computing the "
                        "Backbone for its neighbour (A for D, B for A, C for B, D for C).", screen="publish")

        def on_line(entry: dict) -> None:
            brief = {k: v for k, v in entry.items() if k != "attempts"}
            if "attempts" in entry:
                brief["attempts"] = _brief(entry["attempts"])
            self.publish["lines"].append(brief)
            if entry["kind"] in ("outcome", "settled"):
                self.publish["stage"] = entry["kind"]
            text, tone = report_line(entry)
            self.events.add(text, who="coordinator", tone=tone, screen="publish", record=entry)

        tail = Tail(launch.root / "coordinator.report.jsonl", on_line)
        try:
            evidence = overlap_run(launch, env.budget, {n: p.pid for n, p in self.cluster.processes.items()})
        finally:
            tail.stop()
        self.publish["stage"] = "checking"
        store = EtcdControlStore(launch.endpoints[0], launch.namespace, HOSPITALS)
        try:
            version = store.version(RUN, 1)
            copies = {"digest": version.artifact.digest, "regions": list(version.artifact.regions)}
        finally:
            store.close()
        (launch.root / "evidence.json").write_text(json.dumps(evidence, indent=2, default=str), encoding="utf-8")
        matches = evidence["matches"]
        overlap = evidence["timeline"]["all_four_overlap_ms"]
        self.events.add(
            f"Checked against a same-work reference (each update retrained alone in one process and merged by hand): Backbone "
            f"{'equal' if matches['backbone'] else 'DIFFERENT'}, private Heads and Tails {'equal' if matches['private'] else 'DIFFERENT'}. "
            f"All four hospitals were training at the same moment for {overlap} ms.",
            tone="teal" if all(matches.values()) else "error", screen="publish")
        self.publish |= {"stage": "done", "result": {
            "outcome": evidence["outcome"], "committed": evidence["committed"], "matches": matches, "copies": copies,
            "timeline": evidence["timeline"], "calibration": evidence["calibration"], "layout": evidence["layout"],
        }}  # fmt: skip

    # the recovery scenario: lock a list, kill the coordinator, let another hospital finish

    def arm_recover(self) -> None:
        self._require_lab(idle=True, all_voters=True)
        self._run("arm the recovery", self._arm)

    def _arm(self) -> None:
        env = environment()
        self.recover = {"stage": "starting", "lines": [], "checks": None, "deadline": RECOVER_DEADLINE}
        self._new_launch("recover")
        launch, self.launch_used = self.launch, True
        self.recover |= {"stage": "training", "root": str(launch.root)}
        self.events.add(f"Recovery scenario: the four hospitals train as before, but D's finished update is held back on purpose, "
                        f"so the window has to close at its {RECOVER_DEADLINE:.0f}-second deadline with A, B and C.", screen="recover")

        def on_line(entry: dict) -> None:
            self.recover["lines"].append({k: v for k, v in entry.items() if k != "attempts"})
            if entry["kind"] == "leader":
                self.recover["old_fence"] = entry["fence"]
            if entry["kind"] == "window-opened":
                self.recover |= {"stage": "waiting", "window_opened_at": self.events.now()}
            text, tone = report_line(entry)
            self.events.add(text, who="coordinator", tone=tone, screen="recover", record=entry)

        report = launch.coordinator("doomed", LEADER, env.budget, floor=3, deadline=RECOVER_DEADLINE, withhold=[WITHHELD], barrier="frozen")
        tail = Tail(report, on_line)
        try:
            frozen = launch.wait_for("doomed", report, "frozen")
        finally:
            tail.stop()
        if frozen["window"]["closure"] != "deadline":
            launch.kill("doomed")
            raise RuntimeError(f"the window closed {frozen['window']['closure']} instead of at its deadline with three updates; arm it again")
        self.recover |= {"stage": "armed", "frozen": frozen["window"], "doomed_pid": frozen["pid"]}
        self.events.add("C has locked the list and is now paused just before publishing. Nothing is published yet: the newest "
                        "version is still v0. Kill it whenever you like.", tone="gold", screen="recover")

    def kill_coordinator(self) -> None:
        if not self.recover or self.recover.get("stage") != "armed":
            raise Busy("arm the scenario first: the kill only unlocks at the lock point")
        self.recover["stage"] = "killing"
        self._run("recover after the kill", self._kill)

    def _kill(self) -> None:
        env, launch, state = environment(), self.launch, self.recover
        old = Fence(**state["old_fence"])
        killed_at = launch.kill("doomed")
        state["killed_at"] = time.time()
        self.events.add(f"Killed the coordinator process (pid {state['doomed_pid']}) outright: no goodbye, no resignation. "
                        "C's hospital process and its voter keep running.", tone="error", screen="recover")
        state["stage"] = "waiting-for-lease"
        store = EtcdControlStore(launch.endpoints[0], launch.namespace, HOSPITALS)
        self.successor = store
        before_head = store.head(RUN).version
        refused = 0
        while True:
            try:
                fence = store.acquire_leadership(SUCCESSOR)
                break
            except LeadershipHeld:
                refused += 1
                if refused == 1:
                    self.events.add("A asked etcd for the coordinator role and was refused: C's claim is still there until its "
                                    "lease runs out. A keeps asking.", who="inst-1", screen="recover")
                time.sleep(0.1)
        lapse = round(time.monotonic() - killed_at, 2)
        state |= {"stage": "recovering", "lapse_s": lapse, "refused": refused, "new_fence": asdict(fence)}
        self.events.add(f"C's lease ran out {lapse} s after the kill. A took over with epoch {fence.epoch} (C held epoch {old.epoch}); "
                        f"it was refused {refused} times before that.", who="inst-1", tone="gold", screen="recover")

        driver = SessionDriver(plan(env.budget), manifest(3, RECOVER_DEADLINE, launch.adapter), store, fence,
                               artifacts(launch.root / "regions"), launch.remotes)  # fmt: skip
        recovered = SyncBackboneFedAvg.recover(driver, 0)
        recovered_record = json.loads(json.dumps(asdict(recovered.record)))
        self.events.add(f"A read the locked list back from etcd: {letters(recovered_record['frozen'])}. A did not choose it; C did, "
                        "before it died.", who="inst-1", screen="recover")
        outcome = recovered.close_if_due()
        if outcome is None or outcome.version is None:
            raise RuntimeError(f"the locked list cannot be published ({'still open' if outcome is None else outcome.state}); arm the scenario again")
        after_publish = store.snapshot()
        self.events.add(f"A published v{outcome.version.version} from exactly that list. D's update is not in it.", who="inst-1", tone="gold", screen="recover")

        head = store.head(RUN)
        try:
            store.publish(old, Publication(RUN, 1, 2, head.accepted, head.consumed, head.artifact, head.cursors))
            old_refused = False
        except StaleLeader as refusal:
            old_refused = str(refusal.check)
        old_unchanged = store.snapshot() == after_publish
        self.events.add(f"Tried a write with C's old pass (epoch {old.epoch}): etcd refused it ({old_refused}), nothing changed.",
                        tone="teal" if old_refused and old_unchanged else "error", screen="recover")

        attempts = trained_attempts(launch.root / "doomed.report.jsonl")
        late = attempts[WITHHELD]
        assignment = Assignment.from_dict(late["assignment"])
        payload = launch.remotes[assignment.provider_id].deliver_update(assignment)
        offered = recovered.offer(assignment, OwnerResult(assignment, late["private_digest"], Summary(**late["summary"])), payload)
        late_unchanged = store.snapshot() == after_publish
        self.events.add(f"D's update finally arrived. Answer: {str(offered.verdict).upper()} ({offered.reason}). Nothing changed.",
                        who="inst-4", tone="teal" if late_unchanged else "error", screen="recover")

        replay = SyncBackboneFedAvg.recover(driver, 0).close_if_due()
        republished = store.publish(fence, Publication(RUN, 0, 1, head.accepted, head.consumed, head.artifact, head.cursors))
        replay_unchanged = store.snapshot() == after_publish
        self.events.add(f"Ran the recovery again and repeated the publish. Answer: {str(republished.verdict).upper()}: the same v1, "
                        "no second version.", tone="teal" if replay_unchanged else "error", screen="recover")

        settled = {site: remote.reconcile() for site, remote in launch.remotes.items()}
        result = committed(store, launch, 1)
        versions = [v for v in range(4) if store.version(RUN, v) is not None]
        parent = read_backbone(artifacts(launch.root / "regions").read(store.version(RUN, 0).artifact.digest), RUN, 0)
        state["stage"] = "checking"
        self.events.add("Each hospital read the outcome from etcd: A, B and C kept their staged Head and Tail, D threw its away. "
                        "Now retraining A, B and C alone in one process to compare…", screen="recover")
        included = [Assignment.from_dict(attempts[o]["assignment"]) for o in HOSPITALS if o != WITHHELD]
        expected = reference(launch.data_dir, launch.root / "reference", included, parent, launch.threads, launch.adapter.config)
        model_matches = result["backbone"] == expected["backbone"] and all(result["private"][s] == expected["private"][s] for s in expected["private"])

        checks = [
            {"label": "Locked list unchanged", "ok": recovered_record == state["frozen"],
             "detail": f"C locked {letters(state['frozen']['frozen'])}; A read back {letters(recovered_record['frozen'])}."},
            {"label": "New coordinator, higher epoch", "ok": fence.holder_id != old.holder_id and fence.epoch > old.epoch,
             "detail": f"{letter(old.holder_id)} epoch {old.epoch} → {letter(fence.holder_id)} epoch {fence.epoch}."},
            {"label": "Exactly one new version", "ok": versions == [0, 1] and before_head == 0,
             "detail": f"Versions in etcd: {versions}. Before recovery the newest was v{before_head}."},
            {"label": "Repeat publish says ALREADY", "ok": str(republished.verdict) == "already" and str(replay.state) == "published" and replay_unchanged,
             "detail": f"Repeat answer: {republished.verdict}; history unchanged: {replay_unchanged}."},
            {"label": "D's late update says LATE", "ok": str(offered.verdict) == "late" and late_unchanged,
             "detail": f"Answer: {offered.verdict} ({offered.reason}); history unchanged: {late_unchanged}."},
            {"label": "Old coordinator's pass is refused", "ok": bool(old_refused) and old_unchanged,
             "detail": f"C's epoch-{old.epoch} write: {old_refused or 'accepted (wrong!)'}."},
            {"label": "Final model matches reference", "ok": model_matches,
             "detail": f"Backbone {result['backbone'][:12]}… vs reference {expected['backbone'][:12]}…; private checkpoints of A, B, C compared too."},
        ]  # fmt: skip
        passed = sum(c["ok"] for c in checks)
        state |= {"stage": "done", "checks": checks, "versions": versions, "settled": settled, "outcome": {
            "version": outcome.version.version, "included": list(outcome.included), "excluded": list(outcome.excluded), "closure": outcome.closure}}
        evidence = {"recover": state, "committed": result, "reference": expected}
        (launch.root / "evidence.json").write_text(json.dumps(evidence, indent=2, default=str), encoding="utf-8")
        self.events.add(f"{passed} of {len(checks)} checks pass.", tone="teal" if passed == len(checks) else "error", screen="recover")

    # observation

    def _stubs(self, endpoint: str):
        if endpoint not in self._channels:
            channel = grpc.insecure_channel(endpoint)
            self._channels[endpoint] = (rpc_pb2_grpc.MaintenanceStub(channel), rpc_pb2_grpc.KVStub(channel), rpc_pb2_grpc.LeaseStub(channel))
        return self._channels[endpoint]

    def _observe(self) -> None:
        while not self._closing.wait(0.3):
            try:
                view = self._read_view()
            except Exception as failure:  # noqa: BLE001 — a voter mid-restart: keep the last view, note why
                view = dict(self.view, note=str(failure))
            with self._lock:
                self.view = view

    def _read_view(self) -> dict:
        cluster, launch = self.cluster, self.launch
        if cluster is None:
            return {"voters": [], "coordinator": None, "run": None}
        voters = []
        for voter_name, voter in cluster.voters.items():
            entry = {"name": voter_name, "letter": VOTER_LETTER[voter_name], "endpoint": voter.endpoint, "up": cluster.is_running(voter_name)}
            if entry["up"]:
                entry["pid"] = cluster.processes[voter_name].pid
                try:
                    status = self._stubs(voter.endpoint)[0].Status(rpc.StatusRequest(), timeout=0.5)
                    entry |= {"member_id": status.header.member_id, "leader_id": status.leader, "term": status.raftTerm, "revision": status.header.revision}
                except grpc.RpcError:
                    entry["responding"] = False
            voters.append(entry)
        ids = {v["member_id"]: v["letter"] for v in voters if "member_id" in v}
        leader_ids = [v["leader_id"] for v in voters if v.get("leader_id")]
        raft_leader = ids.get(max(set(leader_ids), key=leader_ids.count)) if leader_ids else None
        for v in voters:
            v["raft_leader"] = v["letter"] == raft_leader
        responding = [v for v in voters if "member_id" in v]
        coordinator, run = None, None
        if launch is not None and len(responding) >= 3:
            endpoint = responding[0]["endpoint"]
            coordinator = self._coordinator(endpoint, launch.namespace)
            run = self._run_state(endpoint, launch.namespace)
        terms = [v["term"] for v in responding]
        return {"voters": voters, "raft_leader": raft_leader, "term": max(terms) if terms else None, "up": len(responding),
                "coordinator": coordinator, "run": run}  # fmt: skip

    def _coordinator(self, endpoint: str, namespace: str) -> dict | None:
        _, kv, lease = self._stubs(endpoint)
        key = f"/medweave/{namespace}/leader".encode()
        kvs = kv.Range(rpc.RangeRequest(key=key), timeout=0.5).kvs
        if not kvs:
            return None
        fence = codec.decode_leader(kvs[0].value, kvs[0].create_revision)
        ttl = lease.LeaseTimeToLive(rpc.LeaseTimeToLiveRequest(ID=kvs[0].lease), timeout=0.5)
        return {"holder": fence.holder_id, "letter": letter(fence.holder_id), "epoch": fence.epoch, "generation": fence.generation,
                "lease_ttl": ttl.TTL, "lease_granted": ttl.grantedTTL, "lease_id": kvs[0].lease}  # fmt: skip

    def _run_state(self, endpoint: str, namespace: str) -> dict | None:
        key = (endpoint, namespace)
        if key not in self._observers:
            self._observers[key] = EtcdControlStore(endpoint, namespace, HOSPITALS, timeout=1.0)
        store = self._observers[key]
        head = store.head(RUN)
        if head is None:
            return None
        window = store.window(RUN, 0)
        return {
            "head": head.version, "versions": [v for v in range(head.version + 1) if store.version(RUN, v) is not None],
            "window": None if window is None else {"closure": window.closure, "frozen": list(window.frozen), "floor": window.floor,
                                                   "deadline_seconds": window.deadline_seconds},
            "cursors": {site: store.cursor(RUN, site) for site in HOSPITALS},
        }  # fmt: skip

    def state(self, since: int = 0) -> dict:
        with self._lock:
            launch = self.launch
            hospitals = []
            for site in HOSPITALS:
                entry = {"site": site, "letter": letter(site), "name": name(site), "computes_for": letter(next(o for o, p in RING.items() if p == site)),
                         "trains_with": letter(RING[site])}  # fmt: skip
                if launch is not None and site in launch.hospitals:
                    process = launch.processes[site]
                    entry |= {"pid": launch.hospitals[site]["pid"], "alive": process.poll() is None, "split_step": launch.hospitals[site]["split_step"]}
                hospitals.append(entry)
            return {
                "phase": self.phase, "operation": self.operation, "error": self.error, "env": environment().describe(),
                "cluster": self.view, "hospitals": hospitals, "namespace": None if launch is None else launch.namespace,
                "publish": self.publish, "recover": self.recover, "events": self.events.since(since), "now": self.events.now(),
            }  # fmt: skip


def _brief(attempts: list[dict]) -> list[dict]:
    return [{"owner": a["owner"], "provider": a["provider"], "contribution": a["contribution"], "lease_id": a["lease_id"],
             "completion": a["completion"], "summary": a["summary"], "private_digest": a["private_digest"]} for a in attempts]  # fmt: skip
