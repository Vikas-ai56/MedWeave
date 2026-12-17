import { useAction, useLabState } from "../../api/lab";
import { Feed, LabGate } from "../../components/lab";
import { ErrorLine, Explain, Figure, Kv, Provenance, Status } from "../../components/ui";
import { recorded } from "../../records/recorded";
import { useDemoProgress } from "../../demo/store";
import { letterOf } from "../../domain/sites";
import { openEvidence } from "../../state/evidence";

const CHECKS = [
  "Locked list unchanged",
  "New coordinator, higher epoch",
  "Exactly one new version",
  "Repeat publish says ALREADY",
  "D's late update says LATE",
  "Old coordinator's pass is refused",
  "Final model matches reference",
];

const AFTER_KILL = ["killing", "waiting-for-lease", "recovering", "checking", "done"];
const ownerOf = (contribution: string) => letterOf(contribution.split("/")[1]?.replace(/^r\d+-/, "") ?? "");

function Track({ cards }: { cards: { text: string; on: boolean; tone?: "kill" | "done" }[] }) {
  return (
    <ol className="track5">
      {cards.map((c, i) => (
        <li key={i} data-on={c.on} data-tone={c.tone}>
          <span className="k mono">{i + 1}</span>
          {c.text}
        </li>
      ))}
    </ol>
  );
}

function RecordedRun() {
  const kill = recorded.t53.kill;
  const demo = useDemoProgress("recover");
  const shown = demo == null ? 5 : Math.min(5, Math.floor(demo * 6));
  const outcome = kill.outcome as { version: number; included: string[]; excluded: string[]; closure: string };
  const successor = kill.successor_fence as { holder_id: string; epoch: number };
  const cards = [
    { text: `List locked: ${outcome.included.map(ownerOf).join(", ")}`, on: shown >= 1 },
    { text: "Coordinator C killed", on: shown >= 2, tone: "kill" as const },
    { text: `C's lease ran out (${kill.leader_lapse_s} s)`, on: shown >= 3 },
    { text: `${letterOf(successor.holder_id)} takes over, epoch ${kill.old_fence_epoch} → ${successor.epoch}`, on: shown >= 4 },
    { text: `Same list → v${outcome.version}; versions [${kill.versions.join(", ")}]`, on: shown >= 5, tone: "done" as const },
  ];
  return (
    <section className="chart-card">
      <div className="spread">
        <div className="row">
          <h3>Recorded run</h3>
          <Provenance kind="recorded-local" detail={`${recorded.t53.run}, ${recorded.t53.date}`} />
        </div>
        <button
          type="button"
          className="btn ghost small"
          onClick={() =>
            openEvidence({
              title: "Coordinator killed mid-publish",
              kind: "recorded-local",
              statement: `A recorded local run: the coordinator was killed after locking A, B and C. Its lease lapsed after ${kill.leader_lapse_s} s, ${letterOf(successor.holder_id)} took over at epoch ${successor.epoch}, and exactly one new version was published.`,
              source: { path: "observatory/recorded/t53-overlap.json", date: recorded.t53.date, environment: "local, four hospital processes" },
              rows: [{ ...outcome, included: outcome.included.join(" "), excluded: outcome.excluded.join(" "), lapse_s: kill.leader_lapse_s, versions: kill.versions.join(",") }],
            })
          }
        >
          Source
        </button>
      </div>
      <Track cards={cards} />
      <Kv
        rows={[
          ["late update from D", "refused: LATE, store unchanged"],
          ["repeat publish", "ALREADY, store unchanged"],
          ["Backbone and private parts", "equal to the reference"],
        ]}
      />
    </section>
  );
}

function Live() {
  const state = useLabState()!;
  const { run, pending, error } = useAction();
  const rec = state.recover;
  const stage = rec?.stage;
  const coordinator = state.cluster.coordinator;
  const killed = AFTER_KILL.includes(stage ?? "");
  const tookOver = ["recovering", "checking", "done"].includes(stage ?? "");
  const locked = rec?.frozen?.frozen?.map(ownerOf).join(", ");
  const arming = state.operation === "arm the recovery";
  const blocked = Boolean(state.operation) || (state.cluster.up ?? 0) < 5;
  const remaining = rec?.window_opened_at != null ? Math.max(0, rec.deadline - (state.now - rec.window_opened_at)) : null;
  const passed = rec?.checks?.filter((c) => c.ok).length;

  const cards = [
    { text: locked ? `List locked: ${locked}` : "List locked", on: Boolean(locked) },
    { text: "Coordinator C killed", on: killed, tone: "kill" as const },
    {
      text: tookOver ? `C's lease ran out (${rec?.lapse_s} s)` : killed && coordinator?.holder === "inst-3" ? `C's lease: ${coordinator.lease_ttl} s left` : "C's lease runs out",
      on: killed,
    },
    { text: tookOver && rec?.new_fence ? `A takes over, epoch ${rec.new_fence.epoch}` : "A takes over, higher epoch", on: tookOver },
    { text: stage === "done" && rec?.outcome ? `Same list → v${rec.outcome.version}` : "Same list → new version", on: stage === "done", tone: "done" as const },
  ];

  let hint: string;
  if (stage === "done") hint = "Done. Running it again starts a fresh namespace with new hospital processes, so nothing carries over.";
  else if (!rec) hint = "Starts four fresh hospital processes and a coordinator that will lock A, B and C, then pause just before publishing.";
  else if (stage === "starting" || stage === "training") hint = "Starting the hospitals and training. D's update is held back on purpose.";
  else if (stage === "waiting") hint = `Waiting for the window's deadline${remaining != null ? `: ${remaining.toFixed(0)} s left` : ""}. The window will close with A, B and C.`;
  else if (stage === "armed") hint = "C is paused at the lock point. Nothing is published yet.";
  else if (stage === "waiting-for-lease") hint = "A keeps asking etcd for the role and is refused until C's lease runs out.";
  else hint = "A is finishing C's job from the record in etcd, then everything is checked.";

  return (
    <div className="stack" style={{ gap: 16 }}>
      <div className="figures">
        <Figure value={rec?.new_fence ? `${rec.old_fence?.epoch} → ${rec.new_fence.epoch}` : rec?.old_fence ? `${rec.old_fence.epoch} → ?` : "—"} label="coordinator epoch" />
        <Figure value={state.cluster.run ? `[${state.cluster.run.versions.join(", ")}]` : "—"} label="versions in etcd" />
        <Figure value={passed != null && rec?.checks ? `${passed} / ${rec.checks.length}` : `– / ${CHECKS.length}`} label="checks pass" tone={passed != null && rec?.checks ? (passed === rec.checks.length ? "ok" : "bad") : undefined} />
      </div>
      <Track cards={cards} />
      <div className="row" style={{ flexWrap: "wrap" }}>
        {stage === "armed" || (killed && stage !== "done") ? (
          <button type="button" className="btn danger" disabled={stage !== "armed" || pending} onClick={() => run("/api/recover/kill")}>
            {killed ? "Coordinator killed" : "Kill the coordinator process"}
          </button>
        ) : (
          <button type="button" className="btn primary" disabled={blocked || pending} onClick={() => run("/api/recover/arm")}>
            {arming ? (
              <>
                <span className="spinner" /> Getting to the lock point
              </>
            ) : stage === "done" ? (
              "Run it again"
            ) : (
              "Arm the scenario"
            )}
          </button>
        )}
        <span className="small muted" style={{ flex: 1, minWidth: 260 }}>
          {hint}
        </span>
      </div>
      <p className="small faint">The kill unlocks only when the run is paused at the lock point, so the timing never depends on a fast click. It stops a local process on this machine.</p>
      {error && <ErrorLine>{error}</ErrorLine>}
      <section className="stack" style={{ gap: 8 }}>
        <span className="label">Checked after recovery</span>
        <ul className="checks">
          {CHECKS.map((label) => {
            const check = rec?.checks?.find((c) => c.label === label);
            return (
              <li key={label}>
                <Status tone={check ? (check.ok ? "ok" : "bad") : "off"}>{label}</Status>
                {check && <span className="small faint"> {check.detail}</span>}
              </li>
            );
          })}
        </ul>
      </section>
      <div className="note">D's update is held back on purpose; D did not crash. Killing the coordinator does not stop C's hospital process or its voter: only the coordinator role dies.</div>
      <Feed screens={["recover"]} />
    </div>
  );
}

export default function Recover() {
  return (
    <div className="stage">
      <header className="stage-head">
        <div className="row">
          <span className="label">Resilience › Recover</span>
        </div>
        <h1>Kill the coordinator. The same result still lands, once.</h1>
        <p className="lede">
          The coordinator locks which updates go into the next version, then pauses just before publishing. It is killed. Its lease runs out, another
          hospital takes over with a higher epoch, reads the locked list from etcd and publishes exactly that list. The old coordinator can no longer
          write anything.
        </p>
      </header>
      <Explain
        simple="A version list ending [0, 1], not [0, 1, 2], is the proof: the work was published once, by the new coordinator, from the old one's record."
        technical="Every write carries the writer's lease epoch and is a compare-and-set in one etcd transaction. A stale coordinator's epoch no longer matches, so its writes are refused even if it wakes up. The successor reads the frozen window from etcd rather than deciding again."
        verify="Seven checks run after recovery: the locked list, the epoch increase, one new version, idempotent republish, the late update, the refused old fence, and a bit-for-bit comparison with a reference run."
      />
      <RecordedRun />
      <section className="stack" style={{ gap: 12 }}>
        <div className="row">
          <h2>Run it here</h2>
          <Provenance kind="live-local" />
        </div>
        <LabGate what="The recovery scenario">
          <Live />
        </LabGate>
      </section>
    </div>
  );
}
