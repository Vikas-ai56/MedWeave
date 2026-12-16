import { ownerOf, useAction, useLab } from "../api.jsx";
import { Feed, LabGate } from "../components/Feed.jsx";
import { Screen, Stat } from "../components/Frame.jsx";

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

function Scenario() {
  const { state } = useLab();
  const { run, error, pending } = useAction();
  const rec = state.recover;
  const stage = rec?.stage;
  const coordinator = state.cluster.coordinator;
  const killed = AFTER_KILL.includes(stage);
  const tookOver = ["recovering", "checking", "done"].includes(stage);
  const locked = rec?.frozen?.frozen?.map(ownerOf).join(", ");
  const arming = state.operation === "arm the recovery";
  const blocked = Boolean(state.operation) || (state.cluster.up ?? 0) < 5;
  const remaining = rec?.window_opened_at != null ? Math.max(0, rec.deadline - (state.now - rec.window_opened_at)) : null;

  const cards = [
    { k: "1", text: locked ? `List locked: ${locked}` : "List locked", on: Boolean(locked) },
    { k: "2", text: "Coordinator C killed", on: killed, cls: "kill" },
    {
      k: "3",
      text: tookOver ? `C's lease ran out (${rec.lapse_s} s)` : killed && coordinator?.holder === "inst-3" ? `C's lease: ${coordinator.lease_ttl} s left` : "C's lease runs out",
      on: killed,
    },
    { k: "4", text: tookOver ? `A takes over, epoch ${rec.new_fence.epoch}` : "A takes over, higher epoch", on: tookOver },
    { k: "5", text: stage === "done" ? `Same list → v${rec.outcome.version}` : "Same list → v1", on: stage === "done", cls: "done" },
  ];

  let hint;
  if (stage === "done") hint = "Done. Running it again starts a fresh namespace with new hospital processes, so nothing from this run carries over.";
  else if (!rec) hint = "Starts four fresh hospital processes and a coordinator that will lock A, B and C, then pause just before publishing.";
  else if (stage === "starting" || stage === "training") hint = "Starting the hospitals and training. D's update will be held back on purpose.";
  else if (stage === "waiting") hint = `Waiting for the window's deadline${remaining != null ? `: ${remaining.toFixed(0)} s left` : ""}. D's update is being held back, so the window will close with A, B and C.`;
  else if (stage === "armed") hint = "C is paused at the lock point. Nothing is published yet. Go ahead.";
  else if (stage === "waiting-for-lease") hint = "A keeps asking etcd for the role and keeps being refused until C's lease runs out.";
  else hint = "A is finishing C's job from the record in etcd, then everything is checked.";

  return (
    <>
      <div className="panel">
        <div className="track5">
          {cards.map((card) => (
            <div key={card.k} className={`card ${card.on ? card.cls || "" : "wait"}`}>
              <div className="k">{card.k}</div>
              {card.text}
            </div>
          ))}
        </div>
        <div className="row" style={{ marginTop: 20, flexWrap: "wrap" }}>
          {stage === "armed" || (killed && stage !== "done") ? (
            <button className="btn danger" disabled={stage !== "armed" || pending} onClick={() => run("/api/recover/kill")}>
              {killed ? "Coordinator killed" : "Kill coordinator"}
            </button>
          ) : (
            <button className="btn primary" disabled={blocked || pending} onClick={() => run("/api/recover/arm")}>
              {arming ? <><span className="spinner" /> Getting to the lock point…</> : stage === "done" ? "Run it again" : "Arm the scenario"}
            </button>
          )}
          <span className="muted" style={{ fontSize: 14.5, flex: 1, minWidth: 260 }}>{hint}</span>
        </div>
        <p className="faint" style={{ fontSize: 13, margin: "10px 0 0" }}>
          The kill button unlocks only when the run is paused at the lock point, so the timing never depends on a fast click.
        </p>
        {error && <div className="error">{error}</div>}
        <div className="hr" />
        <div className="label">Checked after recovery</div>
        <div className="checks">
          {CHECKS.map((label) => {
            const check = rec?.checks?.find((c) => c.label === label);
            return (
              <div key={label} className={`check${check ? "" : " pending"}`}>
                <span className={`i ${check ? (check.ok ? "teal" : "red") : ""}`}>{check ? (check.ok ? "✓" : "✗") : "○"}</span>
                <span>
                  {label}
                  {check && <small>{check.detail}</small>}
                </span>
              </div>
            );
          })}
        </div>
        <div className="note" style={{ marginTop: 18 }}>
          In this scenario D's update is held back on purpose; D did not crash. Killing the coordinator process does not stop
          C's hospital process or its voter: only the coordinator role dies.
        </div>
      </div>
      <Feed screens={["recover"]} />
    </>
  );
}

export default function Recover({ index, go }) {
  const { state } = useLab();
  const rec = state?.recover;
  const run = state?.cluster?.run;
  const passed = rec?.checks ? rec.checks.filter((c) => c.ok).length : null;
  const epochs = rec?.new_fence ? `${rec.old_fence.epoch} → ${rec.new_fence.epoch}` : rec?.old_fence ? `${rec.old_fence.epoch} → ?` : "1 → 2";
  return (
    <Screen
      index={index}
      go={go}
      flag
      eyebrow={`Step ${index + 1} of 8 · The main event`}
      title="Kill the coordinator. The same result still lands, once."
      watch="the version list ending as [0, 1], not [0, 1, 2]."
      next="Next: serve"
      stats={
        <>
          <Stat n={epochs} label="epoch" />
          <Stat n={rec && run ? `[${run.versions.join(", ")}]` : "[0, 1]"} label="versions in etcd" />
          <Stat n={passed != null ? `${passed} / ${rec.checks.length}` : `– / ${CHECKS.length}`} label="checks pass" tone={passed != null ? (passed === rec.checks.length ? "teal" : "red") : ""} />
        </>
      }
      panel={
        <LabGate what="The recovery scenario">
          <Scenario />
        </LabGate>
      }
      source={
        <>
          Source: a live coordinator-death scenario on this machine (the T5.3 freeze barrier): a real coordinator process killed
          with no warning, the hospitals and voters left running, every answer read back from etcd. In this demo A is the
          hospital standing by to take over; etcd decides when it may.
        </>
      }
    >
      <p>
        The coordinator has locked in which updates go into v1 — A, B and C — and pauses just before publishing. We kill it.
      </p>
      <p>
        Its lease runs out, another hospital takes over with a higher epoch, reads the locked list from the shared history,
        and publishes exactly that list. The old coordinator can no longer write anything.
      </p>
    </Screen>
  );
}
