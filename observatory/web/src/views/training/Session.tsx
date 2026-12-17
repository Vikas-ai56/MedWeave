import { useEffect, useMemo, useState } from "react";

import { getJson, ApiError } from "../../api/http";
import type { SessionSnapshot, TurnStatus } from "../../api/types";
import { Empty, ErrorLine, Kv, Provenance, Segmented, Status, type Tone } from "../../components/ui";
import { simulateSnapshot } from "../../records/simulateSession";
import { cityOf, letterOf, site } from "../../domain/sites";
import { download, toCsv } from "../../lib/csv";
import { pct } from "../../lib/format";

type Source = "database" | "simulation";

const TURN_TONE: Record<TurnStatus, Tone> = { completed: "ok", failed: "bad", active: "info", pending: "off" };
const STEP_TONE: Record<string, Tone> = { done: "ok", active: "info", pending: "off", skipped: "off", failed: "bad" };

function useSnapshot(source: Source) {
  const [snapshot, setSnapshot] = useState<SessionSnapshot | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [lastOk, setLastOk] = useState<number | null>(null);
  const [origin] = useState(() => Date.now());

  useEffect(() => {
    setSnapshot(null);
    setError(null);
    let alive = true;
    const tick = async () => {
      if (source === "simulation") {
        setSnapshot(simulateSnapshot(Date.now(), origin));
        setLastOk(Date.now());
        return;
      }
      try {
        const next = await getJson<SessionSnapshot>("/session/api/dashboard", 5000);
        if (!alive) return;
        setSnapshot(next);
        setError(null);
        setLastOk(Date.now());
      } catch (failure) {
        if (alive) setError(failure instanceof ApiError ? failure.message : String(failure));
      }
    };
    void tick();
    const timer = setInterval(tick, source === "simulation" ? 500 : 2000);
    return () => {
      alive = false;
      clearInterval(timer);
    };
  }, [source, origin]);

  return { snapshot, error, lastOk };
}

function Weave({ snapshot }: { snapshot: SessionSnapshot }) {
  const owner = snapshot.session?.current_owner;
  const peer = snapshot.session?.current_peer;
  const r = 120;
  const pos = (i: number, n: number) => [160 + r * Math.cos((i / n) * Math.PI * 2 - Math.PI / 2), 150 + r * Math.sin((i / n) * Math.PI * 2 - Math.PI / 2)] as const;
  const nodes = snapshot.institutions.map((inst, i) => ({ inst, at: pos(i, snapshot.institutions.length) }));
  const from = nodes.find((n) => n.inst.id === owner);
  const to = nodes.find((n) => n.inst.id === peer);
  const turn = snapshot.current_turn;
  return (
    <svg viewBox="0 0 320 300" className="weave" role="img" aria-label={owner && peer ? `${owner} trains, ${peer} computes the Backbone` : "No turn running"}>
      <circle cx={160} cy={150} r={r} className="ring" />
      {from && to && (
        <path
          d={`M${from.at[0]},${from.at[1]} Q160,150 ${to.at[0]},${to.at[1]}`}
          className={`link ${turn?.status === "failed" ? "failed" : ""}`}
        />
      )}
      {nodes.map(({ inst, at }) => (
        <g key={inst.id} transform={`translate(${at[0]},${at[1]})`} className={`node ${inst.status} ${inst.role}`}>
          <circle r={inst.role === "idle" ? 16 : 20} style={{ stroke: site(inst.id)?.color }} />
          <text textAnchor="middle" y={5} className="letter">
            {letterOf(inst.id)}
          </text>
          <text textAnchor="middle" y={inst.role === "idle" ? 34 : 38} className="role">
            {inst.role === "owner" ? "trains" : inst.role === "peer" ? "computes" : inst.status}
          </text>
        </g>
      ))}
    </svg>
  );
}

function Turns({ snapshot, simulated }: { snapshot: SessionSnapshot; simulated: boolean }) {
  const [filter, setFilter] = useState<"all" | TurnStatus>("all");
  const turns = snapshot.turns.filter((t) => filter === "all" || t.status === filter);
  return (
    <section className="chart-card">
      <div className="spread" style={{ flexWrap: "wrap", gap: 10 }}>
        <h3>Turns</h3>
        <div className="row" style={{ gap: 6 }}>
          <Segmented
            label="Filter turns"
            value={filter}
            onChange={setFilter}
            options={[
              { value: "all", label: `All ${snapshot.turns.length}` },
              { value: "completed", label: "Completed" },
              { value: "failed", label: "Failed" },
              { value: "active", label: "Running" },
            ]}
          />
          <button
            type="button"
            className="btn ghost small"
            disabled={!snapshot.turns.length}
            onClick={() => download(`${simulated ? "simulated-" : ""}session-${snapshot.session?.id ?? "turns"}.csv`, toCsv(snapshot.turns.map((t) => ({ ...t }))))}
          >
            CSV
          </button>
        </div>
      </div>
      <ol className="turn-strip" aria-label="Turn timeline">
        {snapshot.turns.map((t, i) => (
          <li key={i} data-status={t.status} title={`Round ${t.round}: ${t.owner} → ${t.peer}, ${t.status}`} />
        ))}
      </ol>
      {turns.length === 0 ? (
        <p className="small muted">No turns match.</p>
      ) : (
        <div style={{ maxHeight: 320, overflow: "auto" }}>
          <table className="table">
            <thead>
              <tr>
                <th>round</th>
                <th>owner → peer</th>
                <th>status</th>
                <th className="n">Backbone</th>
                <th className="n">loss</th>
                <th className="n">accuracy</th>
                <th className="n">seconds</th>
              </tr>
            </thead>
            <tbody>
              {[...turns].reverse().map((t, i) => (
                <tr key={i}>
                  <td className="mono">{t.round}</td>
                  <td>
                    {letterOf(t.owner)} → {letterOf(t.peer)}
                  </td>
                  <td>
                    <Status tone={TURN_TONE[t.status]}>{t.status}</Status>
                    {t.error && <div className="small bad">{t.error}</div>}
                  </td>
                  <td className="n mono">
                    v{t.backbone_version}
                    {t.version_after != null ? ` → v${t.version_after}` : ""}
                  </td>
                  <td className="n mono">{t.loss?.toFixed(3) ?? "—"}</td>
                  <td className="n mono">{pct(t.accuracy)}</td>
                  <td className="n mono">{t.seconds?.toFixed(1) ?? "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}

export default function Session() {
  const [source, setSource] = useState<Source>("database");
  const { snapshot, error, lastOk } = useSnapshot(source);
  const simulated = source === "simulation";
  const stale = !simulated && lastOk != null && error != null;
  const now = Date.now();
  const age = lastOk ? Math.round((now - lastOk) / 1000) : null;
  const turn = snapshot?.current_turn;
  const institutions = useMemo(() => snapshot?.institutions ?? [], [snapshot]);

  return (
    <div className="stage">
      <header className="stage-head">
        <div className="row">
          <span className="label">Training › Session</span>
          <Provenance kind={simulated ? "simulation" : "live-local"} detail={simulated ? "Invented numbers that move like a real session" : "The coordinator's metadata database, read-only"} />
        </div>
        <h1>The sequential session, turn by turn.</h1>
        <p className="lede">
          The original MedWeave session runs one owner at a time over Flower: an owner trains, a peer computes the Backbone, a checkpoint is saved. This
          panel reads the coordinator's database as it runs.
        </p>
      </header>

      <div className="spread" style={{ flexWrap: "wrap", gap: 12 }}>
        <Segmented
          label="Source"
          value={source}
          onChange={setSource}
          options={[
            { value: "database", label: "Coordinator database" },
            { value: "simulation", label: "Simulation" },
          ]}
        />
        <span className="small faint">
          {simulated ? "Simulated: accuracy and loss are invented curves." : lastOk ? `Updated ${age}s ago` : "Waiting for the first answer"}
        </span>
      </div>

      {stale && <ErrorLine>Lost contact with the session API ({error}). Showing the last snapshot from {age}s ago.</ErrorLine>}

      {!snapshot && !error && (
        <div className="view-loading">
          <span className="spinner" /> Reading the session
        </div>
      )}
      {!snapshot && error && (
        <Empty title="The session API is not answering">
          This view reads <code>/session/api/dashboard</code> from the Observatory backend. Start it with <code>python -m observatory</code>, or switch to the
          simulation, which is labelled as one.
        </Empty>
      )}
      {snapshot && !snapshot.database_exists && (
        <Empty
          title="No coordinator database yet"
          action={
            <button type="button" className="btn" onClick={() => setSource("simulation")}>
              Show the simulation
            </button>
          }
        >
          Run a session with <code>coordinator/flower_app/run_local.sh</code>; the database appears at <code>~/.medweave/coordinator/medweave.db</code> or{" "}
          <code>MEDWEAVE_DB</code>.
        </Empty>
      )}
      {snapshot && snapshot.database_exists && !snapshot.session && <Empty title="The database has no session yet">It fills in when the coordinator starts one.</Empty>}

      {snapshot?.session && (
        <>
          <div className="session-top">
            <Weave snapshot={snapshot} />
            <div className="stack" style={{ gap: 16 }}>
              <Kv
                rows={[
                  ["session", <span className="mono">{snapshot.session.id}</span>],
                  ["status", <Status tone={snapshot.session.status === "failed" ? "bad" : snapshot.session.status === "completed" ? "ok" : "info"}>{snapshot.session.status}</Status>],
                  ["round", `${snapshot.session.current_round} of ${snapshot.session.num_rounds}`],
                  ["turns completed", `${snapshot.session.completed_turns} of ${snapshot.session.total_turns}`],
                  ["Backbone", snapshot.model?.backbone_version != null ? `v${snapshot.model.backbone_version}` : "—"],
                  ["last checkpoint by", snapshot.model?.latest_checkpoint_by ?? "—"],
                  ["noise", snapshot.noise ? `${snapshot.noise.mechanism}, scale ${snapshot.noise.noise_scale}` : "none"],
                ]}
              />
              {turn && (
                <div className="stack" style={{ gap: 8 }}>
                  <span className="label">
                    Current turn · {cityOf(turn.owner) !== turn.owner ? letterOf(turn.owner) : turn.owner} trains, {letterOf(turn.peer)} computes
                  </span>
                  <ol className="steps">
                    {turn.steps.map((s) => (
                      <li key={s.key}>
                        <Status tone={STEP_TONE[s.state] ?? "off"}>{s.label}</Status>
                        {s.detail && <span className="small mono faint"> {s.detail}</span>}
                      </li>
                    ))}
                  </ol>
                  <div className="meter" aria-label={`${turn.batches_done} of ${turn.batches_total} batches`}>
                    <i style={{ width: `${(turn.batches_done / Math.max(1, turn.batches_total)) * 100}%` }} />
                  </div>
                </div>
              )}
            </div>
          </div>

          <section className="chart-card">
            <h3>Institutions</h3>
            <table className="table">
              <thead>
                <tr>
                  <th>institution</th>
                  <th>status</th>
                  <th>role</th>
                  <th className="n">trained</th>
                  <th className="n">computed for others</th>
                  <th>last contribution</th>
                </tr>
              </thead>
              <tbody>
                {institutions.map((i) => (
                  <tr key={i.id}>
                    <td>
                      <i className="swatch" style={{ background: site(i.id)?.color }} /> {i.name} <span className="faint mono small">{i.id}</span>
                    </td>
                    <td>
                      <Status tone={i.status === "offline" ? "bad" : i.status === "training" ? "info" : "ok"}>{i.status}</Status>
                    </td>
                    <td className="muted">{i.role}</td>
                    <td className="n mono">{i.contributions}</td>
                    <td className="n mono">{i.computations}</td>
                    <td className="small">
                      {i.last_contribution ? `round ${i.last_contribution.round}, ${pct(i.last_contribution.accuracy)}` : "—"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </section>

          <Turns snapshot={snapshot} simulated={simulated} />

          <section className="feed">
            <span className="label">Activity</span>
            <ol>
              {snapshot.events.map((e, i) => (
                <li key={i} className={e.type === "failure" ? "bad" : ""}>
                  <span className="t mono">{new Date(e.at).toLocaleTimeString()}</span>
                  <div>{e.message}</div>
                </li>
              ))}
            </ol>
          </section>
        </>
      )}
    </div>
  );
}
