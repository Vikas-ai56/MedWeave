import { useAction, useLabState } from "../../api/lab";
import { Feed, LabGate } from "../../components/lab";
import { ErrorLine, Figure, Provenance, Status } from "../../components/ui";
import { letterOf } from "../../domain/sites";

function Live() {
  const state = useLabState()!;
  const { run, pending, error } = useAction();
  const coordinator = state.cluster.coordinator;
  const voters = state.cluster.voters;
  const busy = Boolean(state.operation) || state.recover?.stage === "armed";
  const leader = voters.find((v) => v.raft_leader);
  const up = state.cluster.up ?? voters.filter((v) => v.up).length;

  return (
    <div className="stack" style={{ gap: 20 }}>
      <div className="figures">
        <Figure value={`${up} / 5`} label="etcd voters up" tone={up >= 3 ? "ok" : "bad"} />
        <Figure value={leader ? leader.letter : "—"} label="Raft leader (orders etcd writes)" />
        <Figure value={coordinator ? coordinator.letter : "none"} label={coordinator ? `coordinator, epoch ${coordinator.epoch}` : "coordinator (only while a round runs)"} />
      </div>

      <section className="sites-grid" aria-label="Training sites">
        {state.hospitals.map((h) => {
          const leads = coordinator?.holder === h.site;
          const down = h.pid != null && h.alive === false;
          return (
            <div key={h.site} className={`site-card${leads ? " leads" : ""}${down ? " down" : ""}`} style={{ ["--c" as string]: `var(--site-${h.letter.toLowerCase()})` }}>
              <div className="spread">
                <b>{h.name}</b>
                {leads && <span className="chip">coordinator</span>}
              </div>
              <span className="small muted">owner · provider · voter</span>
              {leads && coordinator ? (
                <span className="small mono">
                  epoch {coordinator.epoch} · lease {coordinator.lease_ttl > 0 ? `${coordinator.lease_ttl} s left` : "ending"}, renewed every second
                </span>
              ) : (
                <span className="small">
                  own data shard{h.pid ? <span className="faint mono"> · pid {h.pid}</span> : null}
                </span>
              )}
              <span className="small muted">
                trains with {h.trains_with}'s help · computes for {h.computes_for}
              </span>
              {down && <Status tone="bad">process stopped</Status>}
            </div>
          );
        })}
        <div className="site-card witness" style={{ ["--c" as string]: "var(--site-w)" }}>
          <b>Witness W</b>
          <span className="small muted">votes only</span>
          <span className="small">No data, no model, and it can never coordinate.</span>
        </div>
      </section>

      <section className="stack" style={{ gap: 12 }}>
        <div className="spread">
          <span className="label">
            etcd voters · click one to stop it, again to start it{state.cluster.term ? ` · Raft term ${state.cluster.term}` : ""}
          </span>
        </div>
        <div className="voters">
          {["A", "B", "C", "D", "W"].map((letter) => {
            const voter = voters.find((v) => v.letter === letter);
            if (!voter) return null;
            return (
              <button
                key={letter}
                type="button"
                className={`voter${voter.up ? "" : " down"}${voter.raft_leader ? " leader" : ""}`}
                style={{ ["--c" as string]: `var(--site-${letter.toLowerCase()})` }}
                disabled={busy || pending}
                aria-label={`${voter.up ? "Stop" : "Start"} voter ${letter}${voter.raft_leader ? ", current Raft leader" : ""}`}
                onClick={() => run(`/api/voters/${voter.name}/toggle`)}
              >
                <span className="c">{letter}</span>
                <small>{voter.up ? (voter.raft_leader ? "leader" : `pid ${voter.pid}`) : "stopped"}</small>
              </button>
            );
          })}
        </div>
        <p className="small muted" style={{ maxWidth: "70ch" }}>
          With two voters stopped the other three still agree and elect a new leader in about a second. Stop a third and every write waits until one
          comes back. Stopping a voter only stops its etcd process; the hospital's training process keeps running.
        </p>
        {error && <ErrorLine>{error}</ErrorLine>}
      </section>

      {!coordinator && (
        <div className="note">
          Nobody is coordinating right now. The role exists only while a round runs: a hospital writes a claim into etcd under a short lease. Run a round
          under Training › Publish or Resilience › Recover to see it.
        </div>
      )}
      <Feed screens={["cluster"]} />
    </div>
  );
}

export default function Cluster() {
  const state = useLabState();
  return (
    <div className="stage">
      <header className="stage-head">
        <div className="row">
          <span className="label">Resilience › Cluster</span>
          <Provenance kind="live-local" detail="Five etcd voters and four hospital processes on this machine, not in separate regions" />
        </div>
        <h1>Four hospitals, one witness, no fixed server.</h1>
        <p className="lede">
          Five voters keep one shared history in etcd and any three can agree on a change. Two roles are easy to confuse: etcd's Raft leader orders the
          writes, while the coordinator is a hospital holding a short lease to run one round. They can sit on different sites, and either can move.
        </p>
      </header>
      <LabGate what="The cluster view">
        <Live />
      </LabGate>
      {state && <p className="small faint">Data: {state.env.data}. Read every 500 ms from each voter's Raft status and the run's leader key.</p>}
      <p className="small faint">Letters: {["inst-1", "inst-2", "inst-3", "inst-4"].map((id) => `${letterOf(id)} = ${id}`).join(" · ")}.</p>
    </div>
  );
}
