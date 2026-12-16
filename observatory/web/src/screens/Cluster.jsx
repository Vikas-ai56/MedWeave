import { useAction, useLab } from "../api.jsx";
import { Feed, LabGate } from "../components/Feed.jsx";
import { Screen, Stat } from "../components/Frame.jsx";

function Sites() {
  const { state } = useLab();
  const coordinator = state.cluster.coordinator;
  const voters = state.cluster.voters;
  const { run, error, pending } = useAction();
  const busy = Boolean(state.operation) || state.recover?.stage === "armed";
  const voterOf = (letter) => voters.find((v) => v.letter === letter);

  return (
    <>
      <div className="panel">
        <div className="label">Training sites</div>
        <div className="grid2">
          {state.hospitals.map((site) => {
            const leads = coordinator?.holder === site.site;
            return (
              <div key={site.site} className={`card site${leads ? " coord" : ""}${site.pid && !site.alive ? " down" : ""}`}>
                <h4>
                  {site.name}
                  {leads && <span className="pill">Coordinator</span>}
                </h4>
                <div className="roles">Owner · Provider · Voter</div>
                {leads ? (
                  <div className="tag gold">
                    epoch {coordinator.epoch} · lease {coordinator.lease_ttl > 0 ? `${coordinator.lease_ttl} s left` : "ending"} (renewed every second)
                  </div>
                ) : (
                  <div className="teal" style={{ fontSize: 14.5 }}>
                    Own data shard{site.pid ? <span className="faint tag"> · pid {site.pid}</span> : null}
                  </div>
                )}
                <div className="muted" style={{ fontSize: 13.5, marginTop: 6 }}>
                  Trains with {site.trains_with}'s help · computes for {site.computes_for}
                </div>
              </div>
            );
          })}
        </div>
        <div className="card spread" style={{ marginTop: 14, borderStyle: "dashed" }}>
          <b style={{ fontSize: 17 }}>Witness W</b>
          <span className="muted" style={{ fontSize: 14.5 }}>Votes only. No data, no model, and it can never coordinate.</span>
        </div>

        <div className="hr" />
        <div className="spread" style={{ marginBottom: 14 }}>
          <span className="label" style={{ margin: 0 }}>
            Shared history (etcd) · {state.cluster.up ?? 0} of 5 voters up
            {state.cluster.term ? <span className="faint tag"> · raft term {state.cluster.term}</span> : null}
          </span>
          <span className="muted" style={{ fontSize: 13 }}>
            <i className="dot replay" style={{ marginRight: 6 }} />
            orders the writes inside etcd
          </span>
        </div>
        <div className="voters">
          {["A", "B", "C", "D", "W"].map((letter) => {
            const voter = voterOf(letter);
            if (!voter) return null;
            return (
              <button key={letter} className={`voter${voter.up ? "" : " down"}`} disabled={busy || pending}
                title={voter.up ? `Stop voter ${letter}` : `Start voter ${letter} again`} onClick={() => run(`/api/voters/${voter.name}/toggle`)}>
                <span className={`c${voter.raft_leader ? " leader" : ""}`}>{letter}</span>
                <small>{voter.up ? `pid ${voter.pid}` : "stopped"}</small>
              </button>
            );
          })}
        </div>
        <p className="muted" style={{ fontSize: 14, lineHeight: 1.55, margin: "14px 0 0" }}>
          Click a voter to stop it, and again to bring it back. With two stopped the other three still agree and pick a new
          etcd leader in about a second; stop a third and every write waits.
        </p>
        {error && <div className="error">{error}</div>}
      </div>
      {!coordinator && (
        <div className="note" style={{ marginTop: 14 }}>
          <b>Nobody is coordinating right now.</b> The coordinator role only exists while a round runs: a hospital writes a
          claim into etcd under a short lease. Start a round on screen 5 or 6 and come back to see the gold ring.
        </div>
      )}
      <div style={{ marginTop: 18 }}>
        <Feed screens={["cluster"]} />
      </div>
    </>
  );
}

export default function Cluster({ index, go }) {
  const { state } = useLab();
  const cluster = state?.cluster;
  return (
    <Screen
      index={index}
      go={go}
      title="Four hospitals. One witness. No fixed server."
      watch="the gold ring. It marks the coordinator, and it can move."
      next="Next: one batch"
      stats={
        <>
          <Stat n={cluster?.voters?.length ? cluster.up : "–"} label="voters up" tone={cluster?.up >= 3 ? "teal" : cluster?.voters?.length ? "red" : ""} />
          <Stat n="3" label="needed to agree" />
          <Stat n="4" label="training sites" />
        </>
      }
      panel={
        <LabGate what="This screen">
          <Sites />
        </LabGate>
      }
      source={
        <>
          Source: live etcd state, read every 300 ms from each voter (raft status) and from the run's leader key. All
          processes run on this machine, not in separate regions. Data: {state?.env?.data || "…"}.
        </>
      }
    >
      <p>
        Each hospital runs its own process with its own images. Five voters — the four hospitals plus a witness that holds
        no data — keep one shared history in etcd. Any three of them can agree on a change.
      </p>
      <p>
        One hospital coordinates a round, but only while its lease lasts. If it stops renewing, the job is open to someone
        else. There is no central server to lose.
      </p>
    </Screen>
  );
}
