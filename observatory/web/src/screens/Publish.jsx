import { LETTER, ownerOf, short, useAction, useLab } from "../api.jsx";
import { Feed, LabGate } from "../components/Feed.jsx";
import { Screen, Stat } from "../components/Frame.jsx";

const SITES = ["inst-1", "inst-2", "inst-3", "inst-4"];

function line(round, kind) {
  return round?.lines?.find((l) => l.kind === kind);
}

function Pipeline() {
  const { state } = useLab();
  const { run, error, pending } = useAction();
  const round = state.publish;
  const result = round?.result;
  const trained = line(round, "trained");
  const offered = round?.lines?.filter((l) => l.kind === "offered") || [];
  const frozen = line(round, "frozen");
  const outcome = line(round, "outcome");
  const settled = line(round, "settled");
  const running = state.operation === "publish round";
  const weights = Object.fromEntries(outcome?.weights || []);
  const samples = Object.fromEntries((trained?.attempts || []).map((a) => [a.owner, a.summary?.num_samples]));
  const regions = result?.copies?.regions || [];
  const blocked = Boolean(state.operation) || state.recover?.stage === "armed" || (state.cluster.up ?? 0) < 5;

  return (
    <>
      <div className="panel">
        {!round ? (
          <div className="empty" style={{ padding: "6px 0 22px" }}>
            <h3>No round has run yet</h3>
            <p style={{ margin: "0 auto 16px", maxWidth: 560 }}>
              One click starts a coordinator process. It opens a window on v0, lets all four hospitals train at once, then
              averages, copies and publishes. About 40 seconds on real images, including the check at the end.
            </p>
          </div>
        ) : null}
        <div className="pipe">
          <div className={`stage${offered.length ? "" : " wait"}`}>
            <div className="h">1 · Updates</div>
            <div className="lines">
              {SITES.map((site) => {
                const admitted = offered.find((o) => ownerOf(o.contribution) === LETTER[site]);
                return (
                  <div key={site}>
                    {admitted ? (admitted.verdict === "accepted" ? <span className="teal">✓</span> : <span className="red">✗</span>) : <span className="faint">·</span>} {LETTER[site]}{" "}
                    {weights[site] != null ? `${Math.round(weights[site] * 100)}%` : ""}
                  </div>
                );
              })}
            </div>
            <div className="muted" style={{ fontSize: 13.5, marginTop: 8 }}>
              {trained ? `${samples["inst-1"]} images each` : running ? "training…" : "waiting"}
            </div>
          </div>
          <div className="sep">›</div>
          <div className={`stage${frozen ? "" : " wait"}`}>
            <div className="h">2 · Average</div>
            <div style={{ fontSize: 16, lineHeight: 1.45 }}>Weighted by images trained</div>
            <div className="tag muted" style={{ marginTop: 12 }}>
              {result ? (
                <>candidate<br />{short(result.copies.digest)}</>
              ) : frozen ? (
                `list locked: ${frozen.window.frozen.map(ownerOf).join(", ")}`
              ) : (
                "—"
              )}
            </div>
          </div>
          <div className="sep">›</div>
          <div className={`stage${outcome ? "" : " wait"}`}>
            <div className="h">3 · Copies</div>
            <div className="lines">
              {SITES.map((site) => (
                <div key={site}>
                  {regions.includes(site) ? <span className="teal">✓</span> : <span className="faint">–</span>} store {LETTER[site]}
                </div>
              ))}
            </div>
            <div className="muted" style={{ fontSize: 13.5, marginTop: 8 }}>{result ? `${regions.length} verified, 3 needed` : "3 needed"}</div>
          </div>
          <div className="sep">›</div>
          <div className={`stage${outcome?.version ? " final" : " wait"}`}>
            <div className="h">4 · Commit</div>
            <div className="big">v0 → v{outcome?.version ?? 1}</div>
            <div className="muted" style={{ fontSize: 14, marginTop: 6 }}>one atomic write</div>
          </div>
        </div>
        <p style={{ fontSize: 15.5, lineHeight: 1.6, color: "var(--soft)", margin: "18px 0 0" }}>
          The commit checks, in the same step, that the coordinator still holds its pass and that the newest version is still
          v0. If either check fails, nothing changes.
        </p>
        <div className="hr" />
        <div className="label">Private side · each hospital's Head and Tail never join the average</div>
        <div className="privates">
          {SITES.map((site) => {
            const verdict = settled ? Object.values(settled.settled[site] || {})[0] : null;
            return (
              <div className="card" key={site}>
                <b>{LETTER[site]}</b>
                <div className={verdict === "promoted" ? "teal" : verdict ? "red" : "faint"} style={{ fontSize: 15, marginTop: 4 }}>
                  {verdict === "promoted" ? "staged → kept" : verdict ? `staged → ${verdict}` : trained ? "staged" : "—"}
                </div>
              </div>
            );
          })}
        </div>
        <p className="muted" style={{ fontSize: 14, margin: "12px 0 0", lineHeight: 1.55 }}>
          Finishing training is not the same as being committed. A staged Head and Tail is kept only after v1 exists in etcd;
          if the commit fails, it is thrown away.
        </p>
        <div className="hr" />
        <div className="row" style={{ flexWrap: "wrap" }}>
          <button className="btn primary" disabled={blocked || pending} onClick={() => run("/api/publish")}>
            {running ? <><span className="spinner" /> Round running…</> : round ? "Run another round" : "Run a round"}
          </button>
          {result && (
            <span className={Object.values(result.matches).every(Boolean) ? "teal" : "red"} style={{ fontSize: 15 }}>
              {Object.values(result.matches).every(Boolean) ? "✓ Equal to the same work trained alone, Backbone and all four private parts" : "✗ Differs from the reference"}
            </span>
          )}
          {!running && (state.cluster.up ?? 0) < 5 && <span className="muted">Bring every voter back on screen 1 first.</span>}
        </div>
        {error && <div className="error">{error}</div>}
      </div>
      <Feed screens={["publish"]} />
    </>
  );
}

export default function Publish({ index, go }) {
  const { state } = useLab();
  const round = state?.publish;
  const offered = round?.lines?.filter((l) => l.kind === "offered" && l.verdict === "accepted").length;
  const head = state?.cluster?.run?.head;
  return (
    <Screen
      index={index}
      go={go}
      title="Four updates become one new version, exactly once."
      watch="v1 appearing only after the copies check out."
      next="Next: kill the coordinator"
      stats={
        <>
          <Stat n={round ? `${offered} / 4` : "– / 4"} label="updates admitted" />
          <Stat n="3" label="copies required" />
          <Stat n={head != null && round ? `v${head}` : "–"} label="newest version in etcd" tone={head ? "gold" : ""} />
        </>
      }
      panel={
        <LabGate what="Publishing">
          <Pipeline />
        </LabGate>
      }
      source={
        <>
          Source: the coordinator process's own report, the etcd transaction and the local artifact stores (one folder per
          hospital standing in for its region). Fingerprints are shortened; hover for the full SHA-256 in the record.
          {round ? ` Data: ${round.data}, ${round.budget} batches per hospital.` : ""}
        </>
      }
    >
      <p>
        The four Backbone updates are averaged, each weighted by how many images it trained on. The result is copied to
        storage and checked by its fingerprint.
      </p>
      <p>Only when three copies check out does one atomic write in etcd make it the official v1.</p>
    </Screen>
  );
}
