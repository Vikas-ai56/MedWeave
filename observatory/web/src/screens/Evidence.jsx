import { useFetch } from "../api.jsx";
import { Screen } from "../components/Frame.jsx";

const FAULT_NAMES = { "drop-reply": "dropped reply", duplicate: "duplicate", delay: "delay", reorder: "reorder", exhaust: "retries used up" };

function Session({ session }) {
  const rows = [];
  if (session.overlap_ms != null) rows.push([`${session.overlap_ms.toLocaleString()} ms`, `all four training at once in the live round; ${session.publish_matches ? "equal to" : "DIFFERENT from"} the reference`]);
  if (session.recover_checks) rows.push([`${session.recover_checks[0]} / ${session.recover_checks[1]}`, `recovery checks passed; C's lease lapsed in ${session.lease_lapse_s} s`]);
  if (session.faults) {
    const names = Object.entries(session.faults).map(([k, v]) => `${FAULT_NAMES[k]} ${k === "exhaust" ? "stopped safely" : v ? "equal" : "DIFFERENT"}`);
    rows.push([`${Object.keys(session.faults).length} faults`, names.join(" · ")]);
  }
  if (session.urgent_p95_ms != null) rows.push([`${session.urgent_p95_ms} ms`, "urgent wait (p95) under the mixed load"]);
  if (!rows.length) return null;
  return (
    <div className="panel">
      <div className="label">Run during this demo, on this machine</div>
      <table className="table">
        <tbody>
          {rows.map(([value, label]) => (
            <tr key={label}>
              <td className="teal" style={{ width: 130 }}>{value}</td>
              <td className="muted">{label}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export default function Evidence({ index, go }) {
  const { data, error } = useFetch("/api/evidence");
  return (
    <Screen
      index={index}
      go={go}
      title="What we proved, and what we haven't yet."
      next="Back to overview"
      stats={
        data && (
          <div style={{ display: "grid", gap: 16, width: "100%" }}>
            {data.headlines.map((h) => (
              <div key={h.label} style={{ display: "grid", gridTemplateColumns: "150px 1fr", gap: 12, alignItems: "baseline" }}>
                <div className="stat"><div className="n" style={{ fontSize: 26 }}>{h.value}</div></div>
                <div className="muted" style={{ fontSize: 14.5, lineHeight: 1.35 }} title={h.source}>
                  {h.label}
                  <div className="tag faint" style={{ marginTop: 3 }}>{h.revision} · {h.date}</div>
                </div>
              </div>
            ))}
          </div>
        )
      }
      panel={
        <>
          <div className="panel">
            <div className="label">The eight system properties</div>
            {error && <div className="error">{error}</div>}
            {data && (
              <table className="table">
                <thead>
                  <tr><th>Property</th><th>Status</th><th>Evidence</th><th>Where</th></tr>
                </thead>
                <tbody>
                  {data.properties.map((p) => (
                    <tr key={p.property}>
                      <td>{p.property}</td>
                      <td className={`status-${p.status.toLowerCase()}`}>{p.status}</td>
                      <td className="muted">{p.evidence}</td>
                      <td className="tag faint" style={{ whiteSpace: "nowrap" }}>{p.items}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
            {data && (
              <div className="note" style={{ marginTop: 18 }}>
                <b>{data.honest.title}.</b> {data.honest.text} <span className="tag faint">({data.honest.source}, {data.honest.revision})</span>
              </div>
            )}
          </div>
          {data && <Session session={data.session} />}
        </>
      }
      source={
        <>
          Source: recorded runs and test logs, each with the commit and date it was measured at. The "Where" column names the
          item in docs/distributed/PROGRESS.md that holds the full evidence; the WORKLOG entry of the same date has the command
          and the log file.
        </>
      }
    >
      <p>
        Every number here comes from a saved run, with its commit and date. Anything not measured yet is marked pending
        instead of guessed.
      </p>
      <p>Whatever you ran in this demo is listed underneath, separately, so it is never mixed up with the record.</p>
    </Screen>
  );
}
