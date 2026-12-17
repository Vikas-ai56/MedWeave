import { claim, recorded } from "../records/recorded";
import { closeEvidence, useEvidenceRequest } from "../state/evidence";
import { toCsv, download } from "../lib/csv";
import { Sheet } from "./Sheet";
import { Kv, Provenance } from "./ui";

export function EvidenceInspector() {
  const request = useEvidenceRequest();
  if (!request) return null;
  const { source } = request;
  const claims = (request.claims ?? []).map(claim).filter((c) => c !== undefined);
  const columns = request.rows?.length ? Object.keys(request.rows[0]!) : [];
  return (
    <Sheet title={request.title} kicker="Evidence" onClose={closeEvidence}>
      <div className="row">
        <Provenance kind={request.kind} />
      </div>
      <p style={{ fontSize: 15.5, lineHeight: 1.55 }}>{request.statement}</p>
      {source && (
        <section className="stack" style={{ gap: 10 }}>
          <span className="label">Source</span>
          <Kv
            rows={[
              ...(source.path ? [["file", source.path] as [string, string]] : []),
              ...(source.environment ? [["environment", source.environment] as [string, string]] : []),
              ...(source.date ? [["measured", source.date] as [string, string]] : []),
              ...(source.ref ? [["git ref", `${source.ref} @ ${source.commit ?? recorded.commit}`] as [string, string]] : []),
            ]}
          />
        </section>
      )}
      {claims.length > 0 && (
        <section className="stack" style={{ gap: 12 }}>
          <span className="label">Claims in the evidence manifest</span>
          {claims.map((c) => (
            <div key={c.claim_id} className="claim">
              <div className="spread">
                <b className="mono">{c.claim_id}</b>
                <span className="faint small">{c.status}</span>
              </div>
              <p className="small" style={{ margin: "6px 0 8px", color: "var(--text-2)" }}>{c.claim}</p>
              <Kv
                rows={[
                  ["experiment", c.experiment_id],
                  ["raw", c.raw || "—"],
                  ["script", c.script || "—"],
                  ["processed", c.processed || "—"],
                  ["figure", c.figure || "—"],
                ]}
              />
            </div>
          ))}
        </section>
      )}
      {request.note && <div className="note">{request.note}</div>}
      {request.rows && request.rows.length > 0 && (
        <section className="stack" style={{ gap: 10 }}>
          <div className="spread">
            <span className="label">Rows ({request.rows.length})</span>
            <button type="button" className="btn small" onClick={() => download(`${request.title.replace(/\W+/g, "-").toLowerCase()}.csv`, toCsv(request.rows!))}>
              Export CSV
            </button>
          </div>
          <div style={{ overflow: "auto", maxHeight: 360 }}>
            <table className="table">
              <thead>
                <tr>{columns.map((c) => <th key={c}>{c}</th>)}</tr>
              </thead>
              <tbody>
                {request.rows.slice(0, 200).map((row, i) => (
                  <tr key={i}>{columns.map((c) => <td key={c} className="mono small">{String(row[c] ?? "")}</td>)}</tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
      <p className="faint small">
        Recorded bundle {recorded.ref} @ {recorded.commit}, built {recorded.generated} by <code>python -m observatory.evidence_bundle</code>. A
        recorded AWS number describes that run, not the cluster's state now.
      </p>
    </Sheet>
  );
}
