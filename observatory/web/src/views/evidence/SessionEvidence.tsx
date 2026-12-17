import { useFetch, useLabState } from "../../api/lab";
import type { EvidenceData } from "../../api/types";
import { Empty, Status } from "../../components/ui";
import { LabProvenance } from "../../components/lab";
import { ms } from "../../lib/format";

export default function SessionEvidence() {
  const lab = useLabState();
  const { data, error, reload, loading } = useFetch<EvidenceData>("/api/evidence");
  const s = data?.session;
  const rows: [string, string | null, boolean | null][] = s
    ? [
        ["Four hospitals trained at once", s.overlap_ms != null ? `${ms(s.overlap_ms, 1)} of overlap` : null, s.overlap_ms != null ? s.overlap_ms > 0 : null],
        ["Published round equals the reference", s.publish_matches != null ? (s.publish_matches ? "Backbone and private parts equal" : "differs") : null, s.publish_matches ?? null],
        ["Coordinator recovery checks", s.recover_checks ? `${s.recover_checks[0]} of ${s.recover_checks[1]} pass` : null, s.recover_checks ? s.recover_checks[0] === s.recover_checks[1] : null],
        ["Lease lapse before takeover", s.lease_lapse_s != null ? `${s.lease_lapse_s} s` : null, s.lease_lapse_s != null ? true : null],
        [
          "Message faults equal to the no-fault run",
          s.faults ? `${Object.values(s.faults).filter(Boolean).length} of ${Object.keys(s.faults).length}` : null,
          s.faults ? Object.values(s.faults).every(Boolean) : null,
        ],
        ["Urgent wait, 95th percentile", s.urgent_p95_ms != null ? `${s.urgent_p95_ms} ms` : null, s.urgent_p95_ms != null ? true : null],
      ]
    : [];
  return (
    <div className="stage">
      <header className="stage-head">
        <div className="row">
          <span className="label">Evidence › This session</span>
          <LabProvenance />
        </div>
        <h1>What this session has shown so far.</h1>
        <p className="lede">Results of the live runs started from this page since the backend started. Each row fills in once its scenario has run.</p>
      </header>
      <div className="row">
        <button type="button" className="btn small" onClick={reload} disabled={loading}>
          Refresh
        </button>
        {lab && <span className="small faint">Lab {lab.phase}</span>}
      </div>
      {error && <Empty title="The backend is not answering">Session evidence comes from the Observatory backend. Recorded evidence is under Properties and Claims.</Empty>}
      {s && (
        <table className="table">
          <tbody>
            {rows.map(([label, value, ok]) => (
              <tr key={label}>
                <td>{label}</td>
                <td>{value == null ? <Status tone="off">not run yet</Status> : <Status tone={ok ? "ok" : "bad"}>{value}</Status>}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </div>
  );
}
