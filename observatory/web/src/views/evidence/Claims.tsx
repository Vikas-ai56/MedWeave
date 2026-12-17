import { useState } from "react";

import { Provenance, Segmented, Status, type Tone } from "../../components/ui";
import { recorded } from "../../records/recorded";
import { download, toCsv } from "../../lib/csv";
import { openEvidence } from "../../state/evidence";

const tone = (status: string): Tone => (status.startsWith("measured (negative") ? "warn" : status.startsWith("measured") || status === "derived" ? "ok" : status === "planned" ? "off" : "info");

export default function Claims() {
  const [filter, setFilter] = useState<"all" | "measured" | "open">("all");
  const claims = recorded.claims.filter((c) => filter === "all" || (filter === "measured" ? c.status.startsWith("measured") || c.status === "derived" : !c.status.startsWith("measured") && c.status !== "derived"));
  return (
    <div className="stage">
      <header className="stage-head">
        <div className="row">
          <span className="label">Evidence › Claims</span>
          <Provenance kind="recorded-aws" detail={`evidences/manifest.csv @ ${recorded.ref} ${recorded.commit}`} />
        </div>
        <h1>Every claim, with the files behind it.</h1>
        <p className="lede">The paper's evidence manifest: each claim names its experiment, the raw record, the script that processed it, and the table and figure it produced.</p>
      </header>
      <div className="spread">
        <Segmented
          label="Filter claims"
          value={filter}
          onChange={setFilter}
          options={[
            { value: "all", label: `All ${recorded.claims.length}` },
            { value: "measured", label: "Measured or derived" },
            { value: "open", label: "Planned or mapped" },
          ]}
        />
        <button type="button" className="btn ghost small" onClick={() => download("claims.csv", toCsv(recorded.claims.map((c) => ({ ...c }))))}>
          CSV
        </button>
      </div>
      <ol className="claims">
        {claims.map((c) => (
          <li key={c.claim_id}>
            <button
              type="button"
              onClick={() =>
                openEvidence({
                  title: c.claim_id,
                  kind: c.status.includes("local") ? "recorded-local" : c.experiment_id.includes("G3") ? "recorded-aws" : "recorded-local",
                  statement: c.claim,
                  claims: [c.claim_id],
                })
              }
            >
              <span className="mono id">{c.claim_id}</span>
              <span className="text">{c.claim}</span>
              <Status tone={tone(c.status)}>{c.status}</Status>
            </button>
          </li>
        ))}
      </ol>
    </div>
  );
}
