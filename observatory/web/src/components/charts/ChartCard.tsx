import { useState, type ReactNode } from "react";

import { download, toCsv } from "../../lib/csv";
import { openEvidence, type EvidenceRequest } from "../../state/evidence";
import { Provenance, type ProvenanceKind } from "../ui";

interface Props {
  title: string;
  kind: ProvenanceKind;
  means: ReactNode;
  rows: Record<string, unknown>[];
  file: string;
  evidence?: Omit<EvidenceRequest, "title" | "kind" | "rows">;
  children: ReactNode;
  controls?: ReactNode;
}

/** Every chart: a title, its provenance, the plot or its table, one sentence on what it means, and its rows as CSV. */
export function ChartCard({ title, kind, means, rows, file, evidence, children, controls }: Props) {
  const [table, setTable] = useState(false);
  const columns = rows.length ? Object.keys(rows[0]!) : [];
  return (
    <section className="chart-card" aria-label={title}>
      <div className="spread" style={{ flexWrap: "wrap", gap: 10 }}>
        <div className="row" style={{ gap: 10 }}>
          <h3>{title}</h3>
          <Provenance kind={kind} />
        </div>
        <div className="row" style={{ gap: 6 }}>
          {controls}
          <button type="button" className="btn ghost small" aria-pressed={table} onClick={() => setTable(!table)}>
            {table ? "Chart" : "Table"}
          </button>
          <button type="button" className="btn ghost small" onClick={() => download(file, toCsv(rows))}>
            CSV
          </button>
          {evidence && (
            <button type="button" className="btn ghost small" onClick={() => openEvidence({ title, kind, rows, ...evidence })}>
              Source
            </button>
          )}
        </div>
      </div>
      {table ? (
        <div style={{ overflow: "auto", maxHeight: 320 }}>
          <table className="table">
            <thead>
              <tr>{columns.map((c) => <th key={c}>{c}</th>)}</tr>
            </thead>
            <tbody>
              {rows.map((r, i) => (
                <tr key={i}>{columns.map((c) => <td key={c} className="mono small">{String(r[c] ?? "")}</td>)}</tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        children
      )}
      <p className="means">
        <span className="label" style={{ marginRight: 8 }}>What this means</span>
        {means}
      </p>
    </section>
  );
}
