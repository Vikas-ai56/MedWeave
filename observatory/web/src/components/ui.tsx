import type { ReactNode } from "react";

export type ProvenanceKind = "live-local" | "live-cloud" | "recorded-aws" | "recorded-local" | "simulation" | "explanation" | "pending" | "offline";

const PROVENANCE: Record<ProvenanceKind, string> = {
  "live-local": "Live · this machine",
  "live-cloud": "Live · cloud",
  "recorded-aws": "Recorded · AWS",
  "recorded-local": "Recorded · local",
  simulation: "Simulation",
  explanation: "Explanation",
  pending: "Not measured",
  offline: "Lab offline",
};

export function Provenance({ kind, detail }: { kind: ProvenanceKind; detail?: string }) {
  return (
    <span className={`prov ${kind}`} title={detail}>
      <i aria-hidden />
      {PROVENANCE[kind]}
      {detail ? <span className="sr-only">: {detail}</span> : null}
    </span>
  );
}

export type Tone = "ok" | "bad" | "warn" | "off" | "info";

const GLYPH: Record<Tone, ReactNode> = {
  ok: <path d="M2.5 6.5l2.2 2.2L9.5 3.8" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />,
  bad: <path d="M3 3l6 6M9 3l-6 6" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" />,
  warn: <path d="M6 2.2L10.4 10H1.6z" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinejoin="round" />,
  off: <circle cx="6" cy="6" r="3.6" fill="none" stroke="currentColor" strokeWidth="1.5" />,
  info: <circle cx="6" cy="6" r="3.2" fill="currentColor" />,
};

/** A status is always a glyph and a word, never colour alone. */
export function Status({ tone, children }: { tone: Tone; children: ReactNode }) {
  return (
    <span className={`status ${tone}`}>
      <svg width="12" height="12" viewBox="0 0 12 12" aria-hidden>
        {GLYPH[tone]}
      </svg>
      {children}
    </span>
  );
}

export function Figure({ value, label, tone, onInspect }: { value: ReactNode; label: ReactNode; tone?: Tone; onInspect?: () => void }) {
  const body = (
    <>
      <span className={`v ${tone ?? ""}`}>{value}</span>
      <span className="k">{label}</span>
    </>
  );
  return onInspect ? (
    <button type="button" className="figure inspectable" onClick={onInspect} title="Show where this number comes from">
      {body}
    </button>
  ) : (
    <div className="figure">{body}</div>
  );
}

export function Segmented<T extends string | number>({
  value,
  options,
  onChange,
  label,
}: {
  value: T;
  options: { value: T; label: ReactNode; disabled?: boolean; title?: string }[];
  onChange: (value: T) => void;
  label: string;
}) {
  return (
    <div className="seg" role="group" aria-label={label}>
      {options.map((o) => (
        <button key={String(o.value)} type="button" aria-pressed={o.value === value} disabled={o.disabled} title={o.title} onClick={() => onChange(o.value)}>
          {o.label}
        </button>
      ))}
    </div>
  );
}

/** Three levels: one plain sentence, the technical account on request, then the measured details. */
export function Explain({ simple, technical, verify }: { simple: ReactNode; technical?: ReactNode; verify?: ReactNode }) {
  return (
    <div className="explain">
      <p className="simple">{simple}</p>
      {technical && (
        <details>
          <summary>How it works</summary>
          <div>{technical}</div>
        </details>
      )}
      {verify && (
        <details>
          <summary>What was measured</summary>
          <div>{verify}</div>
        </details>
      )}
    </div>
  );
}

export function Empty({ title, children, action }: { title: string; children?: ReactNode; action?: ReactNode }) {
  return (
    <div className="empty">
      <h3>{title}</h3>
      {children && <div className="small">{children}</div>}
      {action}
    </div>
  );
}

export function ErrorLine({ children }: { children: ReactNode }) {
  return (
    <div className="error-line" role="alert">
      <Status tone="bad">Error</Status>
      <span>{children}</span>
    </div>
  );
}

export function SubNav({ items, value, onChange, label }: { items: { key: string; label: string }[]; value: string | null; onChange: (key: string) => void; label: string }) {
  return (
    <nav className="subnav" aria-label={label}>
      {items.map((item, i) => (
        <button key={item.key} type="button" aria-current={item.key === value ? "page" : undefined} onClick={() => onChange(item.key)}>
          <span className="i">{String(i + 1).padStart(2, "0")}</span>
          {item.label}
        </button>
      ))}
    </nav>
  );
}

export function Kv({ rows }: { rows: [ReactNode, ReactNode][] }) {
  return (
    <dl className="kv">
      {rows.map(([k, v], i) => (
        <div key={i} style={{ display: "contents" }}>
          <dt>{k}</dt>
          <dd>{v}</dd>
        </div>
      ))}
    </dl>
  );
}
