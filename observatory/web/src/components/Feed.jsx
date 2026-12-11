import { useEffect, useRef } from "react";

import { useAction, useLab } from "../api.jsx";

const WHO = { lab: "", coordinator: "Coordinator", "inst-1": "A", "inst-2": "B", "inst-3": "C", "inst-4": "D" };

/** The running story of what the processes did, newest last; each line can show the record behind it. */
export function Feed({ screens, title = "What just happened" }) {
  const { events } = useLab();
  const list = useRef(null);
  const shown = events.filter((event) => !screens || !event.screen || screens.includes(event.screen)).slice(-40);
  useEffect(() => {
    if (list.current) list.current.scrollTop = list.current.scrollHeight;
  }, [shown.length]);
  return (
    <div className="feed">
      <div className="head">
        <span>{title}</span>
        <span className="tag faint">read from the processes as they run</span>
      </div>
      {shown.length === 0 ? (
        <div className="muted" style={{ fontSize: 14.5, padding: "6px 0" }}>
          Nothing yet. Each step will appear here in plain words, with the record it came from.
        </div>
      ) : (
        <ol ref={list}>
          {shown.map((event) => (
            <li key={event.seq} className={event.tone}>
              <span className="t">{event.at.toFixed(1)}s</span>
              <div className="x">
                {WHO[event.who] ? <b style={{ marginRight: 6 }}>{WHO[event.who]}:</b> : null}
                {event.text}
                {event.record && (
                  <details>
                    <summary>show the record</summary>
                    <pre>{typeof event.record === "string" ? event.record : JSON.stringify(event.record, null, 1)}</pre>
                  </details>
                )}
              </div>
            </li>
          ))}
        </ol>
      )}
    </div>
  );
}

/** Shown in place of a live picture until the lab (voters and hospitals) is running. */
export function LabGate({ children, what }) {
  const { state, offline } = useLab();
  const { run, error, pending } = useAction();
  if (offline) {
    return (
      <div className="panel empty">
        <h3>The backend is not answering</h3>
        Start it from the repository root with <code>venv/Scripts/python.exe -m observatory</code>, then reload.
      </div>
    );
  }
  if (!state) return <div className="panel empty"><span className="spinner" /></div>;
  if (state.phase === "off" || state.phase === "failed" || (state.phase === "starting" && !state.cluster.voters.length)) {
    const starting = state.phase === "starting";
    return (
      <div className="panel empty">
        <h3>{starting ? "Starting the lab…" : "The lab is not running yet"}</h3>
        <p style={{ maxWidth: 560, margin: "0 auto 18px" }}>
          {starting
            ? "Five etcd voters start first, then four hospital processes that each load their own data shard. About 20 seconds."
            : `${what} needs the real processes: five etcd voters and four hospital processes on this machine. Starting them takes about 20 seconds.`}
        </p>
        {!state.env.etcd_found && <div className="error">No etcd binary found. Set MEDWEAVE_ETCD_BIN to an etcd 3.6 server and restart.</div>}
        <button className="btn primary" disabled={starting || pending || !state.env.etcd_found} onClick={() => run("/api/lab/start")}>
          {starting ? <span className="spinner" /> : "Start the lab"}
        </button>
        {(error || state.error) && <div className="error">{error || state.error}</div>}
      </div>
    );
  }
  return children;
}
