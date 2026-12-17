import { useEffect, useRef, type ReactNode } from "react";

import { useAction, useLabConnection, useLabEvents, useLabState } from "../api/lab";
import { letterOf } from "../domain/sites";
import { ErrorLine, Provenance } from "./ui";

const WHO: Record<string, string> = { lab: "", coordinator: "Coordinator" };
const who = (id: string) => WHO[id] ?? letterOf(id);

/** The running story the lab processes tell, newest last; each line can open the record it came from. */
export function Feed({ screens, title = "What just happened" }: { screens?: string[]; title?: string }) {
  const events = useLabEvents();
  const list = useRef<HTMLOListElement>(null);
  const shown = events.filter((e) => !screens || !e.screen || screens.includes(e.screen)).slice(-40);
  useEffect(() => {
    if (list.current) list.current.scrollTop = list.current.scrollHeight;
  }, [shown.length]);
  return (
    <section className="feed" aria-label={title}>
      <div className="spread">
        <span className="label">{title}</span>
        <LabProvenance detail="Read from the lab processes as they run" />
      </div>
      {shown.length === 0 ? (
        <p className="small muted">Nothing yet. Each step appears here in plain words, with the record it came from.</p>
      ) : (
        <ol ref={list} aria-live="polite">
          {shown.map((e) => (
            <li key={e.seq} className={e.tone ?? ""}>
              <span className="t mono">{e.at.toFixed(1)}s</span>
              <div>
                {who(e.who) && <b>{who(e.who)}: </b>}
                {e.text}
                {e.record != null && (
                  <details className="record">
                    <summary>record</summary>
                    <pre>{typeof e.record === "string" ? e.record : JSON.stringify(e.record, null, 1)}</pre>
                  </details>
                )}
              </div>
            </li>
          ))}
        </ol>
      )}
    </section>
  );
}

/** Stands in for a live picture until the local lab (five etcd voters, four hospital processes) is running. */
export function LabGate({ what, children }: { what: string; children: ReactNode }) {
  const state = useLabState();
  const connection = useLabConnection();
  const { run, pending, error } = useAction();

  if (connection === "offline")
    return (
      <div className="gate">
        <h3>The lab backend is not answering</h3>
        <p className="small muted">
          {what} runs real processes on this machine. Start the backend from the repository root, then this panel connects by itself:
        </p>
        <pre className="cmd">venv\Scripts\python.exe -m observatory</pre>
        <p className="small faint">Everything else on this page is recorded evidence and keeps working without it.</p>
      </div>
    );
  if (!state)
    return (
      <div className="gate">
        <span className="row muted">
          <span className="spinner" /> Connecting to the lab
        </span>
      </div>
    );
  const starting = state.phase === "starting";
  if (state.phase === "off" || state.phase === "failed" || (starting && !state.cluster.voters.length))
    return (
      <div className="gate">
        <h3>{starting ? "Starting the lab" : "The lab is not running"}</h3>
        <p className="small muted" style={{ maxWidth: "62ch" }}>
          {starting
            ? "Five etcd voters start first, then four hospital processes that each load their own data shard. About 20 seconds."
            : `${what} needs five etcd voters and four hospital processes on this machine. They are local processes only; nothing in the cloud is touched.`}
        </p>
        {!state.env.etcd_found && <ErrorLine>No etcd binary was found. Set MEDWEAVE_ETCD_BIN to an etcd 3.6 server and restart the backend.</ErrorLine>}
        <div>
          <button type="button" className="btn primary" disabled={starting || pending || !state.env.etcd_found} onClick={() => run("/api/lab/start")}>
            {starting || pending ? (
              <>
                <span className="spinner" /> Starting
              </>
            ) : (
              "Start the local lab"
            )}
          </button>
        </div>
        {(error || state.error) && <ErrorLine>{error ?? state.error}</ErrorLine>}
      </div>
    );
  return <>{children}</>;
}

/** Live only while /api/state answers; otherwise the label says the lab is offline instead of implying live data. */
export function LabProvenance({ detail }: { detail?: string }) {
  const online = useLabConnection() === "online";
  return <Provenance kind={online ? "live-local" : "offline"} detail={online ? detail : "The lab backend is not answering"} />;
}
