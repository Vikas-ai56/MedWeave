import { useEffect, useState } from "react";

import { ApiError, postJson } from "../../api/http";
import { useFetch } from "../../api/lab";
import type { ServeInfo, ServeResult, ServeSample } from "../../api/types";
import { ErrorLine, Figure, Provenance } from "../../components/ui";
import { recorded } from "../../records/recorded";
import { ms } from "../../lib/format";

const LANES = [
  { key: "urgent", title: "Urgent", note: "served first", color: "var(--warn)" },
  { key: "routine", title: "Routine", note: "served next", color: "var(--blue)" },
  { key: "batch", title: "Batch", note: "uses spare capacity", color: "var(--line-strong)" },
] as const;

function useReplay(samples: ServeSample[] | undefined): ServeSample | undefined {
  const [i, setI] = useState(0);
  useEffect(() => {
    if (!samples?.length) return;
    setI(0);
    const timer = setInterval(() => setI((old) => (old + 1 >= samples.length ? old : old + 1)), 100);
    return () => clearInterval(timer);
  }, [samples]);
  return samples?.[i];
}

type Flood = { ok?: number; err?: number; busy?: number; p50_ms?: number; p95_ms?: number };

export default function Scheduler() {
  const info = useFetch<ServeInfo>("/api/serve");
  const [result, setResult] = useState<ServeResult | null>(null);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const shown = result ?? info.data?.last ?? null;
  const sample = useReplay(shown?.samples);
  const balanced = recorded.inference.priority["priority_flood_with_peer_load_balancing"] as Record<string, Flood> | undefined;

  const start = async () => {
    setRunning(true);
    setError(null);
    try {
      setResult(await postJson<ServeResult>("/api/serve", undefined, 120_000));
    } catch (failure) {
      setError(failure instanceof ApiError ? failure.message : String(failure));
    } finally {
      setRunning(false);
    }
  };

  return (
    <div className="stage">
      <header className="stage-head">
        <div className="row">
          <span className="label">Inference › Priority queue</span>
          <Provenance kind="simulation" detail="Real scheduler code; model execution replaced by a fixed 40 ms wait" />
        </div>
        <h1>Urgent cases go to the front.</h1>
        <p className="lede">
          Each request carries a class: urgent, routine or batch. Urgent is served first, batch waits for spare capacity, and no hospital can mark its
          requests more urgent than it is allowed to. This is a scheduling demonstration: the queue is real code, the model run is a simulated{" "}
          {shown?.service_ms ?? 40} ms wait.
        </p>
      </header>

      <div className="serve">
        <div className="lanes">
          {LANES.map((lane) => {
            const queued = sample?.queued[lane.key] ?? 0;
            const cls = shown?.classes[lane.key];
            return (
              <div key={lane.key} className="lane-card" style={{ ["--c" as string]: lane.color }}>
                <div className="spread">
                  <b>{lane.title}</b>
                  <span className="small muted">
                    {lane.note}
                    {cls ? ` · wait p50 ${cls.p50_ms} ms · p95 ${cls.p95_ms} ms` : ""}
                  </span>
                </div>
                <div className="blocks" aria-label={`${queued} waiting`}>
                  {Array.from({ length: Math.min(queued, 40) }, (_, n) => (
                    <i key={n} />
                  ))}
                  {queued > 40 && <span className="small muted">+{queued - 40}</span>}
                  {!queued && <span className="small faint">{shown ? "nothing waiting" : ""}</span>}
                </div>
              </div>
            );
          })}
        </div>
        <div className="worker">
          <span className="small muted">Inference node</span>
          <b>published release</b>
          <span className="small muted">Serves only committed versions.</span>
          <span className="small mono">{sample && shown ? `${sample.running} of ${shown.capacity} slots busy · ${sample.t.toFixed(1)} s` : ""}</span>
        </div>
      </div>

      <div className="row" style={{ flexWrap: "wrap" }}>
        <button type="button" className="btn primary" disabled={running || info.data?.available === false} onClick={start}>
          {running ? (
            <>
              <span className="spinner" /> Sending about 150 requests
            </>
          ) : shown ? (
            "Send the load again"
          ) : (
            "Send a mixed load"
          )}
        </button>
        <span className="small muted">16 urgent, 42 routine and 90 batch requests from four hospitals over about four seconds, on this machine.</span>
      </div>
      {info.error && <ErrorLine>{info.error} The scheduler demonstration needs the Observatory backend.</ErrorLine>}
      {info.data?.available === false && (
        <ErrorLine>
          The scheduler code is not fetched: <code>{info.data.hint}</code>
        </ErrorLine>
      )}
      {error && <ErrorLine>{error}</ErrorLine>}
      {shown && (
        <div className="figures">
          <Figure value={`${shown.classes.urgent.p95_ms} ms`} label="urgent wait, 95th percentile" tone="ok" />
          <Figure value={shown.peak_batch_queue} label="peak batch queue" />
          <Figure value={shown.capped.length} label={`requests asking above their ceiling, served as ${shown.capped[0]?.served_as ?? "allowed"}`} />
        </div>
      )}

      {balanced && (
        <section className="chart-card">
          <div className="row">
            <h3>Measured on AWS under a batch flood</h3>
            <Provenance kind="recorded-aws" detail={recorded.inference.source.report} />
          </div>
          <table className="table">
            <thead>
              <tr>
                <th>stream</th>
                <th className="n">served</th>
                <th className="n">refused busy</th>
                <th className="n">p50</th>
                <th className="n">p95</th>
              </tr>
            </thead>
            <tbody>
              {(["urgent_stream", "routine_stream", "batch_flood"] as const).map((k) => {
                const r = balanced[k];
                return r ? (
                  <tr key={k}>
                    <td>{k.replace("_", " ")}</td>
                    <td className="n mono">{r.ok}</td>
                    <td className="n mono">{r.busy ?? r.err ?? 0}</td>
                    <td className="n mono">{ms(r.p50_ms, 1)}</td>
                    <td className="n mono">{ms(r.p95_ms, 1)}</td>
                  </tr>
                ) : null;
              })}
            </tbody>
          </table>
          <p className="means">
            <span className="label" style={{ marginRight: 8 }}>
              What this means
            </span>
            With load balancing to a peer, every urgent and routine request was served during a batch flood, at about 18 ms median. Batch work absorbed
            the refusals.
          </p>
        </section>
      )}
    </div>
  );
}
