import { useEffect, useState } from "react";

import { post, useFetch } from "../api.jsx";
import { Screen, Stat } from "../components/Frame.jsx";

const LANES = [
  ["urgent", "Urgent", "served first", "var(--gold)"],
  ["routine", "Routine", "served next", "var(--blue)"],
  ["batch", "Batch", "uses spare capacity", "#3a4452"],
];

function useReplay(samples) {
  const [i, setI] = useState(0);
  useEffect(() => {
    if (!samples?.length) return undefined;
    setI(0);
    const timer = setInterval(() => setI((old) => (old + 1 >= samples.length ? old : old + 1)), 100); // half speed
    return () => clearInterval(timer);
  }, [samples]);
  return samples?.[i];
}

export default function Serve({ index, go }) {
  const info = useFetch("/api/serve");
  const [result, setResult] = useState(null);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState(null);
  const shown = result || info.data?.last;
  const sample = useReplay(shown?.samples);

  const start = async () => {
    setRunning(true);
    setError(null);
    try {
      setResult(await post("/api/serve"));
    } catch (failure) {
      setError(failure.message);
    } finally {
      setRunning(false);
    }
  };

  const urgent = shown?.classes.urgent;
  return (
    <Screen
      index={index}
      go={go}
      title="The new model answers urgent requests first."
      watch="urgent wait times staying flat while the batch queue grows."
      next="Next: evidence"
      stats={
        <>
          <Stat n={shown ? shown.capacity : "2"} label="model slots on the node" />
          <Stat n="3" label="request classes" />
          <Stat n={urgent ? `${urgent.p95_ms} ms` : "[p95]"} label="urgent wait, 95th percentile" tone={urgent ? "gold" : "pending"} />
        </>
      }
      panel={
        <div className="panel">
          <div className="serve">
            <div className="queue">
              {LANES.map(([key, title, note, color]) => {
                const queued = sample?.queued?.[key] ?? 0;
                return (
                  <div className="card" key={key} style={key === "urgent" ? { borderColor: "rgba(232,176,75,.45)" } : undefined}>
                    <div className="spread">
                      <b style={{ color: key === "batch" ? "var(--soft)" : color }}>{title}</b>
                      <span className="muted" style={{ fontSize: 14 }}>
                        {note}
                        {shown ? <span className="tag faint"> · p50 {shown.classes[key].p50_ms} ms · p95 {shown.classes[key].p95_ms} ms</span> : null}
                      </span>
                    </div>
                    <div className="blocks">
                      {Array.from({ length: Math.min(queued, 40) }, (_, n) => (
                        <i key={n} style={{ background: color }} />
                      ))}
                      {queued > 40 && <span className="tag muted">+{queued - 40}</span>}
                      {!queued && <span className="tag faint">{shown ? "nothing waiting" : ""}</span>}
                    </div>
                  </div>
                );
              })}
            </div>
            <div className="worker">
              <span className="muted" style={{ fontSize: 13.5 }}>Inference node</span>
              <b style={{ fontSize: 24 }}>release v1</b>
              <span className="muted" style={{ fontSize: 14, lineHeight: 1.5 }}>
                Head → Backbone → Tail, served only from a published version.
              </span>
              <span className="tag teal">{sample ? `${sample.running} of ${shown.capacity} slots busy · ${sample.t.toFixed(1)} s` : ""}</span>
            </div>
          </div>
          <div className="row" style={{ marginTop: 18, flexWrap: "wrap" }}>
            <button className="btn primary" disabled={running || info.data?.available === false} onClick={start}>
              {running ? <><span className="spinner" /> Sending {"~"}150 requests…</> : shown ? "Send the load again" : "Send a mixed load"}
            </button>
            <span className="muted" style={{ fontSize: 14 }}>
              16 urgent, 42 routine and 90 batch requests from four hospitals over about four seconds.
            </span>
          </div>
          {info.data?.available === false && <div className="error">The serving branch is not fetched here. Run: {info.data.hint}</div>}
          {error && <div className="error">{error}</div>}
          <div className="hr" />
          <div className="grid2">
            <div>
              <b>Each site has a ceiling</b>
              <p className="muted" style={{ fontSize: 14.5, lineHeight: 1.55, margin: "6px 0 0" }}>
                A request is served at the lowest of what it asked for and what its hospital may ask for.
                {shown?.capped?.length
                  ? ` In this load D asked for urgent ${shown.capped.length} times and was served as ${shown.capped[0].served_as} each time.`
                  : " D asks for urgent and is only allowed routine."}
              </p>
            </div>
            <div>
              <b>Only published models serve</b>
              <p className="muted" style={{ fontSize: 14.5, lineHeight: 1.55, margin: "6px 0 0" }}>
                Training can keep going on v2 while v1 answers requests: the node only loads versions that were committed.
                {shown ? ` Peak batch queue in this load: ${shown.peak_batch_queue}.` : ""}
              </p>
            </div>
          </div>
        </div>
      }
      source={
        <>
          Source: the inference node's scheduler from <code>{info.data?.branch?.replace("origin/", "") || "feature/inference-node"}</code> at commit{" "}
          {info.data?.commit || "6cf2b07"}, loaded unchanged and run live here (not merged into this branch yet). Each granted request
          sleeps {shown?.service_ms ?? 40} ms in place of running the model, so these waits measure the queue, not the model.
        </>
      }
    >
      <p>
        Once v1 is released, hospitals send it images to classify. Each request carries a class: urgent, routine or batch.
      </p>
      <p>
        Urgent goes to the front, batch waits for spare capacity, and no hospital can mark its requests more urgent than it is
        allowed to.
      </p>
    </Screen>
  );
}
