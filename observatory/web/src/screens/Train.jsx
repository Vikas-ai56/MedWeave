import { useEffect, useRef, useState } from "react";

import { useFetch, useLab } from "../api.jsx";
import { Mode, Screen, Stat } from "../components/Frame.jsx";

function usePlayhead(span, speed, playing, key) {
  const [t, setT] = useState(0);
  const last = useRef(null);
  useEffect(() => {
    setT(0);
  }, [key]);
  useEffect(() => {
    if (!playing || !span) return undefined;
    let frame;
    const tick = (now) => {
      if (last.current != null) setT((old) => Math.min(span, old + (now - last.current) * speed));
      last.current = now;
      frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => {
      cancelAnimationFrame(frame);
      last.current = null;
    };
  }, [playing, span, speed]);
  return [t, setT];
}

function Gantt({ data, t }) {
  const span = data.span_ms * 1.04;
  const x = (ms) => `${(ms / span) * 100}%`;
  const bandVisible = t >= data.earliest_finish_ms;
  return (
    <div className="gantt">
      {data.owners.map((owner) => {
        const end = Math.min(t, owner.end_ms);
        const done = owner.steps_ms.filter((s) => s <= t).length;
        return (
          <div className="lane" key={owner.site}>
            <span>{owner.letter} trains <span className="faint tag">{done ? `${Math.ceil(done / 2)}/${owner.steps_ms.length / 2}` : ""}</span></span>
            <div className="track">
              {t >= owner.start_ms && (
                <div className="bar" style={{ left: x(owner.start_ms), width: `calc(${x(owner.end_ms)} - ${x(owner.start_ms)})` }}>
                  <div className="fill" style={{ width: `${((end - owner.start_ms) / (owner.end_ms - owner.start_ms)) * 100}%` }} />
                </div>
              )}
              {owner.steps_ms.filter((s) => s <= t).map((s, i) => (
                <i key={i} className="tick" style={{ left: x(s) }} />
              ))}
            </div>
          </div>
        );
      })}
      <div className="band" style={{ left: `calc(120px + (100% - 120px) * ${data.latest_start_ms / span})`, width: `calc((100% - 120px) * ${data.overlap_ms / span})`, opacity: bandVisible ? 1 : 0 }} />
      <div className="cursor" style={{ left: `calc(120px + (100% - 120px) * ${Math.min(t, span) / span})` }} />
      <div className="axis">
        <span />
        <div>
          <span>0 ms</span>
          <span>{Math.round(span / 2).toLocaleString()} ms</span>
          <span>{Math.round(span).toLocaleString()} ms</span>
        </div>
      </div>
    </div>
  );
}

function Explain({ data }) {
  const last = [...data.owners].sort((a, b) => b.end_ms - a.end_ms)[0];
  const others = data.owners.filter((o) => o !== last);
  const gap = last.end_ms - Math.max(...others.map((o) => o.end_ms));
  if (gap < 200) return null;
  return (
    <div className="note" style={{ marginTop: 16 }}>
      <b>Why {last.letter} finished last.</b> {last.letter}'s Backbone runs on {last.provider}, and {last.provider} was also training its own
      batches. {last.provider} got to {last.letter}'s final steps {Math.round(gap)} ms after everyone else had finished. Nobody waited for {last.letter} to
      start, though: all four began from v0 within {Math.round(data.latest_start_ms)} ms of each other.
    </div>
  );
}

export default function Train({ index, go }) {
  const { state } = useLab();
  const liveAvailable = state?.publish?.stage === "done";
  const [source, setSource] = useState("recorded");
  const { data, error } = useFetch(`/api/replay?source=${source}`);
  const [speed, setSpeed] = useState(0.5);
  const [playing, setPlaying] = useState(true);
  const [t, setT] = usePlayhead(data?.span_ms * 1.04, speed, playing, `${source}-${data?.run}`);
  const finished = data && t >= data.span_ms * 1.04;

  return (
    <Screen
      index={index}
      go={go}
      title="All four hospitals train at the same time."
      watch="the shaded band. It is where all four really ran at once, worked out from timestamps."
      next="Next: faults"
      stats={
        <>
          <Stat n={data ? `${data.overlap_ms.toLocaleString()} ms` : "…"} label="all four training at once" tone="teal" />
          <Stat n="8 / 8" label="role slots used" />
          <Stat n="v0" label="shared start" />
        </>
      }
      panel={
        <div className="panel">
          <div className="spread" style={{ marginBottom: 12 }}>
            <span className="label" style={{ margin: 0 }}>Who computes for whom</span>
            <div className="seg">
              <button className={source === "recorded" ? "on" : ""} onClick={() => setSource("recorded")}>Recorded run (T5.3)</button>
              <button className={source === "live" ? "on" : ""} disabled={!liveAvailable} title={liveAvailable ? "" : "Run a round on screen 5 first"}
                onClick={() => setSource("live")}>This session's round</button>
            </div>
          </div>
          <div className="ring">
            {[["A", "B"], ["B", "C"], ["C", "D"], ["D", "A"]].map(([owner, provider]) => (
              <div className="card" key={owner}><span className="teal">{owner}</span> <span className="faint">→</span> {provider}</div>
            ))}
          </div>
          <p className="muted" style={{ fontSize: 14, margin: "10px 0 22px" }}>
            Data owner in teal, Backbone provider on the right. Each hospital fills one owner slot and one provider slot, each
            under its own lease in etcd.
          </p>
          <div className="label">Batch work over time <span className="faint">· each tick is one Backbone step its provider ran</span></div>
          {data ? <Gantt data={data} t={t} /> : error ? <div className="error">{error}</div> : <span className="spinner" />}
          <div className="hr" />
          <div className="row" style={{ flexWrap: "wrap" }}>
            <button className="btn small" onClick={() => (finished ? (setT(0), setPlaying(true)) : setPlaying(!playing))}>
              {finished ? "Replay" : playing ? "Pause" : "Play"}
            </button>
            <div className="seg">
              {[0.25, 0.5, 1].map((s) => (
                <button key={s} className={speed === s ? "on" : ""} onClick={() => setSpeed(s)}>{s}×</button>
              ))}
            </div>
            <Mode mode="replay" suffix={`${speed}×`} />
            <span className="muted" style={{ fontSize: 14 }}>Played back slower so you can follow it. The times on the axis are real.</span>
          </div>
          {data && finished && <Explain data={data} />}
        </div>
      }
      source={
        data && (
          <>
            Source: {data.source === "live" ? `this session's live round (${data.run})` : `recorded four-process run ${data.run}, commit ${data.revision}, ${data.date}`};{" "}
            {data.data}, {data.budget} batches per hospital, {data.processes} separate processes. Clock offsets between processes
            were calibrated before and after and stayed within ±{data.clock_bound_us} µs. Bars come from each hospital's batch start
            and finish timestamps, not from status lights. Result {Object.values(data.matches).every(Boolean) ? "equal to" : "DIFFERENT from"} the
            same work trained alone.
          </>
        )
      }
    >
      <p>
        Each hospital trains on its own data while computing for a neighbour: A uses B, B uses C, C uses D, D uses A.
      </p>
      <p>All four start from the same model version, v0, so nobody waits for anyone before starting.</p>
    </Screen>
  );
}
