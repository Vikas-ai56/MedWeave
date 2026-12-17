import { useEffect, useMemo, useRef, useState } from "react";

import { useFetch, useLabState } from "../../api/lab";
import type { ReplayData } from "../../api/types";
import { ChartCard } from "../../components/charts/ChartCard";
import { Gantt, type GanttRow } from "../../components/charts/Gantt";
import { Figure, Provenance, Segmented } from "../../components/ui";
import { recorded } from "../../records/recorded";
import { useDemoProgress } from "../../demo/store";
import { roundView, type RunKey } from "../../domain/rounds";
import { cityOf, letterOf, site } from "../../domain/sites";
import { ms, sec } from "../../lib/format";
import { useReducedMotion } from "../../state/prefs";

const ROUNDS: { value: string; label: string; run: RunKey; round: number }[] = [
  { value: "p1", label: "Parity", run: "g3-parity", round: 1 },
  ...[1, 2, 3, 4, 5].map((r) => ({ value: `t${r}`, label: `Round ${r}`, run: "g3-train" as RunKey, round: r })),
];

function AwsRound() {
  const demo = useDemoProgress("together");
  const [manual, setManual] = useState("t1");
  const pick = demo == null ? manual : `t${Math.min(5, 1 + Math.floor(demo * 5))}`;
  const choice = ROUNDS.find((r) => r.value === pick)!;
  const view = roundView(choice.run, choice.round);
  const rows: GanttRow[] = view.intervals.map((i) => {
    const s = site(i.site)!;
    const placement = view.placements.find((p) => p.owner === i.site);
    return {
      key: i.site,
      label: `${s.city} (${s.letter})`,
      color: s.color,
      startEarliest: i.start_earliest,
      startLatest: i.start_latest,
      finishEarliest: i.finish_earliest,
      finishLatest: i.finish_latest,
      tooltip: (
        <>
          <b>{s.city}</b>
          <span>
            trained {sec(i.owner_seconds)} with its Backbone in {placement ? cityOf(placement.provider) : "?"}
          </span>
          <span className="mono small">
            start {i.start_earliest.toFixed(2)}–{i.start_latest.toFixed(2)} s · finish {i.finish_earliest.toFixed(2)}–{i.finish_latest.toFixed(2)} s
          </span>
        </>
      ),
    };
  });
  const latestStart = Math.max(...view.intervals.map((i) => i.start_latest));
  const earliestFinish = Math.min(...view.intervals.map((i) => i.finish_earliest));
  const max = Math.max(...view.intervals.map((i) => i.finish_latest)) * 1.04;
  const idle = recorded.derived.find((d) => d.name === `idle_share/${choice.run}/r${choice.round}`);

  return (
    <ChartCard
      title="Four regions, one round"
      kind="recorded-aws"
      file={`overlap-${choice.run}-r${choice.round}.csv`}
      rows={view.intervals.map((i) => ({ ...i }))}
      evidence={{
        statement: `Start and finish of each owner in ${choice.label.toLowerCase()} of run g3-1216, as intervals that already include each host's clock error.`,
        source: recorded.g3.source,
        claims: ["CL-02"],
      }}
      controls={
        <Segmented label="Round" value={pick} onChange={setManual} options={ROUNDS.map((r) => ({ value: r.value, label: r.label }))} />
      }
      means={
        <>
          All four were training together for at least {sec(view.summary.overlap_lower_bound_s)}. The slowest owner took{" "}
          {sec(view.summary.slowest_owner_s)}, so the fastest one sat idle for {idle ? `${Math.round(Number(idle.value) * 100)}%` : "part"} of the round:
          its Backbone partner was the bottleneck, not its own compute.
        </>
      }
    >
      <Gantt
        rows={rows}
        max={max}
        unit="s"
        overlap={{ from: latestStart, to: earliestFinish, label: `all four: ≥ ${sec(view.summary.overlap_lower_bound_s)}` }}
        ariaLabel={`Owner timelines of ${choice.label}`}
      />
      <p className="small faint">Hatched ends: the window in which a start or finish happened, given each host's clock calibration bound.</p>
    </ChartCard>
  );
}

function LocalReplay() {
  const lab = useLabState();
  const liveReady = lab?.publish?.stage === "done";
  const [source, setSource] = useState<"recorded" | "live">("recorded");
  const { data: fetched, error } = useFetch<ReplayData>(`/api/replay?source=${source}`);
  const data: ReplayData | null = fetched ?? (source === "recorded" && error ? { ...recorded.t53, source: "recorded", revision: String(recorded.t53.revision) } : null);
  const reduced = useReducedMotion();
  const [t, setT] = useState(0);
  const [playing, setPlaying] = useState(!reduced);
  const last = useRef<number | null>(null);
  const span = data ? data.span_ms * 1.04 : 0;

  useEffect(() => setT(reduced ? span : 0), [data?.run, span, reduced]);
  useEffect(() => {
    if (!playing || !span) return;
    let frame = 0;
    const tick = (now: number) => {
      if (last.current != null) setT((old) => Math.min(span, old + (now - last.current!) * 0.5));
      last.current = now;
      frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => {
      cancelAnimationFrame(frame);
      last.current = null;
    };
  }, [playing, span]);

  const rows: GanttRow[] = useMemo(
    () =>
      (data?.owners ?? []).map((o) => ({
        key: o.site,
        label: `${o.letter} → ${o.provider}`,
        color: site(o.site)?.color ?? "var(--blue)",
        startEarliest: o.start_ms,
        startLatest: Math.min(t, o.start_ms),
        finishEarliest: Math.max(o.start_ms, Math.min(t, o.end_ms)),
        finishLatest: Math.max(o.start_ms, Math.min(t, o.end_ms)),
        marks: o.steps_ms.filter((s) => s <= t),
        tooltip: (
          <>
            <b>
              {letterOf(o.site)} trains, Backbone on {o.provider}
            </b>
            <span className="mono small">
              {ms(o.start_ms)} → {ms(o.end_ms)} · {o.steps_ms.length / 2} batches
            </span>
          </>
        ),
      })),
    [data, t],
  );

  if (!data)
    return (
      <div className="chart-card">
        <span className="row muted">
          <span className="spinner" /> Loading the recorded local run
        </span>
      </div>
    );
  const kind = data.source === "live" ? "live-local" : fetched ? "recorded-local" : "recorded-local";
  return (
    <ChartCard
      title="Four processes on one machine, replayed"
      kind={kind}
      file={`local-overlap-${data.run}.csv`}
      rows={data.owners.map((o) => ({ site: o.site, provider: o.provider, start_ms: o.start_ms, end_ms: o.end_ms, batches: o.steps_ms.length / 2 }))}
      evidence={{
        statement: `${data.processes} processes on one machine, ${data.budget} batches per owner, ${data.data}. Overlap ${ms(data.overlap_ms, 1)} with a clock bound of ${data.clock_bound_us} µs.`,
        source: { path: "observatory/recorded/t53-overlap.json", date: data.date ?? "", environment: "local, four hospital processes" },
      }}
      controls={
        <>
          <Segmented
            label="Source"
            value={source}
            onChange={setSource}
            options={[
              { value: "recorded", label: "Recorded run" },
              { value: "live", label: "This session", disabled: !liveReady, title: liveReady ? undefined : "Publish a round in the local lab first" },
            ]}
          />
          <button type="button" className="btn small" onClick={() => (t >= span ? (setT(0), setPlaying(true)) : setPlaying(!playing))}>
            {t >= span ? "Replay" : playing ? "Pause" : "Play"}
          </button>
        </>
      }
      means={
        <>
          The shaded band is where all four were training at once: {ms(data.overlap_ms, 1)}. Ticks are individual forward and backward steps. Played at
          half speed; the times stay real. {fetched ? "" : "(The backend did not answer, so this is the copy bundled with the page.)"}
        </>
      }
    >
      <Gantt
        rows={rows}
        max={span}
        unit="ms"
        playhead={t < span ? t : null}
        overlap={t >= data.earliest_finish_ms ? { from: data.latest_start_ms, to: data.earliest_finish_ms, label: `all four: ${ms(data.overlap_ms, 1)}` } : null}
        ariaLabel="Replay of four local hospital processes training at once"
      />
    </ChartCard>
  );
}

export default function Together() {
  const train = recorded.g3.rounds.filter((r) => r.run === "g3-train");
  const minOverlap = Math.min(...train.map((r) => r.overlap_lower_bound_s));
  return (
    <div className="stage">
      <header className="stage-head">
        <div className="row">
          <span className="label">Training › Train together</span>
          <Provenance kind="recorded-aws" />
        </div>
        <h1>All four hospitals train in the same window.</h1>
        <p className="lede">
          Nobody waits for a turn. Each hospital trains its own images while another hospital runs its Backbone, and all four start from the same
          published version. The overlap is computed from timestamps with each clock's error subtracted, so it is a lower bound.
        </p>
      </header>
      <div className="figures">
        <Figure value={sec(minOverlap)} label="smallest overlap of the five AWS rounds" />
        <Figure value={`${Math.max(...recorded.g3.rounds.map((r) => r.max_calibration_bound_ms)).toFixed(1)} ms`} label="worst clock calibration bound" />
        <Figure value="4 / 4" label="owners training in every round" />
      </div>
      <AwsRound />
      <LocalReplay />
    </div>
  );
}
