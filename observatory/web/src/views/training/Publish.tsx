import { useEffect, useMemo, useState } from "react";

import { useAction, useLabState } from "../../api/lab";
import type { ReportLine } from "../../api/types";
import { ChartCard } from "../../components/charts/ChartCard";
import { LineChart } from "../../components/charts/LineChart";
import { Feed, LabGate, LabProvenance } from "../../components/lab";
import { ErrorLine, Explain, Provenance, Status } from "../../components/ui";
import { recorded } from "../../records/recorded";
import { useDemoProgress } from "../../demo/store";
import { HOSPITALS, letterOf } from "../../domain/sites";
import { pct, short } from "../../lib/format";
import { useReducedMotion } from "../../state/prefs";

const VERSIONS = [0, 1, 2, 3, 4, 5];
const STEPS = ["Four updates arrive", "Averaged by images trained", "Three copies verified", "One atomic commit"] as const;

function meanAt(version: number): number | null {
  const rows = recorded.g3.accuracy.filter((a) => a.run === "g3-train" && a.version === version);
  return rows.length ? rows.reduce((s, a) => s + a.test_accuracy, 0) / rows.length : null;
}

/** Four strands, one per hospital's update, merge into one average, fan out to three copies, then become one version. */
function Strands({ step, version }: { step: number; version: number }) {
  const ys = [40, 90, 140, 190];
  const copies = [60, 115, 170];
  return (
    <svg className="strands" viewBox="0 0 900 230" role="img" aria-label={`Publication of v${version}: ${STEPS[step]}`}>
      {HOSPITALS.map((h, i) => (
        <g key={h.id}>
          <text x={8} y={ys[i]! + 4} className="s-label">
            {h.letter} · {h.city}
          </text>
          <path d={`M120,${ys[i]} C260,${ys[i]} 260,115 380,115`} className="strand" style={{ stroke: h.color }} data-on={step >= 0} />
        </g>
      ))}
      <circle cx={392} cy={115} r={12} className="node" data-on={step >= 1} />
      <text x={392} y={152} textAnchor="middle" className="s-label">
        average
      </text>
      {copies.map((y, i) => (
        <g key={y}>
          <path d={`M404,115 C500,115 500,${y} 590,${y}`} className="strand copy" data-on={step >= 2} />
          <rect x={590} y={y - 10} width={20} height={20} rx={3} className="node" data-on={step >= 2} />
          <text x={620} y={y + 4} className="s-label">
            copy {i + 1} · digest checked
          </text>
        </g>
      ))}
      <path d="M760,115 L812,115" className="strand copy" data-on={step >= 3} />
      <g data-on={step >= 3} className="commit">
        <rect x={812} y={92} width={80} height={46} rx={6} className="node" data-on={step >= 3} />
        <text x={852} y={121} textAnchor="middle" className="v-label">
          v{version}
        </text>
      </g>
    </svg>
  );
}

function RecordedHistory() {
  const demo = useDemoProgress("publish");
  const reduced = useReducedMotion();
  const [version, setVersion] = useState(1);
  const [step, setStep] = useState(3);
  const [playing, setPlaying] = useState(false);

  const v = demo == null ? version : Math.min(5, 1 + Math.floor(demo * 5));
  const s = demo == null ? step : Math.min(3, Math.floor(((demo * 5) % 1) * 5));

  useEffect(() => {
    if (!playing) return;
    if (reduced) {
      setStep(3);
      setPlaying(false);
      return;
    }
    setStep(0);
    const timer = setInterval(() => setStep((x) => (x >= 3 ? (setPlaying(false), 3) : x + 1)), 900);
    return () => clearInterval(timer);
  }, [playing, reduced, version]);

  const series = useMemo(
    () =>
      HOSPITALS.map((h) => ({
        key: h.id,
        label: h.city,
        color: h.color,
        points: recorded.g3.accuracy.filter((a) => a.run === "g3-train" && a.site === h.id).map((a) => ({ x: a.version, y: a.test_accuracy })),
      })),
    [],
  );

  return (
    <>
      <section className="chart-card">
        <div className="spread" style={{ flexWrap: "wrap", gap: 10 }}>
          <div className="row">
            <h3>Publishing v{v}</h3>
            <Provenance kind="recorded-aws" />
          </div>
          <div className="row" style={{ gap: 6 }}>
            <button type="button" className="btn small" disabled={demo != null} onClick={() => setPlaying(true)}>
              Play the publication
            </button>
          </div>
        </div>
        <ol className="versions" aria-label="Version history">
          {VERSIONS.map((ver) => {
            const acc = meanAt(ver);
            return (
              <li key={ver}>
                <button
                  type="button"
                  aria-pressed={ver === v}
                  disabled={ver === 0 || demo != null}
                  onClick={() => {
                    setVersion(ver);
                    setPlaying(true);
                  }}
                >
                  <b className="mono">v{ver}</b>
                  <span>{ver === 0 ? "initial weights" : `${pct(acc)} mean`}</span>
                </button>
              </li>
            );
          })}
        </ol>
        <Strands step={s} version={v} />
        <div className="row" aria-live="polite">
          {STEPS.map((label, i) => (
            <Status key={label} tone={i < s ? "ok" : i === s ? "info" : "off"}>
              {label}
            </Status>
          ))}
        </div>
        <Explain
          simple="The coordinator averages the four Backbone updates, weighting each by how many images it trained on, checks three stored copies by their SHA-256 digest, and only then writes the new version number."
          technical="The commit is one etcd transaction that also checks the coordinator still holds its lease epoch and that the head is still the previous version. If either check fails, nothing changes, so a version can never be published twice or by a stale coordinator."
          verify={`All ${recorded.g3.etcd.find((e) => e.run === "g3-train")?.published_complete ?? 5} rounds of the recorded run reached a complete publication. The etcd store ended at revision ${recorded.g3.etcd.find((e) => e.run === "g3-train")?.revision} with ${recorded.g3.etcd.find((e) => e.run === "g3-train")?.keys} keys; the largest value was ${recorded.g3.etcd.find((e) => e.run === "g3-train")?.largest_value_bytes} bytes, so weights never pass through etcd.`}
        />
      </section>
      <ChartCard
        title="Accuracy after each version"
        kind="recorded-aws"
        file="accuracy-by-version.csv"
        rows={recorded.g3.accuracy.filter((a) => a.run === "g3-train").map((a) => ({ ...a }))}
        evidence={{ statement: "Each site evaluates each published Backbone with its own Head and Tail on its own test split.", source: recorded.g3.source, claims: ["CL-03", "CL-04"] }}
        means={
          <>
            Every hospital improves with every version, from {pct(meanAt(1))} to {pct(meanAt(5))} on average, and the four stay within a point of each
            other by v5. They share one Backbone, but each keeps its own Head and Tail.
          </>
        }
      >
        <LineChart
          series={series}
          xLabel="version"
          yLabel="test accuracy"
          xFormat={(x) => `v${x}`}
          yFormat={(y) => `${Math.round(y * 100)}%`}
          yDomain={[0.55, 0.9]}
          ariaLabel="Test accuracy per hospital after versions 1 to 5"
        />
      </ChartCard>
    </>
  );
}

const line = (lines: ReportLine[] | undefined, kind: string) => lines?.find((l) => l.kind === kind);
const ownerOf = (contribution: string) => contribution.split("/")[1]?.replace(/^r\d+-/, "") ?? "";

function LivePipeline() {
  const state = useLabState()!;
  const { run, pending, error } = useAction();
  const round = state.publish;
  const result = round?.result;
  const lines = round?.lines;
  const offered = lines?.filter((l) => l.kind === "offered") ?? [];
  const trained = line(lines, "trained") as (ReportLine & { attempts?: { owner: string; summary?: { num_samples?: number } }[] }) | undefined;
  const frozen = line(lines, "frozen") as (ReportLine & { window?: { frozen: string[] } }) | undefined;
  const outcome = line(lines, "outcome") as (ReportLine & { version?: number; weights?: [string, number][] }) | undefined;
  const settled = line(lines, "settled") as (ReportLine & { settled?: Record<string, Record<string, string>> }) | undefined;
  const running = state.operation === "publish round";
  const weights = Object.fromEntries(outcome?.weights ?? []);
  const regions = result?.copies.regions ?? [];
  const blocked = Boolean(state.operation) || state.recover?.stage === "armed" || (state.cluster.up ?? 0) < 5;
  const head = state.cluster.run?.head ?? 0;
  const allMatch = result && Object.values(result.matches).every(Boolean);

  return (
    <div className="stack" style={{ gap: 16 }}>
      <div className="pipe">
        <div className="pipe-step" data-on={offered.length > 0}>
          <span className="label">1 · Updates</span>
          {HOSPITALS.map((h) => {
            const o = offered.find((x) => ownerOf(String(x.contribution)) === h.id);
            return (
              <div key={h.id} className="small">
                {o ? <Status tone={o.verdict === "accepted" ? "ok" : "bad"}>{h.letter}</Status> : <Status tone="off">{h.letter}</Status>}{" "}
                {weights[h.id] != null ? `${Math.round(weights[h.id]! * 100)}%` : ""}
              </div>
            );
          })}
          <span className="small muted">{trained ? `${trained.attempts?.[0]?.summary?.num_samples ?? "?"} images each` : running ? "training" : "waiting"}</span>
        </div>
        <div className="pipe-step" data-on={Boolean(frozen)}>
          <span className="label">2 · Average</span>
          <span>Weighted by images trained</span>
          <span className="small mono muted">
            {result ? short(result.copies.digest, 8) : frozen?.window ? `locked: ${frozen.window.frozen.map((c) => letterOf(ownerOf(c))).join(", ")}` : "—"}
          </span>
        </div>
        <div className="pipe-step" data-on={Boolean(outcome)}>
          <span className="label">3 · Copies</span>
          {HOSPITALS.map((h) => (
            <Status key={h.id} tone={regions.includes(h.id) ? "ok" : "off"}>
              store {h.letter}
            </Status>
          ))}
          <span className="small muted">{result ? `${regions.length} verified, 3 needed` : "3 needed"}</span>
        </div>
        <div className="pipe-step" data-on={Boolean(outcome?.version)}>
          <span className="label">4 · Commit</span>
          <b className="mono big">
            v{outcome?.version ? outcome.version - 1 : head} → v{outcome?.version ?? head + 1}
          </b>
          <span className="small muted">one atomic write</span>
        </div>
      </div>
      <div className="privates">
        <span className="label">Private side: Head and Tail never join the average</span>
        <div className="row">
          {HOSPITALS.map((h) => {
            const verdict = settled?.settled?.[h.id] ? Object.values(settled.settled[h.id]!)[0] : null;
            return (
              <span key={h.id} className="chip">
                <b>{h.letter}</b> {verdict === "promoted" ? "staged → kept" : verdict ? `staged → ${verdict}` : trained ? "staged" : "—"}
              </span>
            );
          })}
        </div>
        <p className="small muted">A staged Head and Tail is kept only after the new version exists in etcd. If the commit fails it is thrown away.</p>
      </div>
      <div className="row" style={{ flexWrap: "wrap" }}>
        <button type="button" className="btn primary" disabled={blocked || pending} onClick={() => run("/api/publish")}>
          {running ? (
            <>
              <span className="spinner" /> Round running
            </>
          ) : round ? (
            "Run another round"
          ) : (
            "Run a round"
          )}
        </button>
        {result && (
          <Status tone={allMatch ? "ok" : "bad"}>
            {allMatch ? "Equal to the same work trained alone: Backbone and all four private parts" : "Differs from the reference"}
          </Status>
        )}
        {!running && (state.cluster.up ?? 0) < 5 && <span className="small muted">Bring every voter back under Resilience › Cluster first.</span>}
      </div>
      {error && <ErrorLine>{error}</ErrorLine>}
      {round && (
        <p className="small faint">
          Data: {round.data}, {round.budget} batches per hospital. Source: the coordinator's report, the etcd transaction and the local artifact stores.
        </p>
      )}
      <Feed screens={["publish"]} />
    </div>
  );
}

export default function Publish() {
  return (
    <div className="stage">
      <header className="stage-head">
        <div className="row">
          <span className="label">Training › Publish</span>
        </div>
        <h1>Four updates become one new version, exactly once.</h1>
        <p className="lede">
          After each round, the four hospitals' Backbone updates are averaged and stored in three places. Only when the copies check out does a single
          write make the new version official.
        </p>
      </header>
      <RecordedHistory />
      <section className="stack" style={{ gap: 12 }}>
        <div className="row">
          <h2>Run a round here</h2>
          <LabProvenance />
        </div>
        <p className="small muted" style={{ maxWidth: "70ch" }}>
          Starts a coordinator process on this machine. It opens a window on the current version, lets all four local hospitals train at once, then
          averages, copies and publishes. About 40 seconds on real images, including the check at the end.
        </p>
        <LabGate what="Publishing a round">
          <LivePipeline />
        </LabGate>
      </section>
    </div>
  );
}
