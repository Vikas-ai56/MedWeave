import { useState } from "react";

import { Bars } from "../../components/charts/Bars";
import { ChartCard } from "../../components/charts/ChartCard";
import { Figure, Provenance, Segmented, Status } from "../../components/ui";
import { recorded, type Phase } from "../../records/recorded";
import { siteByCity } from "../../domain/sites";
import { ms, pct } from "../../lib/format";

const inf = recorded.inference;
const source = { path: inf.source.path, date: inf.source.date, environment: inf.source.environment, ref: inf.source.report };
const REGIONS = ["mumbai", "singapore", "tokyo", "sydney"];
const title = (r: string) => r[0]!.toUpperCase() + r.slice(1);

function Heatmap({ metric }: { metric: "warm_p50_ms" | "cold_ms" | "tcp_p50_ms" }) {
  const values = inf.matrix.map((m) => m[metric] ?? 0);
  const max = Math.max(...values);
  return (
    <table className="heat" aria-label="Latency from each client region to each Backbone region">
      <thead>
        <tr>
          <th scope="col">client ↓ · Backbone →</th>
          {REGIONS.map((r) => (
            <th key={r} scope="col">
              {title(r)}
            </th>
          ))}
        </tr>
      </thead>
      <tbody>
        {REGIONS.map((from) => (
          <tr key={from}>
            <th scope="row">
              <i className="swatch" style={{ background: siteByCity(from)?.color }} /> {title(from)}
            </th>
            {REGIONS.map((to) => {
              const v = inf.matrix.find((m) => m.from === from && m.to === to)?.[metric];
              const t = v == null ? 0 : Math.sqrt(v / max);
              return (
                <td key={to} style={{ background: `color-mix(in srgb, var(--blue) ${Math.round(8 + t * 62)}%, var(--bg))` }} className={t > 0.6 ? "dark" : ""}>
                  {v == null ? "—" : ms(v, v < 10 ? 1 : 0)}
                </td>
              );
            })}
          </tr>
        ))}
      </tbody>
    </table>
  );
}

const PHASES = ["before", "during", "after"] as const;

export default function Measured() {
  const [metric, setMetric] = useState<"warm_p50_ms" | "cold_ms" | "tcp_p50_ms">("warm_p50_ms");
  const stages = inf.decomposition.stages_ms;
  const scenarios: [string, string, { before: Phase; during: Phase; after: Phase }][] = [
    ["worker_failure_neighbour_forwarding", "A worker process dies; its node forwards to a neighbour", inf.availability.worker_failure_neighbour_forwarding!],
    ["node_failure_client_failover", "A whole node dies; clients fail over to another region", inf.availability.node_failure_client_failover!],
    ["worker_hang_sigstop", "A worker hangs without dying", inf.availability.worker_hang_sigstop!],
    ["stay_down", "A node stays down for the rest of the run", inf.stay_down],
  ].filter((s) => s[2]) as [string, string, { before: Phase; during: Phase; after: Phase }][];

  return (
    <div className="stage">
      <header className="stage-head">
        <div className="row">
          <span className="label">Inference › Measured on AWS</span>
          <Provenance kind="recorded-aws" detail={`${inf.source.report} · release ${inf.source.release}`} />
        </div>
        <h1>Correct, fast inside a region, and still answering when parts fail.</h1>
        <p className="lede">
          The inference deployment served the trained {inf.source.model} model from four regions. These are its measured results; the page does not
          connect to it.
        </p>
      </header>

      <div className="figures">
        <Figure value={`${inf.correctness.passed.toLocaleString()} / ${inf.correctness.requested.toLocaleString()}`} label="test images identical to the unsplit model" tone="ok" />
        <Figure value={ms(inf.correctness.warm.p50_ms, 2)} label="warm request, same region, median" />
        <Figure value={`${Math.round(Math.max(...inf.scale_out.map((s) => s.rps)))}`} label="requests per second, best scale-out" />
      </div>

      <ChartCard
        title="Latency between regions"
        kind="recorded-aws"
        file="inference-region-matrix.csv"
        rows={inf.matrix.map((m) => ({ ...m }))}
        evidence={{ statement: "Each client region calling each Backbone region: TCP connect, first request and warm request latency.", source }}
        controls={
          <Segmented
            label="Metric"
            value={metric}
            onChange={setMetric}
            options={[
              { value: "warm_p50_ms", label: "Warm p50" },
              { value: "cold_ms", label: "First request" },
              { value: "tcp_p50_ms", label: "TCP connect" },
            ]}
          />
        }
        means="Inside a region a request takes about 2.6 ms. Across regions the time is almost exactly the network round trip, so serving the Backbone near the client matters far more than the model's speed."
      >
        <Heatmap metric={metric} />
      </ChartCard>

      <div className="two even">
        <ChartCard
          title="Where one request spends its time"
          kind="recorded-aws"
          file="inference-stages.csv"
          rows={Object.entries(stages).map(([k, v]) => ({ stage: k, ...v }))}
          evidence={{ statement: "Per-stage timing of a same-region split request.", source }}
          means={`The remote call is ${Math.round((stages.rpc_ms.p50 / stages.total_ms.p50) * 100)}% of the total even inside one region. Running the Backbone locally would take ${ms(stages.local_backbone_ms.p50, 2)}.`}
        >
          <Bars
            bars={(["head_ms", "pack_ms", "rpc_ms", "unpack_ms", "tail_ms"] as const).map((k) => ({
              key: k,
              label: k.replace("_ms", ""),
              value: stages[k].p50,
              whisker: [stages[k].p50, stages[k].p95] as [number, number],
              color: k === "rpc_ms" ? "var(--blue)" : "var(--site-a)",
            }))}
            format={(v) => `${v.toFixed(2)} ms`}
            labelWidth={70}
            ariaLabel="Median time per stage, with the 95th percentile as a whisker"
          />
        </ChartCard>
        <ChartCard
          title="More nodes, more throughput"
          kind="recorded-aws"
          file="inference-scale-out.csv"
          rows={inf.scale_out.map((s) => ({ nodes: s.nodes, clients: s.clients, rps: s.rps, speedup: s.speedup, efficiency_pct: s.efficiency_pct, errors: s.errors }))}
          evidence={{ statement: "Requests per second with one to four inference nodes under a fixed client load.", source }}
          means={`Throughput grew to ${inf.scale_out[inf.scale_out.length - 1]?.speedup.toFixed(2)}× with ${inf.scale_out[inf.scale_out.length - 1]?.nodes} nodes, with zero errors. Adding model slots on one node helped little: ${Math.round(inf.scale_up[0]!.rps)} to ${Math.round(Math.max(...inf.scale_up.map((s) => s.rps)))} requests per second.`}
        >
          <Bars
            bars={inf.scale_out.map((s) => ({ key: String(s.nodes), label: `${s.nodes} node${s.nodes > 1 ? "s" : ""}`, value: s.rps, color: "var(--blue)" }))}
            format={(v) => `${Math.round(v)}/s`}
            labelWidth={70}
            ariaLabel="Requests per second by number of nodes"
          />
        </ChartCard>
      </div>

      <section className="chart-card">
        <div className="row">
          <h3>Failures during serving</h3>
          <Provenance kind="recorded-aws" />
        </div>
        <table className="table">
          <thead>
            <tr>
              <th>what failed</th>
              {PHASES.map((p) => (
                <th key={p} className="n">
                  {p}
                </th>
              ))}
              <th className="n">p95 during</th>
            </tr>
          </thead>
          <tbody>
            {scenarios.map(([key, label, s]) => (
              <tr key={key}>
                <td>{label}</td>
                {PHASES.map((p) => (
                  <td key={p} className="n">
                    <Status tone={s[p].availability >= 0.999 ? "ok" : s[p].availability >= 0.7 ? "warn" : "bad"}>{pct(s[p].availability, 1)}</Status>
                  </td>
                ))}
                <td className="n mono">{ms(s.during.p95_ms, 0)}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className="means">
          <span className="label" style={{ marginRight: 8 }}>
            What this means
          </span>
          A dead worker cost nothing: its node forwarded the few affected requests. Losing a whole node dropped some requests while clients moved to
          another region, and the ones that moved paid the WAN round trip. Availability recovered fully afterwards in every case.
        </p>
      </section>
    </div>
  );
}
