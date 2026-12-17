import { useState } from "react";

import { Bars } from "../components/charts/Bars";
import { ChartCard } from "../components/charts/ChartCard";
import { LineChart } from "../components/charts/LineChart";
import { Provenance, Segmented } from "../components/ui";
import { recorded } from "../records/recorded";
import { useDemoProgress } from "../demo/store";
import { HOSPITALS, SITES, cityOf, site } from "../domain/sites";
import { ms, pct, sec } from "../lib/format";

type Topic = "all" | "accuracy" | "speed" | "network" | "privacy" | "negative";

const TOPICS: { value: Topic; label: string }[] = [
  { value: "all", label: "All" },
  { value: "accuracy", label: "Accuracy" },
  { value: "speed", label: "Speed and overlap" },
  { value: "network", label: "Network" },
  { value: "privacy", label: "Privacy" },
  { value: "negative", label: "What did not work" },
];

const g3 = recorded.g3;
const d = (name: string) => recorded.derived.find((x) => x.name === name);

function Rtt() {
  const ids = SITES.map((s) => s.id);
  const max = Math.max(...g3.wan_icmp.map((w) => w.avg_ms));
  return (
    <table className="heat" aria-label="ICMP round trip between every pair of sites">
      <thead>
        <tr>
          <th scope="col">from ↓ · to →</th>
          {ids.map((id) => (
            <th key={id} scope="col">
              {cityOf(id)}
            </th>
          ))}
        </tr>
      </thead>
      <tbody>
        {ids.map((from) => (
          <tr key={from}>
            <th scope="row">
              <i className="swatch" style={{ background: site(from)?.color }} /> {cityOf(from)}
            </th>
            {ids.map((to) => {
              const v = g3.wan_icmp.find((w) => w.from === from && w.to === to)?.avg_ms;
              const t = v == null ? 0 : v / max;
              return (
                <td key={to} style={{ background: from === to ? "transparent" : `color-mix(in srgb, var(--blue) ${Math.round(8 + t * 62)}%, var(--bg))` }}>
                  {from === to ? "" : v == null ? "—" : ms(v, 0)}
                </td>
              );
            })}
          </tr>
        ))}
      </tbody>
    </table>
  );
}

export default function Experiments() {
  const demo = useDemoProgress("experiments");
  const [manual, setTopic] = useState<Topic>("all");
  const topic: Topic = demo == null ? manual : (["accuracy", "speed", "network", "privacy", "negative"] as Topic[])[Math.min(4, Math.floor(demo * 5))]!;
  const show = (t: Topic) => topic === "all" || topic === t;
  const train = g3.rounds.filter((r) => r.run === "g3-train");
  const throughput = recorded.derived.filter((x) => x.name.startsWith("round_samples_per_s/g3-train/"));
  const noise = recorded.derived.filter((x) => x.name.startsWith("noise/sigma="));

  return (
    <div className="stage experiments">
      <header className="stage-head">
        <div className="row">
          <span className="label">Experiments</span>
        </div>
        <h1>What was measured, and what it means.</h1>
        <p className="lede">Every chart names its source and exports its rows. Results that went against the design are shown with the same weight.</p>
      </header>
      <Segmented label="Topic" value={topic} onChange={setTopic} options={TOPICS} />

      <div className="chart-grid">
        {show("accuracy") && (
          <ChartCard
            title="Accuracy per hospital, v1 to v5"
            kind="recorded-aws"
            file="g3-accuracy.csv"
            rows={g3.accuracy.map((a) => ({ ...a }))}
            evidence={{ statement: "Test accuracy of each site after each published version of run g3-1216.", source: g3.source, claims: ["CL-03"] }}
            means={`Five rounds across four regions reach ${pct(Number(d("g3/round5_test_accuracy_mean")?.value))} mean test accuracy (${d("g3/round5_test_accuracy_mean")?.detail}). Rounds were short: one local epoch each.`}
          >
            <LineChart
              series={HOSPITALS.map((h) => ({
                key: h.id,
                label: h.city,
                color: h.color,
                points: g3.accuracy.filter((a) => a.run === "g3-train" && a.site === h.id).map((a) => ({ x: a.version, y: a.test_accuracy })),
              }))}
              xLabel="version"
              yLabel="test accuracy"
              xFormat={(x) => `v${x}`}
              yFormat={(y) => `${Math.round(y * 100)}%`}
              yDomain={[0.55, 0.9]}
              height={240}
              ariaLabel="Accuracy per hospital by version"
            />
          </ChartCard>
        )}
        {show("accuracy") && (
          <ChartCard
            title="Bit-for-bit parity across regions"
            kind="recorded-aws"
            file="g3-parity.csv"
            rows={g3.parity.map((p) => ({ ...p }))}
            evidence={{ statement: "One round across four regions compared with the same work in one process.", source: g3.source, claims: ["CL-01"] }}
            means="Splitting the model across four regions changed nothing numerically: every Backbone and private part equals the single-process reference exactly. Distribution costs time, not correctness."
          >
            <table className="table">
              <thead>
                <tr>
                  <th>site</th>
                  <th>Backbone</th>
                  <th>Head and Tail</th>
                  <th className="n">alone</th>
                  <th className="n">across regions</th>
                </tr>
              </thead>
              <tbody>
                {g3.parity.map((p) => (
                  <tr key={p.site}>
                    <td>{cityOf(p.site)}</td>
                    <td className={p.backbone_identical ? "ok" : "bad"}>{p.backbone_identical ? "identical" : `differs ${p.backbone_max_abs_difference}`}</td>
                    <td className={p.private_identical ? "ok" : "bad"}>{p.private_identical ? "identical" : "differs"}</td>
                    <td className="n mono">{sec(p.seconds_alone_in_process)}</td>
                    <td className="n mono">{sec(p.seconds_across_regions)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </ChartCard>
        )}
        {show("speed") && (
          <ChartCard
            title="Overlap lower bound per round"
            kind="recorded-aws"
            file="g3-overlap.csv"
            rows={g3.rounds.map((r) => ({ ...r }))}
            evidence={{ statement: "Seconds during which all four owners were provably training at once.", source: g3.source, claims: ["CL-02"] }}
            means="All four owners trained together for over a minute in every round, after subtracting clock uncertainty. Concurrency is proven, not inferred."
          >
            <Bars
              bars={g3.rounds.map((r) => ({ key: `${r.run}-${r.round}`, label: r.run === "g3-parity" ? "parity" : `round ${r.round}`, value: r.overlap_lower_bound_s, color: "var(--accent)" }))}
              format={(v) => `${v.toFixed(1)} s`}
              labelWidth={80}
              ariaLabel="Overlap lower bound per round"
            />
          </ChartCard>
        )}
        {show("speed") && (
          <ChartCard
            title="Throughput: across regions against alone"
            kind="recorded-aws"
            file="g3-throughput.csv"
            rows={recorded.derived.filter((x) => x.name.includes("samples_per_s")).map((x) => ({ ...x }))}
            evidence={{ statement: "Samples per second of a four-owner round across regions, and of one owner's epoch in one process.", source: g3.source, claims: ["CL-17"] }}
            means="A round across regions processes fewer samples per second than one owner alone in one process. The network round trip, not compute, is the cost of keeping data in place."
          >
            <Bars
              bars={[
                ...throughput.map((x) => ({ key: x.name, label: `round ${x.name.slice(-1)}, 4 regions`, value: Number(x.value), color: "var(--blue)" })),
                ...recorded.derived
                  .filter((x) => x.name.startsWith("alone_samples_per_s/"))
                  .map((x) => ({ key: x.name, label: `${cityOf(x.name.split("/")[1] ?? "")} alone`, value: Number(x.value), color: "var(--line-strong)" })),
              ]}
              format={(v) => `${Math.round(v).toLocaleString()}/s`}
              labelWidth={150}
              ariaLabel="Samples per second"
            />
          </ChartCard>
        )}
        {show("speed") && (
          <ChartCard
            title="Slowest owner per round"
            kind="recorded-aws"
            file="g3-round-time.csv"
            rows={train.map((r) => ({ round: r.round, slowest_owner_s: r.slowest_owner_s, fastest_owner_s: r.fastest_owner_s }))}
            evidence={{ statement: "Round duration is set by its slowest owner.", source: g3.source }}
            means="Rounds got shorter as the coordinator moved to nearby provider pairs (see Training › Placement)."
          >
            <LineChart
              series={[{ key: "slow", label: "slowest owner", color: "var(--site-d)", points: train.map((r) => ({ x: r.round, y: r.slowest_owner_s })) }]}
              xLabel="round"
              yLabel="seconds"
              yDomain={[0, 150]}
              xFormat={(x) => `R${x}`}
              yFormat={(y) => `${y} s`}
              height={220}
              ariaLabel="Slowest owner seconds per round"
            />
          </ChartCard>
        )}
        {show("network") && (
          <ChartCard
            title="Round trip between every pair of sites"
            kind="recorded-aws"
            file="g3-wan-icmp.csv"
            rows={g3.wan_icmp.map((w) => ({ ...w }))}
            evidence={{ statement: "ICMP round trip, mean of 50 pings, between the five sites.", source: g3.source, claims: ["CL-07"] }}
            means="Round trips range from about 30 to 175 ms and are not always symmetric. Placement that ignores them pays for it on every batch."
          >
            <Rtt />
          </ChartCard>
        )}
        {show("network") && (
          <ChartCard
            title="Bytes per batch: direct against relay"
            kind="recorded-local"
            file="transport-bytes.csv"
            rows={recorded.transport.bytes.map((b) => ({ ...b }))}
            evidence={{ statement: "Application bytes per PathCNN-v1 batch on the direct mTLS gRPC path and on the HTTPS relay.", source: recorded.transport.source, claims: ["CL-13"] }}
            means="The direct path halves the bytes per batch, because the relay carries every tensor twice. Latency per call was about the same on loopback."
          >
            <Bars
              bars={recorded.transport.bytes.map((b) => ({ key: b.path, label: b.path, value: b.bytes_per_batch / 1e6, color: b.path === "direct-grpc" ? "var(--accent)" : "var(--line-strong)" }))}
              format={(v) => `${v.toFixed(2)} MB`}
              labelWidth={110}
              ariaLabel="Megabytes per batch by transport path"
            />
          </ChartCard>
        )}
        {show("privacy") && (
          <ChartCard
            title="Noise against accuracy"
            kind="recorded-local"
            file="noise-sweep.csv"
            rows={noise.map((n) => ({ sigma: n.name.split("=")[1], value: n.value, detail: n.detail }))}
            evidence={{ statement: "Gaussian noise on the cut activations, one seed, three sequential rounds.", source: recorded.noise.source, claims: ["CL-14"] }}
            means="Up to σ = 0.25 costs a few points; beyond 0.5 accuracy collapses. This is a single seed, and noise here is not a formal privacy guarantee."
          >
            <LineChart
              series={[{ key: "acc", label: "mean accuracy", color: "var(--site-a)", points: noise.map((n) => ({ x: Number(n.name.split("=")[1]), y: Number(n.value) })) }]}
              xLabel="noise σ"
              yLabel="validation accuracy"
              yDomain={[0.4, 0.9]}
              xTicks={[0, 0.25, 0.5, 0.75, 1, 1.25]}
              yFormat={(y) => `${Math.round(y * 100)}%`}
              height={220}
              ariaLabel="Accuracy against noise"
            />
          </ChartCard>
        )}
        {show("negative") && (
          <ChartCard
            title="Averaging at once lost to taking turns"
            kind="recorded-local"
            file="t21-averaging-vs-sequential.csv"
            rows={recorded.t21.rows.map((r) => ({ ...r }))}
            evidence={{ statement: recorded.observatory.honest.text, source: recorded.t21.source, claims: ["CL-09", "CL-10"] }}
            means={`At equal work, averaging four concurrent updates scored ${Math.abs(Number(d("t21/difference_pp_mean")?.value)).toFixed(2)} points below sequential turns (per seed: ${recorded.t21.rows.map((r) => ((r.macro_averaging - r.macro_sequential) * 100).toFixed(1)).join(", ")} points). Owners in one round also trained at different learning rates; that is observed, not proven to be the cause. Concurrency is shown here as a systems property, not as better accuracy.`}
          >
            <Bars
              bars={recorded.t21.rows.flatMap((r) => [
                { key: `s${r.seed}`, label: `seed ${r.seed} sequential`, value: r.macro_sequential, color: "var(--line-strong)" },
                { key: `a${r.seed}`, label: `seed ${r.seed} averaging`, value: r.macro_averaging, color: "var(--blue)" },
              ])}
              format={(v) => pct(v)}
              max={1}
              labelWidth={170}
              ariaLabel="Macro accuracy, sequential against averaging, per seed"
            />
          </ChartCard>
        )}
      </div>
      <div className="row">
        <Provenance kind="recorded-aws" />
        <Provenance kind="recorded-local" />
        <span className="small faint">
          Bundle {recorded.ref} @ {recorded.commit}, built {recorded.generated.slice(0, 10)}.
        </span>
      </div>
    </div>
  );
}
