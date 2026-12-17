import { useState } from "react";

import { Bars } from "../../components/charts/Bars";
import { ChartCard } from "../../components/charts/ChartCard";
import { LineChart } from "../../components/charts/LineChart";
import { Explain, Provenance, Segmented } from "../../components/ui";
import { recorded } from "../../records/recorded";
import { useDemoProgress } from "../../demo/store";
import { roundView, rtt, TRAIN_ROUNDS } from "../../domain/rounds";
import { HOSPITALS, cityOf, letterOf, site } from "../../domain/sites";
import { ms, sec } from "../../lib/format";

function Matrix({ round }: { round: number }) {
  const view = roundView("g3-train", round);
  const chosen = new Map(view.placements.map((p) => [p.owner, p.provider]));
  return (
    <table className="matrix" aria-label={`Who ran whose Backbone in round ${round}, with round-trip times`}>
      <thead>
        <tr>
          <th scope="col">owner ↓ · provider →</th>
          {HOSPITALS.map((h) => (
            <th key={h.id} scope="col">
              {h.city} <span className="faint">{h.letter}</span>
            </th>
          ))}
        </tr>
      </thead>
      <tbody>
        {HOSPITALS.map((owner) => (
          <tr key={owner.id}>
            <th scope="row">
              <i className="swatch" style={{ background: owner.color }} /> {owner.city}
            </th>
            {HOSPITALS.map((provider) => {
              if (owner.id === provider.id)
                return (
                  <td key={provider.id} className="self">
                    itself
                  </td>
                );
              const picked = chosen.get(owner.id) === provider.id;
              const time = rtt(owner.id, provider.id) ?? rtt(provider.id, owner.id);
              return (
                <td key={provider.id} className={picked ? "picked" : ""} aria-label={`${ms(time, 0)} round trip${picked ? ", chosen" : ""}`}>
                  <span className="mono">{ms(time, 0)}</span>
                  {picked && <span className="pick">chosen</span>}
                </td>
              );
            })}
          </tr>
        ))}
      </tbody>
    </table>
  );
}

export default function Placement() {
  const demo = useDemoProgress("placement");
  const [manual, setRound] = useState(1);
  const round = demo == null ? manual : Math.min(5, 1 + Math.floor(demo * 5));
  const view = roundView("g3-train", round);
  const slowest = recorded.g3.rounds.filter((r) => r.run === "g3-train");
  const cycles = recorded.derived.filter((d) => d.name.startsWith("cycle_vs_rtt/g3-train/"));

  return (
    <div className="stage">
      <header className="stage-head">
        <div className="row">
          <span className="label">Training › Placement</span>
          <Provenance kind="recorded-aws" />
        </div>
        <h1>Why this provider?</h1>
        <p className="lede">
          Each hospital needs another hospital to run its Backbone. Before each round the coordinator pairs owners with providers. The pairing is
          recorded; so is what it cost.
        </p>
      </header>

      <div className="two">
        <section className="chart-card">
          <div className="spread" style={{ flexWrap: "wrap", gap: 10 }}>
            <h3>Pairs in round {round}</h3>
            <Segmented label="Round" value={round} onChange={setRound} options={TRAIN_ROUNDS.map((r) => ({ value: r, label: `Round ${r}` }))} />
          </div>
          <Matrix round={round} />
          <p className="small muted">Cells show the measured ICMP round trip between the two regions. The highlighted cell is the provider the run used.</p>
        </section>
        <section className="stack" style={{ gap: 14 }}>
          <span className="label">The rule, in order</span>
          <ol className="rules">
            <li>
              <b>Pair as many owners as possible.</b> Nobody sits a round out if a provider is free.
            </li>
            <li>
              <b>Then favour owners that waited.</b> An owner skipped last round outranks any speed gain.
            </li>
            <li>
              <b>Then pick the fastest pairs.</b> Measured pair times, smoothed across rounds, decide the rest. Before any times exist, the fixed ring A→B→C→D→A
              breaks ties.
            </li>
          </ol>
          <Explain
            simple={
              round === 1
                ? "Round 1 had no timing yet, so it used the ring: Mumbai's Backbone ran in Singapore, Singapore's in Tokyo, and so on, including Sydney to Mumbai, the longest link."
                : `By round ${round} the coordinator had measured each pair. ${view.placements.map((p) => `${cityOf(p.owner)} → ${cityOf(p.provider)}`).join(", ")}.`
            }
            technical="A minimum-cost maximum matching over owners and providers (coordinator/scheduling/adaptive.py). Pair cost is an exponential moving average of measured pair seconds, α = 0.35, plus a penalty for earlier failures and the probe time of each side."
            verify="This view shows the pairs the run recorded and their measured times. It does not recompute the scheduler's internal estimates, which the run did not export."
          />
        </section>
      </div>

      <ChartCard
        title="Slowest owner per round"
        kind="recorded-aws"
        file="slowest-owner-by-round.csv"
        rows={slowest.map((r) => ({ round: r.round, slowest_owner_s: r.slowest_owner_s, fastest_owner_s: r.fastest_owner_s }))}
        evidence={{ statement: "A round lasts as long as its slowest owner. Owner seconds per round from run g3-1216.", source: recorded.g3.source }}
        means={
          <>
            Once pairs moved to nearby regions, the slowest owner dropped from {sec(slowest[0]?.slowest_owner_s)} to {sec(Math.min(...slowest.map((r) => r.slowest_owner_s)))}.
            The fastest owner stayed near 70 s: its own compute was never the limit.
          </>
        }
      >
        <LineChart
          series={[
            { key: "slow", label: "slowest owner", color: "var(--site-d)", points: slowest.map((r) => ({ x: r.round, y: r.slowest_owner_s })) },
            { key: "fast", label: "fastest owner", color: "var(--site-b)", points: slowest.map((r) => ({ x: r.round, y: r.fastest_owner_s })) },
          ]}
          xLabel="round"
          yLabel="seconds"
          yDomain={[0, 150]}
          xFormat={(x) => `R${x}`}
          yFormat={(y) => `${y} s`}
          ariaLabel="Slowest and fastest owner seconds per round"
          height={240}
        />
      </ChartCard>

      <ChartCard
        title="Batch cycle against network round trip"
        kind="recorded-aws"
        file="cycle-vs-rtt.csv"
        rows={cycles.map((c) => ({ pair: c.name.split("/").pop(), share_of_cycle_on_network: c.value, detail: c.detail }))}
        evidence={{ statement: "Median batch cycle of each owner→provider pair compared with two network round trips (forward and backward).", source: recorded.g3.source, claims: ["CL-16", "CL-08", "CL-07"] }}
        means="Two network round trips make up 65 to 91 percent of every batch. Distance, not compute, sets the pace, which is why the scheduler's move to nearby pairs paid off."
      >
        <Bars
          bars={cycles.map((c) => {
            const [from, to] = (c.name.split("/").pop() ?? "").split("->");
            return {
              key: c.name,
              label: `${letterOf(from ?? "")} → ${letterOf(to ?? "")}  ${cityOf(from ?? "")}–${cityOf(to ?? "")}`,
              value: Number(c.value),
              color: site(from ?? "")?.color,
              tooltip: (
                <>
                  <b>
                    {cityOf(from ?? "")} → {cityOf(to ?? "")}
                  </b>
                  <span>{c.detail}</span>
                </>
              ),
            };
          })}
          format={(v) => `${Math.round(v * 100)}%`}
          max={1}
          labelWidth={220}
          ariaLabel="Share of each batch cycle spent on two network round trips"
        />
      </ChartCard>
    </div>
  );
}
