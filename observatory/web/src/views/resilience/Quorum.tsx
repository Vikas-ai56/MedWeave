import { useState } from "react";

import { Bars } from "../../components/charts/Bars";
import { ChartCard } from "../../components/charts/ChartCard";
import { Explain, Provenance, Status } from "../../components/ui";
import { recorded } from "../../records/recorded";
import { useDemoProgress } from "../../demo/store";
import { SITES } from "../../domain/sites";
import { sec } from "../../lib/format";

/** The demo walks through these voter sets; outside the demo the visitor toggles voters freely. */
const DEMO_STATES: string[][] = [[], ["inst-4"], ["inst-4", "inst-2"], ["inst-4", "inst-2", "inst-1"], ["inst-4", "inst-2"]];


const nodeLetters = (nodes: string) => nodes.split("+").map((n) => n.split("-").pop()?.toUpperCase()).join("+");
export default function Quorum() {
  const demo = useDemoProgress("quorum");
  const [down, setDown] = useState<string[]>([]);
  const stopped = demo == null ? down : DEMO_STATES[Math.min(DEMO_STATES.length - 1, Math.floor(demo * DEMO_STATES.length))]!;
  const up = SITES.length - stopped.length;
  const ok = up >= 3;
  const rows = recorded.c2_failover.rows;
  const derived = (name: string) => recorded.derived.find((d) => d.name === name);

  return (
    <div className="stage">
      <header className="stage-head">
        <div className="row">
          <span className="label">Resilience › Why three of five</span>
        </div>
        <h1>Any three voters can keep the record. Two cannot.</h1>
        <p className="lede">
          etcd stores the run's shared history. A write is committed once a majority of the five voters have it. Four hospitals plus the Seoul witness
          make five, so the system survives any two failures, and the witness never trains or holds data.
        </p>
      </header>

      <div className="two">
        <section className="chart-card">
          <div className="spread">
            <div className="row">
              <h3>Try it</h3>
              <Provenance kind="explanation" detail="A teaching model of the majority rule; nothing runs" />
            </div>
            <button type="button" className="btn ghost small" disabled={demo != null || !down.length} onClick={() => setDown([])}>
              Bring all back
            </button>
          </div>
          <div className="voters big" role="group" aria-label="Voters: select to stop or start">
            {SITES.map((s) => {
              const isDown = stopped.includes(s.id);
              return (
                <button
                  key={s.id}
                  type="button"
                  className={`voter${isDown ? " down" : ""}`}
                  aria-pressed={!isDown}
                  disabled={demo != null}
                  style={{ ["--c" as string]: s.color }}
                  onClick={() => setDown(isDown ? down.filter((d) => d !== s.id) : [...down, s.id])}
                >
                  <span className="c">{s.letter}</span>
                  <small>{s.city}</small>
                  <small>{isDown ? "stopped" : s.role === "witness" ? "votes only" : "votes"}</small>
                </button>
              );
            })}
          </div>
          <div className={`quorum-verdict ${ok ? "ok" : "bad"}`} aria-live="polite">
            <Status tone={ok ? "ok" : "bad"}>
              {up} of 5 up · {ok ? "writes commit" : "writes wait"}
            </Status>
            <p>
              {ok
                ? stopped.length
                  ? `The ${up} remaining voters are a majority. If the leader was among the stopped ones, they elect a new one in about a second and carry on.`
                  : "All five agree. Stop up to two and nothing changes for training."
                : "Three or more are gone. No majority exists, so no write can commit. Training pauses safely; nothing wrong is written. It resumes when a voter returns."}
            </p>
          </div>
        </section>
        <Explain
          simple="Majority, not unanimity: three of five is enough, so two sites can be down for maintenance or failure at once."
          technical="etcd uses Raft. A leader appends each write and commits it once a majority has stored it. Any two majorities overlap in at least one voter, so a committed write is never lost and two leaders can never both commit. With four voters a majority would also be three, so adding a fifth voter, the witness, buys tolerance of a second failure."
          verify={`On one machine, with five etcd voters, two were stopped ${rows.length} times. A new leader was observed after ${derived("c2/new_leader_s_median")?.value} s at the median (${derived("c2/new_leader_s_median")?.detail}); stopped voters rejoined in ${derived("c2/rejoin_s_range")?.value} s. In ${derived("c2/witness_led_during")?.value} of ${rows.length} runs the witness itself was the Raft leader during the outage. Across regions, leader election also pays the round trip, which was not measured.`}
        />
      </div>

      <ChartCard
        title="Two voters stopped, five voters on one machine"
        kind="recorded-local"
        file="c2-failover.csv"
        rows={rows.map((r) => ({ ...r }))}
        evidence={{ statement: "Two of five etcd voters stopped on purpose, five voters on loopback on one machine; time to a new leader, to a committed write, and to rejoin. The same test across regions has not been recorded.", source: recorded.c2_failover.source, claims: ["CL-15"] }}
        means={`Every run kept accepting writes: the slowest new write committed ${sec(Math.max(...rows.map((r) => r.write_committed_s)), 2)} after two voters stopped, and every run passed its ${rows[0]?.checks ?? ""} checks.`}
      >
        <Bars
          bars={rows.map((r, i) => ({
            key: `${r.run}-${i}`,
            label: `${r.run.split("/")[1]?.replace("-", " ")} · ${nodeLetters(r.stopped)} stopped · ${nodeLetters(r.leader_during)} led`,
            value: r.write_committed_s,
            color: "var(--blue)",
            tooltip: (
              <>
                <b>{r.run}</b>
                <span>
                  leader {r.leader_before} → {r.leader_during} {r.leader_changed ? "(changed)" : "(kept)"}
                </span>
                <span className="mono small">
                  new leader {sec(r.new_leader_observed_s, 2)} · write {sec(r.write_committed_s, 2)} · rejoin {sec(r.rejoined_converged_s, 2)}
                </span>
              </>
            ),
          }))}
          format={(v) => `${v.toFixed(2)} s`}
          labelWidth={260}
          ariaLabel="Seconds until a write committed after two voters stopped"
        />
      </ChartCard>
    </div>
  );
}
