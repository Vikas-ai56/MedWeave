import { useState } from "react";

import { Provenance, Status, type Tone } from "../../components/ui";
import { sec } from "../../lib/format";
import { recorded } from "../../records/recorded";

const TONE: Record<string, Tone> = { Shown: "ok", Built: "info", Partial: "warn", Pending: "off" };

const SLOWEST = recorded.g3.rounds.filter((r) => r.run === "g3-train").map((r) => r.slowest_owner_s);

/** Evidence recorded after observatory/recorded.py was written, shown beside its status instead of silently changing it. */
const SINCE: Record<string, string> = {
  Concurrency: `AWS run g3-1216: all four owners overlapped for at least ${sec(Math.min(...recorded.g3.rounds.map((r) => r.overlap_lower_bound_s)), 2)} in every round across four regions (CL-02).`,
  Availability: "Still one machine for etcd failover (CL-15). On AWS, inference survived a worker and a node failure with client failover.",
  "Load balancing": `The coordinator's adaptive placement moved to nearby pairs across the five AWS rounds; the slowest owner fell from ${sec(SLOWEST[0])} to ${sec(Math.min(...SLOWEST))}.`,
  "Scale out": "Measured for inference on AWS (one to four nodes). Not yet for training owners.",
  "Scale up": "Measured for inference on AWS (one to eight model slots). Not yet for training.",
};

export default function Properties() {
  const { properties, headlines, honest } = recorded.observatory;
  const [open, setOpen] = useState<string | null>(null);
  return (
    <div className="stage">
      <header className="stage-head">
        <div className="row">
          <span className="label">Evidence › Properties</span>
          <Provenance kind="recorded-local" detail="observatory/recorded.py" />
        </div>
        <h1>Which distributed properties hold, and how sure we are.</h1>
        <p className="lede">
          Shown means demonstrated and checked. Built means the code exists. Partial means part of it is shown. Pending means not yet measured. Later
          evidence is listed beside the status rather than quietly upgrading it.
        </p>
      </header>
      <div className="figures">
        {headlines.map((h) => (
          <div className="figure" key={h.label} title={`${h.source} · ${h.revision} · ${h.date}`}>
            <span className="v">{h.value}</span>
            <span className="k">{h.label}</span>
          </div>
        ))}
      </div>
      <ul className="props">
        {properties.map((p) => (
          <li key={p.property}>
            <button type="button" aria-expanded={open === p.property} onClick={() => setOpen(open === p.property ? null : p.property)}>
              <span className="name">{p.property}</span>
              <Status tone={TONE[p.status] ?? "off"}>{p.status}</Status>
              <span className="ev">
                {p.evidence}
                {SINCE[p.property] && (
                  <span className="since small">
                    <b>Since then:</b> {SINCE[p.property]}
                  </span>
                )}
              </span>
              <span className="chev" aria-hidden="true">{open === p.property ? "−" : "+"}</span>
            </button>
            {open === p.property && (
              <div className="more">
                <span className="small muted">Work items: {p.items}</span>
              </div>
            )}
          </li>
        ))}
      </ul>
      <section className="honest">
        <h2>{honest.title}</h2>
        <p>{honest.text}</p>
        <span className="small faint">
          {honest.source} · {honest.revision}
        </span>
      </section>
    </div>
  );
}
