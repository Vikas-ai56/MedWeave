import { recorded } from "../../records/recorded";
import { cityOf, letterOf, site } from "../../domain/sites";
import { rtt, type RoundView } from "../../domain/rounds";
import { openEvidence } from "../../state/evidence";
import { select } from "../../state/selection";
import { ms, pct, sec } from "../../lib/format";
import { Kv, Provenance } from "../ui";

/** What one site did in one recorded round. Opened from the globe or the map labels. */
export function SiteInspector({ id, view }: { id: string; view: RoundView }) {
  const s = site(id);
  if (!s) return null;
  const close = (
    <button type="button" className="btn ghost small" onClick={() => select(null)} aria-label="Close site details">
      Close
    </button>
  );

  if (s.role === "witness") {
    const failover = recorded.c2_failover.rows;
    return (
      <section className="inspector" aria-label={`${s.city} details`} style={{ ["--c" as string]: s.color }}>
        <div className="spread">
          <span className="label">
            {s.region} · witness
          </span>
          {close}
        </div>
        <h2>{s.city}</h2>
        <p className="muted">
          A fifth etcd voter. It holds no images, trains nothing and serves no Backbone. It exists so that four hospitals plus one tie-breaker make a
          five-voter quorum that survives two failures.
        </p>
        <Kv
          rows={[
            ["role", "etcd voter only"],
            ["data held", "none"],
            ["failover runs, local", String(failover.length)],
            ["checks passed", `${failover.filter((r) => r.checks_passed).length} of ${failover.length}`],
          ]}
        />
        <div className="row">
          <Provenance kind="recorded-local" />
          <a className="small" href="#/resilience/quorum">
            Why three of five
          </a>
        </div>
      </section>
    );
  }

  const placement = view.placements.find((p) => p.owner === id);
  const serves = view.placements.find((p) => p.provider === id);
  const accuracy = view.accuracy.find((a) => a.site === id);
  const parity = recorded.g3.parity.find((p) => p.site === id);
  const link = placement ? rtt(id, placement.provider) : null;
  const interval = view.intervals.find((i) => i.site === id);

  return (
    <section className="inspector" aria-label={`${s.city} details`} style={{ ["--c" as string]: s.color }}>
      <div className="spread">
        <span className="label">
          {s.region} · {s.label}
        </span>
        {close}
      </div>
      <h2>
        {s.city} <span className="letter">{s.letter}</span>
      </h2>
      <p className="muted">
        In round {view.round} its images trained here while {placement ? cityOf(placement.provider) : "another site"} ran the Backbone for it
        {serves ? `, and it ran the Backbone for ${cityOf(serves.owner)}` : ""}.
      </p>
      <Kv
        rows={[
          ["training time", sec(placement?.ownerSeconds)],
          ["Backbone provider", placement ? `${cityOf(placement.provider)} (${letterOf(placement.provider)})` : "—"],
          ["round trip to provider", ms(link, 1)],
          ["batch cycle p50 / p95", placement ? `${ms(placement.cycleP50)} / ${ms(placement.cycleP95)}` : "—"],
          ["steps served for others", String(serves?.providerSteps ?? 0)],
          ["test accuracy after round", pct(accuracy?.test_accuracy)],
          ["test images", accuracy ? accuracy.test_samples.toLocaleString() : "—"],
        ]}
      />
      <div className="row">
        <button
          type="button"
          className="btn small"
          onClick={() =>
            openEvidence({
              title: `${s.city} in round ${view.round}`,
              kind: "recorded-aws",
              statement: `Owner time, provider and accuracy of ${s.city} in round ${view.round} of the recorded run, with its start and finish bounds.`,
              source: { ...recorded.g3.source, path: recorded.g3.source.path },
              claims: ["CL-02", "CL-03", "CL-01"],
              rows: [
                ...(interval ? [{ ...interval }] : []),
                ...(accuracy ? [{ ...accuracy }] : []),
                ...(parity ? [{ ...parity, note: "parity run, round 1" }] : []),
              ],
            })
          }
        >
          Show the rows
        </button>
        <Provenance kind="recorded-aws" />
      </div>
    </section>
  );
}
