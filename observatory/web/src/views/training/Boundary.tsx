import { ChartCard } from "../../components/charts/ChartCard";
import { LineChart } from "../../components/charts/LineChart";
import { Explain, Provenance, Status } from "../../components/ui";
import { recorded } from "../../records/recorded";
import { pct } from "../../lib/format";

const ATTEMPT: Record<string, string> = {
  etcd_without_tls: "Read the control store without TLS",
  etcd_with_a_split_step_certificate: "Use a hospital's training certificate on the control store",
  provide_without_the_live_leadership: "Ask for Backbone work without the coordinator's live lease",
};

const nice = (attempt: string) => ATTEMPT[attempt] ?? attempt.replace(/_/g, " ");

export default function Boundary() {
  const noise = recorded.derived.filter((d) => d.name.startsWith("noise/sigma="));
  const refusals = recorded.g3.refusals.filter((r) => r.run === "g3-train").length ? recorded.g3.refusals.filter((r) => r.run === "g3-train") : recorded.g3.refusals;
  const unique = [...new Map(refusals.map((r) => [r.attempt, r])).values()];
  const isolation = recorded.g3.isolation.filter((i) => i.run === "g3-parity");
  return (
    <div className="stage">
      <header className="stage-head">
        <div className="row">
          <span className="label">Training › Boundary</span>
        </div>
        <h1>What crosses the boundary, and what does not.</h1>
        <p className="lede">
          Images and labels never leave their hospital. Feature maps do. They are not pictures, but they are derived from pictures, so this page says
          exactly what was tested and what was not.
        </p>
      </header>

      <div className="two even">
        <section className="boundary-list">
          <h3>Stays inside the hospital</h3>
          <ul>
            <li>
              <Status tone="ok">Images</Status> raw 28×28 tissue patches
            </li>
            <li>
              <Status tone="ok">Labels</Status> the diagnosis for each image
            </li>
            <li>
              <Status tone="ok">Head and Tail weights</Status> the private ends of the model
            </li>
          </ul>
        </section>
        <section className="boundary-list">
          <h3>Crosses to another hospital</h3>
          <ul>
            <li>
              <Status tone="warn">Feature maps</Status> float32 [32,14,14] per image, optionally noised
            </li>
            <li>
              <Status tone="warn">Gradients</Status> corrections for the Backbone and the cut
            </li>
            <li>
              <Status tone="info">Backbone versions</Status> shared by design, stored in three places
            </li>
          </ul>
        </section>
      </div>

      <ChartCard
        title="Refused on purpose"
        kind="recorded-aws"
        file="refusals.csv"
        rows={refusals.map((r) => ({ ...r }))}
        evidence={{ statement: "Attempts made on purpose during the AWS run to cross a boundary the design forbids.", source: recorded.g3.source, claims: ["CL-05", "CL-06"] }}
        means={`All ${refusals.length} forbidden attempts were refused. In the parity round each of the four sites opened ${isolation[0]?.files_opened ?? "its"} files and ${isolation.reduce((s, i) => s + i.foreign_files_opened, 0)} of another site's.`}
      >
        <table className="table">
          <thead>
            <tr>
              <th>attempt</th>
              <th>expected</th>
              <th>observed</th>
            </tr>
          </thead>
          <tbody>
            {unique.map((r) => (
              <tr key={r.attempt}>
                <td>{nice(r.attempt)}</td>
                <td className="muted">{r.expected}</td>
                <td>
                  <Status tone={r.refused ? "ok" : "bad"}>{r.observed}</Status>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </ChartCard>

      <ChartCard
        title="Noise on the feature maps"
        kind="recorded-local"
        file="noise-sweep.csv"
        rows={noise.map((n) => ({ sigma: Number(n.name.split("=")[1]), mean_validation_accuracy: n.value, detail: n.detail }))}
        evidence={{ statement: "Gaussian noise added to the cut activations before sending, swept over σ, round 3, four owners.", source: recorded.noise.source, claims: ["CL-14"] }}
        means={`Small noise costs little: σ = 0.15 moves activations by about 16% and accuracy from ${pct(Number(noise[0]?.value))} to ${pct(Number(noise.find((n) => n.name.endsWith("0.15"))?.value))}. Past σ = 0.5 accuracy falls fast. Noise makes reconstruction harder; it is not a formal privacy guarantee.`}
      >
        <LineChart
          series={[
            {
              key: "acc",
              label: "mean accuracy",
              color: "var(--site-a)",
              points: noise.map((n) => ({ x: Number(n.name.split("=")[1]), y: Number(n.value) })),
            },
          ]}
          xLabel="noise σ"
          yLabel="validation accuracy"
          yDomain={[0.4, 0.9]}
          xTicks={[0, 0.25, 0.5, 0.75, 1, 1.25]}
          yFormat={(y) => `${Math.round(y * 100)}%`}
          ariaLabel="Validation accuracy against noise level"
          height={240}
        />
      </ChartCard>

      <section className="limits">
        <div className="row">
          <h2>Limitations</h2>
          <Provenance kind="explanation" />
        </div>
        <Explain
          simple="This system reduces what is shared. It does not prove that nothing can be learned from what is shared."
          technical="Feature maps from a shallow Head can leak information about the image; published work shows partial reconstruction from such activations. There is no differential-privacy accounting, no secure aggregation, and the provider sees each owner's feature maps in the clear inside the TLS tunnel."
          verify="Measured: refusals of forbidden access, file isolation per site, and the accuracy cost of noise. Not measured: any reconstruction or membership-inference attack against the shared activations."
        />
      </section>
    </div>
  );
}
