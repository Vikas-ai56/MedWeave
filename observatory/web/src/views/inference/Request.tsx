import { useEffect, useState } from "react";

import { Explain, Provenance, Segmented, Status } from "../../components/ui";
import { recorded } from "../../records/recorded";
import { siteByCity } from "../../domain/sites";
import { ms } from "../../lib/format";
import { sampleUrl, useSamples } from "../../lib/samples";
import { useReducedMotion } from "../../state/prefs";

const inf = recorded.inference;
const st = inf.decomposition.stages_ms;
const REGIONS = ["mumbai", "singapore", "tokyo", "sydney"];
const title = (r: string) => r[0]!.toUpperCase() + r.slice(1);

export default function Request() {
  const samples = useSamples();
  const reduced = useReducedMotion();
  const [pick, setPick] = useState(3);
  const [region, setRegion] = useState("mumbai");
  const [stage, setStage] = useState(-1);
  const sample = samples?.images.find((s) => s.label === pick);
  const cell = inf.matrix.find((m) => m.from === "mumbai" && m.to === region);
  const remote = region !== "mumbai";
  const rpc = remote ? cell?.warm_p50_ms ?? st.rpc_ms.p50 : st.rpc_ms.p50;

  const stages = [
    { key: "head", label: "Head", where: "Mumbai", ms: st.head_ms.p50, note: "image → [1,32,14,14]" },
    { key: "pack", label: "Pack", where: "Mumbai", ms: st.pack_ms.p50, note: "tensor → protobuf, 25,198 bytes" },
    { key: "rpc", label: remote ? "Backbone call" : "Backbone call (same region)", where: title(region), ms: rpc, note: remote ? `mTLS gRPC to ${title(region)}, includes the WAN` : "mTLS gRPC inside Mumbai" },
    { key: "unpack", label: "Unpack", where: "Mumbai", ms: st.unpack_ms.p50, note: "protobuf → tensor" },
    { key: "tail", label: "Tail", where: "Mumbai", ms: st.tail_ms.p50, note: "→ nine class scores" },
  ];
  const total = stages.reduce((s, x) => s + x.ms, 0);

  useEffect(() => {
    if (stage < 0 || stage >= stages.length) return;
    const timer = setTimeout(() => setStage(stage + 1), reduced ? 0 : 700);
    return () => clearTimeout(timer);
  }, [stage, reduced, stages.length]);

  return (
    <div className="stage">
      <header className="stage-head">
        <div className="row">
          <span className="label">Inference › One request</span>
          <span className="chip">research prototype, not for clinical use</span>
        </div>
        <h1>A diagnosis request, stage by stage.</h1>
        <p className="lede">
          At inference time the split stays: the hospital runs the Head and Tail on its own image, and only the cut tensor travels to a Backbone node,
          which may be in another region. The timings below were measured on the AWS inference deployment.
        </p>
      </header>

      <div className="follow-picker" role="group" aria-label="Choose a tissue image">
        {samples?.images.map((s) => (
          <button key={s.index} type="button" aria-pressed={s.label === pick} onClick={() => setPick(s.label)} title={s.name}>
            <img src={sampleUrl(s)} alt="" width={40} height={40} />
            <span>{s.name}</span>
          </button>
        ))}
      </div>

      <div className="spread" style={{ flexWrap: "wrap", gap: 12 }}>
        <div className="row">
          <span className="label">Backbone node</span>
          <Segmented label="Backbone region" value={region} onChange={(r) => (setRegion(r), setStage(-1))} options={REGIONS.map((r) => ({ value: r, label: title(r) }))} />
        </div>
        <div className="row">
          <button type="button" className="btn" onClick={() => setStage(0)}>
            Replay the measured timing
          </button>
          <button type="button" className="btn primary" disabled title="The page connects to no cloud deployment, so no real prediction can be requested here">
            Send for a prediction
          </button>
        </div>
      </div>

      <div className="request">
        <div className="req-image">
          {sample && <img src={sampleUrl(sample)} alt={`PathMNIST test image ${sample.index}`} />}
          <span className="small muted">test image #{sample?.index}</span>
        </div>
        <ol className="req-stages">
          {stages.map((s, i) => (
            <li key={s.key} data-state={stage < 0 ? "idle" : i < stage ? "done" : i === stage ? "now" : "next"} data-remote={s.key === "rpc" && remote}>
              <span className="where small" style={{ color: siteByCity(s.where)?.color }}>
                {s.where}
              </span>
              <b>{s.label}</b>
              <span className="mono">{ms(s.ms, s.ms < 1 ? 3 : 1)}</span>
              <span className="small muted">{s.note}</span>
            </li>
          ))}
        </ol>
        <div className="req-result">
          <span className="label">Result</span>
          <Status tone="off">Prediction not available here</Status>
          <p className="small muted">
            This page is not connected to the cloud inference deployment, and it will not invent a prediction. The label below is the dataset's ground
            truth.
          </p>
          <span className="small">ground truth</span>
          <b>{sample?.name}</b>
        </div>
      </div>

      <div className="figures">
        <div className="figure">
          <span className="v">{ms(total, 1)}</span>
          <span className="k">end to end at the median, Backbone in {title(region)}</span>
        </div>
        <div className="figure">
          <span className="v">{ms(cell?.cold_ms, 0)}</span>
          <span className="k">first request on a new connection</span>
        </div>
        <div className="figure">
          <span className="v">50,394 B</span>
          <span className="k">on the wire per request, both ways</span>
        </div>
      </div>
      <div className="row">
        <Provenance kind="recorded-aws" detail={`${inf.source.report}, release ${inf.source.release}`} />
        <span className="small faint">Stage times: p50 of the decomposition run. Backbone call to another region: warm p50 from Mumbai in the region matrix.</span>
      </div>
      <Explain
        simple="Almost all of the time is the network. The model itself takes under half a millisecond."
        technical={`Head ${ms(st.head_ms.p50, 2)}, Tail ${ms(st.tail_ms.p50, 2)}, a local Backbone ${ms(st.local_backbone_ms.p50, 2)}. Inside one region the RPC adds about 2 ms; across regions it adds the round trip, ${ms(inf.matrix.find((m) => m.from === "mumbai" && m.to === "sydney")?.warm_p50_ms, 0)} to Sydney.`}
        verify={`The split pipeline matched the unsplit ONNX model on all ${inf.correctness.passed.toLocaleString()} test images: maximum absolute difference ${inf.correctness.max_abs_error}, label agreement ${inf.correctness.label_agreement * 100}%.`}
      />
    </div>
  );
}
