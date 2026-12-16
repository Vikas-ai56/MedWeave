import { useState } from "react";

import { short, useFetch } from "../api.jsx";
import { Screen, Stat } from "../components/Frame.jsx";

const DIRECTION = {
  forward: { received: ["Forward request", "A → B", "noisy activations from A's Head"], sent: ["Forward reply", "B → A", "features from the Backbone"] },
  backward: { received: ["Backward request", "A → B", "error signal for the Backbone"], sent: ["Backward reply", "B → A", "error signal for A's Head"] },
};

function Wire({ data }) {
  const [batch, setBatch] = useState(Math.min(2, data.batches - 1));
  const [kind, setKind] = useState("forward");
  const [side, setSide] = useState("received");
  const record = data.wire.find((w) => w.operation === kind && w.sequence === batch);
  const tensor = record?.[side];
  const [operation, route, what] = DIRECTION[kind][side];
  return (
    <>
      <div className="spread" style={{ marginBottom: 14, flexWrap: "wrap" }}>
        <span className="label" style={{ margin: 0 }}>What actually crossed the wire · metadata only</span>
        <div className="row" style={{ flexWrap: "wrap" }}>
          <div className="seg">
            {Array.from({ length: data.batches }, (_, i) => (
              <button key={i} className={i === batch ? "on" : ""} onClick={() => setBatch(i)}>batch {i}</button>
            ))}
          </div>
          <div className="seg">
            {["forward", "backward"].map((k) => (
              <button key={k} className={k === kind ? "on" : ""} onClick={() => setKind(k)}>{k}</button>
            ))}
          </div>
          <div className="seg">
            <button className={side === "received" ? "on" : ""} onClick={() => setSide("received")}>request</button>
            <button className={side === "sent" ? "on" : ""} onClick={() => setSide("sent")}>reply</button>
          </div>
        </div>
      </div>
      {tensor && (
        <div className="meta">
          <div><div className="k">operation</div><div className="v">{operation}</div></div>
          <div><div className="k">from → to</div><div className="v">{route}</div></div>
          <div><div className="k">task / attempt</div><div className="v">{data.task} / {data.attempt}</div></div>
          <div><div className="k">batch</div><div className="v">{batch}</div></div>
          <div><div className="k">shape</div><div className="v">[{tensor.shape.join(",")}]</div></div>
          <div><div className="k">type · size</div><div className="v">{tensor.dtype.toUpperCase()} · {(tensor.bytes / 1024).toFixed(0)} KiB</div></div>
          <div><div className="k">sha-256</div><div className="v" title={tensor.sha256}>{short(tensor.sha256)}</div></div>
          <div><div className="k">identity</div><div className="v teal">mTLS · {route.startsWith("A") ? "inst-1" : "inst-2"}</div></div>
        </div>
      )}
      <p className="muted" style={{ fontSize: 14, margin: "16px 0 0", lineHeight: 1.55 }}>
        This message carries {what}. Across all {data.batches * 4} messages of the turn, the shapes were{" "}
        {data.shapes_seen.map((s) => `[${s.join(",")}]`).join(" and ")}; none had the shape of the images, [{data.image_shape.join(",")}],
        and no message carries labels at all.
      </p>
    </>
  );
}

export default function Batch({ index, go }) {
  const { data, error, reload } = useFetch("/api/batch");
  return (
    <Screen
      index={index}
      go={go}
      title="Images stay home. Only noisy numbers travel."
      watch="the middle column. Nothing raw ever crosses it."
      next="Next: train together"
      stats={
        <>
          <Stat n="3" label="model parts" />
          <Stat n={data ? data.noise_std : "0.15"} label="noise σ added before sending" />
          <Stat n={data ? data.images_sent : "…"} label="images sent" tone={data && data.images_sent === 0 ? "teal" : ""} />
        </>
      }
      panel={
        <div className="panel">
          <div className="lanes">
            <div className="hd teal">Hospital A · stays here</div>
            <div className="hd blue" style={{ textAlign: "center" }}>Network</div>
            <div className="hd muted">Hospital B · computes</div>

            <div className="card"><div className="tag muted">1 · start</div><div style={{ marginTop: 6 }}>Images → <b>Head</b> → + noise</div></div>
            <div className="wire">activations<div className="arrow">→</div></div>
            <div className="card"><div className="tag muted">2 · middle</div><div style={{ marginTop: 6 }}>Runs the shared <b>Backbone</b></div></div>

            <div className="card"><div className="tag muted">3 · finish</div><div style={{ marginTop: 6 }}><b>Tail</b> + labels → loss</div></div>
            <div className="wire"><div className="arrow">←</div>features</div>
            <div className="card"><div className="tag muted">back to A</div><div style={{ marginTop: 6 }}>Sends its output</div></div>
          </div>
          <p style={{ fontSize: 16, lineHeight: 1.6, color: "var(--soft)", margin: "20px 0 0" }}>
            Then the error signal goes back the same way, in reverse. B updates the Backbone, which is shared by everyone.
            A updates its own Head and Tail, which never leave A.
          </p>
          <div className="hr" />
          {data ? (
            <Wire data={data} />
          ) : error ? (
            <div className="error">
              {error} <button className="btn small" onClick={reload}>Try again</button>
            </div>
          ) : (
            <div className="row muted"><span className="spinner" /> Running one real turn between A and B over mutual TLS (a few seconds)…</div>
          )}
        </div>
      }
      source={
        <>
          The picture is a teaching drawing. The strip under it is not: it comes from a real {data?.batches ?? 5}-batch turn just
          run between A and B through the production split-step client and server over mutual TLS
          {data ? ` on ${data.data}` : ""}. B recorded the shape, type and SHA-256 of what it received and sent; no image,
          label or tensor value reaches this page.
        </>
      }
    >
      <p>
        The model is cut into three parts. Hospital A runs the first part on its own images, adds a little random noise, and
        sends the result to Hospital B.
      </p>
      <p>
        B runs the middle part and sends its output back. A finishes with the last part and its own labels. The pictures and
        the diagnoses never leave A.
      </p>
    </Screen>
  );
}
