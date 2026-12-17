import { useEffect, useState } from "react";

import { useFetch } from "../../api/lab";
import type { BatchResult } from "../../api/types";
import { Explain, ErrorLine, Provenance, Segmented } from "../../components/ui";
import { useDemoProgress } from "../../demo/store";
import { CUT_BYTES_PER_IMAGE, IMAGE_BYTES, TRAINING_BATCH } from "../../domain/model";
import { bytes, short } from "../../lib/format";
import { sampleUrl, useSamples } from "../../lib/samples";
import { useReducedMotion } from "../../state/prefs";

type Where = "image" | "head" | "cutOut" | "backbone" | "cutBack" | "tail";

interface Stage {
  title: string;
  simple: string;
  technical: string;
  packet: Where;
  /** Where the moving tensor sits on the board, in percent of its width and height. */
  pos: [number, number];
  /** What the moving tensor is at this stage. */
  carries: string;
  shape: string;
  crossing?: "right" | "left";
  active: ("image" | "head" | "backbone" | "tail" | "label")[];
}

const STAGES: Stage[] = [
  {
    title: "Load the image",
    simple: "Mumbai reads one tissue image and its label from its own disk.",
    technical: "A 28×28 RGB patch, 2,352 bytes as uint8, normalised to float. The label is an integer 0–8 and is read by the Tail only.",
    pos: [20, 44],
    packet: "image",
    carries: "image",
    shape: "[3, 28, 28]",
    active: ["image", "label"],
  },
  {
    title: "Head forward",
    simple: "The Head turns the image into 32 small feature maps. This happens in Mumbai.",
    technical: "Conv 3→32, GroupNorm, ReLU, MaxPool. The output is float32 [32,14,14]: 25,088 bytes per image.",
    pos: [47, 26],
    packet: "head",
    carries: "feature maps",
    shape: "[32, 14, 14]",
    active: ["head"],
  },
  {
    title: "Cross the boundary",
    simple: "Only the feature maps leave Mumbai, over an encrypted connection that both sides authenticate.",
    technical: "Optional Gaussian noise is added first. The batch of 64 is sent to the provider by gRPC over mutual TLS: about 1.6 MB.",
    pos: [58, 26],
    packet: "cutOut",
    carries: "feature maps",
    shape: "[64, 32, 14, 14]",
    crossing: "right",
    active: ["head"],
  },
  {
    title: "Backbone forward",
    simple: "Singapore runs the shared Backbone on those feature maps. It never sees the image or the label.",
    technical: "Stage 2 (Conv 32→64, pool to 7×7) then stage 3 (Conv 64→128). Output float32 [128,7,7], again 25,088 bytes per image.",
    pos: [81, 62],
    packet: "backbone",
    carries: "features",
    shape: "[128, 7, 7]",
    active: ["backbone"],
  },
  {
    title: "Return the features",
    simple: "Singapore sends the Backbone's output back to Mumbai.",
    technical: "The forward reply. Same size as the request: the training cut and the Backbone output both hold 6,272 floats per image.",
    pos: [58, 74],
    packet: "cutBack",
    carries: "features",
    shape: "[64, 128, 7, 7]",
    crossing: "left",
    active: ["backbone"],
  },
  {
    title: "Tail and loss",
    simple: "Mumbai's Tail turns the features into nine class scores and compares them with the label it kept.",
    technical: "Average pool, Linear 128→9, cross-entropy against the local label. The loss is computed where the label lives.",
    pos: [47, 74],
    packet: "tail",
    carries: "9 class scores",
    shape: "[9]",
    active: ["tail", "label"],
  },
  {
    title: "Gradient to the provider",
    simple: "Mumbai works out how the Backbone's output should change, and sends only that correction.",
    technical: "Backward through the Tail gives ∂loss/∂features, float32 [128,7,7]. It travels as the backward request.",
    pos: [58, 74],
    packet: "cutOut",
    carries: "gradient",
    shape: "[64, 128, 7, 7]",
    crossing: "right",
    active: ["tail"],
  },
  {
    title: "Backbone backward",
    simple: "Singapore updates its copy of the Backbone and returns the correction for Mumbai's Head.",
    technical: "Backward through stages 3 and 2, an optimiser step on the Backbone, then ∂loss/∂cut, float32 [32,14,14], as the backward reply.",
    pos: [58, 26],
    packet: "cutBack",
    carries: "gradient",
    shape: "[64, 32, 14, 14]",
    crossing: "left",
    active: ["backbone"],
  },
  {
    title: "Local update",
    simple: "Mumbai updates its own Head and Tail. The image never moved, and neither did the label.",
    technical: "Backward through the Head and an optimiser step on Head and Tail. Their weights stay private to Mumbai; only the Backbone is published.",
    pos: [47, 26],
    packet: "head",
    carries: "gradient",
    shape: "[32, 14, 14]",
    active: ["head", "tail", "image"],
  },
];

function Tensor({ shape, kind }: { shape: string; kind: string }) {
  const grad = kind === "gradient";
  return (
    <div className={`tensor${grad ? " grad" : ""}`} aria-hidden>
      {Array.from({ length: 5 }, (_, i) => (
        <i key={i} style={{ transform: `translate(${i * 4}px, ${-i * 4}px)` }} />
      ))}
      <span className="mono">{shape}</span>
    </div>
  );
}

function RealTurn() {
  const [run, setRun] = useState(false);
  const { data, error, loading, reload } = useFetch<BatchResult>(run ? "/api/batch" : null);
  const [seq, setSeq] = useState(0);
  if (!run) {
    return (
      <div className="realturn">
        <div className="stack" style={{ gap: 6 }}>
          <span className="label">Check it on a real turn</span>
          <p className="small muted" style={{ maxWidth: "64ch" }}>
            Runs one short split-step turn between two local processes over mutual TLS and records the shape, type and SHA-256 of every message.
            No tensor value, image or label reaches this page. Takes a few seconds on this machine.
          </p>
        </div>
        <button type="button" className="btn" onClick={() => setRun(true)}>
          Run one real turn
        </button>
      </div>
    );
  }
  if (loading || (!data && !error))
    return (
      <div className="realturn">
        <span className="row muted">
          <span className="spinner" /> Running a real turn between two local processes
        </span>
      </div>
    );
  if (error || !data)
    return (
      <div className="realturn">
        <ErrorLine>
          {error} This needs the Observatory backend: <code>python -m observatory</code>.
        </ErrorLine>
        <button type="button" className="btn small" onClick={reload}>
          Try again
        </button>
      </div>
    );
  const rows = data.wire.filter((w) => w.sequence === seq);
  return (
    <div className="stack" style={{ gap: 12 }}>
      <div className="spread">
        <div className="row">
          <span className="label">What crossed the wire, batch {seq}</span>
          <Provenance kind="live-local" detail={data.data} />
        </div>
        <Segmented
          label="Batch"
          value={seq}
          onChange={setSeq}
          options={Array.from({ length: data.batches }, (_, i) => ({ value: i, label: String(i) }))}
        />
      </div>
      <table className="table">
        <thead>
          <tr>
            <th>message</th>
            <th>direction</th>
            <th>shape</th>
            <th>type</th>
            <th className="n">bytes</th>
            <th>sha-256</th>
          </tr>
        </thead>
        <tbody>
          {rows.flatMap((w) => [
            { name: `${w.operation} request`, dir: "owner → provider", t: w.received },
            { name: `${w.operation} reply`, dir: "provider → owner", t: w.sent },
          ]).map((r) => (
            <tr key={r.name}>
              <td>{r.name}</td>
              <td className="muted">{r.dir}</td>
              <td className="mono">[{r.t.shape.join(", ")}]</td>
              <td className="mono">{r.t.dtype}</td>
              <td className="n mono">{r.t.bytes.toLocaleString()}</td>
              <td className="mono" title={r.t.sha256}>
                {short(r.t.sha256, 8)}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="small muted">
        Across {data.batches * 4} messages the shapes were {data.shapes_seen.map((s) => `[${s.join(",")}]`).join(" and ")}. None had the image shape [
        {data.image_shape.join(",")}], {data.images_sent} images were sent, and no message has a field for labels. Noise σ = {data.noise_std}.
      </p>
    </div>
  );
}

export default function FollowImage() {
  const samples = useSamples();
  const [pick, setPick] = useState(8);
  const [manual, setManual] = useState(0);
  const [playing, setPlaying] = useState(false);
  const reduced = useReducedMotion();
  const demo = useDemoProgress("image");
  const index = demo == null ? manual : Math.min(STAGES.length - 1, Math.floor(demo * STAGES.length));
  const stage = STAGES[index]!;
  const sample = samples?.images.find((s) => s.label === pick) ?? samples?.images[0];

  useEffect(() => {
    if (!playing) return;
    const timer = setInterval(() => setManual((i) => (i + 1 >= STAGES.length ? (setPlaying(false), i) : i + 1)), reduced ? 2600 : 2200);
    return () => clearInterval(timer);
  }, [playing, reduced]);

  return (
    <div className="stage">
      <header className="stage-head">
        <div className="row">
          <span className="label">Training › Follow one image</span>
          <Provenance kind="explanation" detail="Shapes and sizes are the model's real ones; the drawing is a teaching picture" />
        </div>
        <h1>The image stays in Mumbai. Only numbers about it travel.</h1>
        <p className="lede">
          Nine steps of one training batch, from Mumbai's disk to Singapore's Backbone and back. Pick an image, then step through or press play.
        </p>
      </header>

      <div className="follow">
        <div className="follow-picker" role="group" aria-label="Choose a tissue image">
          {samples?.images.map((s) => (
            <button key={s.index} type="button" aria-pressed={s.label === pick} onClick={() => setPick(s.label)} title={s.name}>
              <img src={sampleUrl(s)} alt="" width={40} height={40} />
              <span>{s.name}</span>
            </button>
          ))}
        </div>

        <div className={`follow-board at-${stage.packet}`} data-stage={index + 1}>
          <section className="room owner" aria-label="Mumbai, the owner">
            <header>
              <span className="who">
                <i style={{ background: "var(--site-a)" }} /> Mumbai · owner
              </span>
              <span className="faint small">keeps images, labels, Head, Tail</span>
            </header>
            <div className={`img-card${stage.active.includes("image") ? " on" : ""}`}>
              {sample && <img src={sampleUrl(sample)} alt={`PathMNIST test image ${sample.index}, ${sample.name}`} />}
              <div className="small">
                <b>image</b>
                <span className="mono faint">[3,28,28] · {bytes(IMAGE_BYTES)}</span>
                <span className="lock">never leaves</span>
              </div>
            </div>
            <div className={`block head${stage.active.includes("head") ? " on" : ""}`}>
              <b>Head</b>
              <span className="mono small">Conv 3→32 · 960 params</span>
            </div>
            <div className={`block tail${stage.active.includes("tail") ? " on" : ""}`}>
              <b>Tail</b>
              <span className="mono small">Pool · Linear 128→9 · 1,161 params</span>
            </div>
            <div className={`label-chip${stage.active.includes("label") ? " on" : ""}`}>
              <span className="faint small">label</span>
              <b>{sample?.name ?? "…"}</b>
              <span className="lock">never leaves</span>
            </div>
          </section>

          <div className="boundary" aria-hidden>
            <span>network · mutual TLS</span>
          </div>

          <section className="room provider" aria-label="Singapore, the provider">
            <header>
              <span className="who">
                <i style={{ background: "var(--site-b)" }} /> Singapore · provider
              </span>
              <span className="faint small">sees feature maps only</span>
            </header>
            <div className={`block backbone${stage.active.includes("backbone") ? " on" : ""}`}>
              <b>Backbone</b>
              <span className="mono small">Stage 2 · Conv 32→64 · 18,624</span>
              <span className="mono small">Stage 3 · Conv 64→128 · 74,112</span>
            </div>
            <p className="small faint">No image, no label, no Head or Tail weights.</p>
          </section>

          <div className={`packet ${stage.carries === "gradient" ? "grad" : ""}${stage.carries === "image" ? " rest" : ""}`} style={{ left: `${stage.pos[0]}%`, top: `${stage.pos[1]}%` }}>
            <Tensor shape={stage.shape} kind={stage.carries} />
            <span className="small">{stage.carries}</span>
          </div>
        </div>

        <div className="follow-controls">
          <button type="button" className="btn icon" aria-label="Previous step" disabled={index === 0 || demo != null} onClick={() => setManual(index - 1)}>
            ‹
          </button>
          <button
            type="button"
            className="btn"
            disabled={demo != null}
            onClick={() => {
              if (index === STAGES.length - 1) setManual(0);
              setPlaying(!playing);
            }}
          >
            {playing ? "Pause" : "Play"}
          </button>
          <button
            type="button"
            className="btn icon"
            aria-label="Next step"
            disabled={index === STAGES.length - 1 || demo != null}
            onClick={() => setManual(index + 1)}
          >
            ›
          </button>
          <input
            type="range"
            min={1}
            max={STAGES.length}
            value={index + 1}
            disabled={demo != null}
            onChange={(e) => {
              setPlaying(false);
              setManual(Number(e.target.value) - 1);
            }}
            aria-label="Step"
            aria-valuetext={`Step ${index + 1}: ${stage.title}`}
          />
          <ol className="ticks" aria-hidden>
            {STAGES.map((s, i) => (
              <li key={s.title} data-on={i <= index}>
                {i + 1}
              </li>
            ))}
          </ol>
        </div>

        <div className="two">
          <div className="stack" style={{ gap: 10 }} aria-live="polite">
            <span className="label">
              Step {index + 1} of 9 · {stage.title}
            </span>
            <Explain
              simple={stage.simple}
              technical={stage.technical}
              verify={
                <>
                  Per image the cut carries {bytes(CUT_BYTES_PER_IMAGE)} each way, ten times the {bytes(IMAGE_BYTES)} image, so the saving is privacy, not
                  bandwidth. A batch of {TRAINING_BATCH} moves {bytes(CUT_BYTES_PER_IMAGE * TRAINING_BATCH)} per message, four messages per batch. The AWS run
                  measured 6,422,858 application bytes per batch.
                </>
              }
            />
          </div>
          <dl className="kv">
            <dt>moving now</dt>
            <dd>{stage.carries}</dd>
            <dt>shape</dt>
            <dd className="mono">{stage.shape}</dd>
            <dt>where</dt>
            <dd>{stage.crossing ? (stage.crossing === "right" ? "Mumbai → Singapore" : "Singapore → Mumbai") : stage.active.includes("backbone") ? "Singapore" : "Mumbai"}</dd>
            <dt>image location</dt>
            <dd className="ok">Mumbai, unchanged</dd>
          </dl>
        </div>
      </div>

      <RealTurn />
    </div>
  );
}
