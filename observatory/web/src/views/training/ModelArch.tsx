import { useEffect, useRef, useState } from "react";

import { Explain, Provenance } from "../../components/ui";
import { useDemoProgress } from "../../demo/store";
import { CUT_BYTES_PER_IMAGE, INPUT, LAYERS, PART_INFO, PART_PARAMS, type Part } from "../../domain/model";
import { sampleUrl, useSamples } from "../../lib/samples";
import { useReducedMotion } from "../../state/prefs";
import type { ModelScene } from "../../scene/model/ModelScene";

const PARTS: Part[] = ["head", "backbone", "tail"];
const ALL = [INPUT, ...LAYERS];
const bytesOf = (out: [number, number, number], key: string) => (key === "input" ? 28 * 28 * 3 : out[0] * out[1] * out[2] * 4);

export default function ModelArch() {
  const host = useRef<HTMLDivElement>(null);
  const scene = useRef<ModelScene | null>(null);
  const samples = useSamples();
  const reduced = useReducedMotion();
  const demo = useDemoProgress("model");
  const [hovered, setHovered] = useState<string | null>(null);
  const [pinned, setPinned] = useState<string | null>(null);
  const [explode, setExplode] = useState(0.6);
  const [mode, setMode] = useState<"loading" | "webgl" | "none">("loading");
  const image = samples?.images.find((s) => s.label === 8);

  const demoPart: Part | null = demo == null ? null : demo < 0.33 ? "head" : demo < 0.66 ? "backbone" : "tail";
  const focus = hovered ?? pinned ?? demoPart;
  const amount = demo == null ? explode : Math.min(1, 0.15 + demo * 1.6);

  useEffect(() => {
    if (!image) return;
    let alive = true;
    let instance: ModelScene | null = null;
    import("../../scene/model/ModelScene").then(({ ModelScene }) => {
      if (!alive || !host.current) return;
      try {
        instance = new ModelScene(host.current, { onHover: setHovered }, sampleUrl(image));
        scene.current = instance;
        setMode("webgl");
      } catch {
        setMode("none");
      }
    });
    return () => {
      alive = false;
      instance?.dispose();
      scene.current = null;
    };
  }, [image]);

  useEffect(() => scene.current?.setExplode(amount), [amount, mode]);
  useEffect(() => scene.current?.setHighlight(pinned ?? demoPart), [pinned, demoPart, mode]);
  useEffect(() => scene.current?.setReducedMotion(reduced), [reduced, mode]);

  const layer = ALL.find((l) => l.key === focus);
  const part = (layer?.part ?? (PARTS.includes(focus as Part) ? focus : null)) as Part | null;

  return (
    <div className="stage">
      <header className="stage-head">
        <div className="row">
          <span className="label">Training › Split model</span>
          <Provenance kind="explanation" detail="Shapes and parameter counts from split_learning/path_cnn.py; box sizes are relative" />
        </div>
        <h1>One model, cut in three places it can run.</h1>
        <p className="lede">
          PathCNN-v1 is small: 94,857 parameters. The Head and Tail stay with the hospital that owns the images. The Backbone in the middle holds 98% of
          the parameters and is the only part that is shared.
        </p>
      </header>

      <div className="model-wrap">
        <div className="model-canvas" ref={host} aria-label="Three-dimensional view of the model's layers, split into Head, Backbone and Tail" role="img">
          {mode === "none" && <p className="small muted" style={{ padding: 24 }}>3D is not available in this browser. The table lists every layer.</p>}
          <div className="model-caption">
            <span>
              <i style={{ background: "var(--site-a)" }} /> stays at the owner
            </span>
            <span>
              <i style={{ background: "var(--site-b)" }} /> runs at the provider
            </span>
            <span className="faint">drag to turn</span>
          </div>
          {layer && (
            <div className="model-tip">
              <b>{layer.name}</b>
              <span className="small muted">{layer.op}</span>
              <span className="mono small">
                out [{layer.out.join(", ")}] · {layer.params.toLocaleString()} params
              </span>
            </div>
          )}
        </div>
        <div className="stack" style={{ gap: 16 }}>
          <label className="stack" style={{ gap: 6 }}>
            <span className="label">Pull the parts apart</span>
            <input type="range" min={0} max={1} step={0.01} value={amount} disabled={demo != null} onChange={(e) => setExplode(Number(e.target.value))} />
          </label>
          {PARTS.map((p) => (
            <button
              key={p}
              type="button"
              className={`part-card${part === p ? " on" : ""}`}
              aria-pressed={pinned === p}
              onClick={() => setPinned(pinned === p ? null : p)}
              onMouseEnter={() => scene.current?.setHighlight(p)}
              onMouseLeave={() => scene.current?.setHighlight(pinned ?? demoPart)}
            >
              <span className="spread">
                <b>{PART_INFO[p].title}</b>
                <span className="mono small">{PART_PARAMS[p].toLocaleString()} params</span>
              </span>
              <span className="small muted">{PART_INFO[p].where}</span>
              <span className="small">{PART_INFO[p].text}</span>
            </button>
          ))}
        </div>
      </div>

      <table className="table">
        <thead>
          <tr>
            <th>part</th>
            <th>layer</th>
            <th>operation</th>
            <th>output per image</th>
            <th className="n">parameters</th>
            <th className="n">bytes out (float32)</th>
          </tr>
        </thead>
        <tbody>
          {ALL.map((l) => (
            <tr
              key={l.key}
              className={focus === l.key || focus === l.part ? "on" : ""}
              onMouseEnter={() => scene.current?.setHighlight(l.key)}
              onMouseLeave={() => scene.current?.setHighlight(pinned ?? demoPart)}
            >
              <td className="muted">{l.key === "input" ? "data" : PART_INFO[l.part].title}</td>
              <td>{l.name}</td>
              <td className="small">{l.op}</td>
              <td className="mono">[{l.out.join(", ")}]</td>
              <td className="n mono">{l.params ? l.params.toLocaleString() : "—"}</td>
              <td className="n mono">{bytesOf(l.out, l.key).toLocaleString()}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <Explain
        simple="The cut sits after the first stage. Whatever crosses it is 32 feature maps of 14×14, not the image."
        technical={`A cut that early keeps the hospital's part tiny (960 parameters) so it runs anywhere, and leaves the expensive layers to the provider. The price is bandwidth: ${CUT_BYTES_PER_IMAGE.toLocaleString()} bytes per image cross the cut, ten times the 2,352-byte image.`}
        verify="Parameter counts add up to the Backbone's 92,736 recorded for the v1 preset, and the cut size to the 6,422,528 tensor bytes per 64-image batch measured on the wire (four messages)."
      />
    </div>
  );
}
