import { useMemo, useRef, useState } from "react";

import { useLabEvents, useLabState } from "../api/lab";
import { Figure, Provenance, Segmented } from "../components/ui";
import { SiteInspector } from "../components/site/SiteInspector";
import { recorded } from "../records/recorded";
import { useDemoProgress } from "../demo/store";
import { cityOf, HOSPITALS } from "../domain/sites";
import { meanAccuracy, roundFlows, roundView, TRAIN_ROUNDS } from "../domain/rounds";
import { openEvidence } from "../state/evidence";
import { useSelected } from "../state/selection";
import { pct, sec } from "../lib/format";
import { Globe, type GlobeHandle } from "../scene/globe/Globe";
import { FlatMap } from "../scene/globe/FlatMap";

type Phase = "train" | "publish";

export default function Overview() {
  const demo = useDemoProgress("map");
  const [manualRound, setRound] = useState(1);
  const [manualPhase, setPhase] = useState<Phase>("train");
  const [flat, setFlat] = useState(false);
  const globe = useRef<GlobeHandle>(null);
  const selected = useSelected();
  const lab = useLabState();
  const events = useLabEvents();

  const round = demo == null ? manualRound : Math.min(TRAIN_ROUNDS.length, 1 + Math.floor(demo * TRAIN_ROUNDS.length));
  const phase: Phase = demo == null ? manualPhase : (demo * TRAIN_ROUNDS.length) % 1 > 0.72 ? "publish" : "train";

  const view = useMemo(() => roundView("g3-train", round), [round]);
  const flows = useMemo(() => roundFlows(view, phase), [view, phase]);
  const captions = useMemo(
    () =>
      Object.fromEntries(
        view.placements.map((p) => [p.owner, phase === "publish" ? `receives v${view.version}` : `Backbone runs in ${cityOf(p.provider)}`]),
      ),
    [view, phase],
  );
  const accuracy = meanAccuracy(view);
  const latest = events[events.length - 1];
  const live = lab && (lab.phase === "ready" || lab.phase === "busy");
  const latestText = latest && (latest.who === "lab" ? latest.text : `${latest.who}: ${latest.text}`);
  const labLine = live
    ? (latestText ?? "running, nothing recorded yet")
    : lab
      ? "off · start it under Resilience › Cluster"
      : "backend unreachable";

  return (
    <div className="overview">
      <div className="overview-map night">
        {flat ? (
          <FlatMap flows={flows} captions={captions} ariaLabel="Map of the four hospitals and the witness" />
        ) : (
          <Globe ref={globe} flows={flows} captions={captions} ariaLabel={`Globe: round ${round} of the recorded AWS run, ${phase === "train" ? "training traffic" : "version publication"}`} />
        )}
        <div className="map-tools">
          <button type="button" className="btn small" onClick={() => setFlat(!flat)}>
            {flat ? "Globe" : "Flat map"}
          </button>
          {!flat && (
            <button type="button" className="btn small" onClick={() => globe.current?.resetView()}>
              Reset view
            </button>
          )}
        </div>
        <div className="map-legend" aria-label="Line legend">
          <span>
            <i className="l forward" /> feature maps to the Backbone
          </span>
          <span>
            <i className="l backward" /> gradients back
          </span>
          <span>
            <i className="l control dashed" /> coordination
          </span>
          <span>
            <i className="l artifact" /> published version
          </span>
        </div>
      </div>

      <div className="overview-copy">
        <div className="stack" style={{ gap: 14 }}>
          <span className="label">Split learning across four AWS regions</span>
          <h1>Four hospitals train one model. Their images stay home.</h1>
          <p className="lede">
            Each hospital keeps its tissue images and the first and last layers of the model. Only the middle of the model is shared, and it runs on
            another hospital's machine. A five-voter control store decides who coordinates, so no site is a permanent server.
          </p>
        </div>

        <div className="stack" style={{ gap: 10 }}>
          <div className="spread">
            <span className="label">Recorded run g3-1216</span>
            <Provenance kind="recorded-aws" detail={`${recorded.g3.source.path} · ${recorded.g3.source.date}`} />
          </div>
          <Segmented
            label="Round"
            value={round}
            onChange={setRound}
            options={TRAIN_ROUNDS.map((r) => ({ value: r, label: `Round ${r}` }))}
          />
          <Segmented
            label="What travels"
            value={phase}
            onChange={setPhase}
            options={[
              { value: "train", label: "Training traffic" },
              { value: "publish", label: "Publication" },
            ]}
          />
        </div>

        <div className="figures">
          <Figure
            value={sec(view.summary.overlap_lower_bound_s)}
            label="all four training at once, at least"
            onInspect={() =>
              openEvidence({
                title: `Overlap in round ${round}`,
                kind: "recorded-aws",
                statement: `In round ${round} all four hospitals were training at the same time for at least ${sec(view.summary.overlap_lower_bound_s)}. The bound already subtracts the worst clock calibration error of ${view.summary.max_calibration_bound_ms.toFixed(1)} ms.`,
                source: recorded.g3.source,
                claims: ["CL-02"],
                rows: view.intervals.map((i) => ({ ...i })),
              })
            }
          />
          <Figure
            value={pct(accuracy)}
            label={`mean test accuracy after v${view.version}`}
            onInspect={() =>
              openEvidence({
                title: `Accuracy after round ${round}`,
                kind: "recorded-aws",
                statement: `Each hospital evaluated Backbone v${view.version} with its own Head and Tail on its own test split.`,
                source: recorded.g3.source,
                claims: ["CL-03"],
                rows: view.accuracy.map((a) => ({ ...a })),
              })
            }
          />
          <Figure
            value={`$${recorded.g3.source.cost_usd_estimate.toFixed(2)}`}
            label="estimated cost of the whole run"
            onInspect={() =>
              openEvidence({
                title: "Cost of the recorded run",
                kind: "recorded-aws",
                statement: recorded.g3.source.cost_note,
                source: recorded.g3.source,
              })
            }
          />
        </div>

        {selected ? (
          <SiteInspector id={selected} view={view} />
        ) : (
          <p className="small faint">Select a city on the globe, or its name, to see what that site did in this round.</p>
        )}
      </div>

      <footer className="strip" aria-label="Status">
        <div>
          <span className="k">run</span>
          <span className="v mono">g3-train</span>
        </div>
        <div>
          <span className="k">round</span>
          <span className="v mono">
            {round} / {TRAIN_ROUNDS.length}
          </span>
        </div>
        <div>
          <span className="k">Backbone</span>
          <span className="v mono">{phase === "publish" ? `v${view.version} published` : `v${view.version - 1} → v${view.version}`}</span>
        </div>
        <div>
          <span className="k">participants</span>
          <span className="v">{HOSPITALS.length} hospitals · 1 witness</span>
        </div>
        <div className="latest">
          <span className="k">{live ? "local lab, latest" : "local lab"}</span>
          <span className="v">{labLine}</span>
        </div>
      </footer>
    </div>
  );
}
