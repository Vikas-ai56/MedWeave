import { useEffect } from "react";

import { stepSeconds, stepsFor } from "../demo/script";
import { jump, nextStep, prevStep, setSpeed, stopDemo, togglePlay, useDemo } from "../demo/store";
import { Provenance } from "../components/ui";

export function DemoDock() {
  const demo = useDemo();
  const steps = stepsFor(demo.mode);
  const step = steps[demo.index];

  useEffect(() => {
    if (!demo.active) return;
    const key = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement;
      if (target.closest("input, textarea, select, [role=dialog]")) return;
      if (e.key === " ") {
        e.preventDefault();
        togglePlay();
      } else if (e.key === "ArrowRight") nextStep();
      else if (e.key === "ArrowLeft") prevStep();
      else if (e.key === "Escape") stopDemo();
    };
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  }, [demo.active]);

  if (!demo.active || !step) return null;
  const progress = Math.min(1, demo.elapsed / stepSeconds(step, demo.mode));
  const done = demo.index === steps.length - 1 && progress >= 1;

  return (
    <aside className="dock" aria-label="Guided demo">
      <ol className="dock-steps">
        {steps.map((s, i) => (
          <li key={s.id} data-state={i < demo.index ? "done" : i === demo.index ? "now" : "next"}>
            <button type="button" onClick={() => jump(i)} title={s.title} aria-current={i === demo.index ? "step" : undefined}>
              <span className="n">{i + 1}</span>
              <span className="t">{s.title}</span>
            </button>
            {i === demo.index && <span className="fill" style={{ transform: `scaleX(${progress})` }} aria-hidden />}
          </li>
        ))}
      </ol>
      <div className="dock-body">
        <div className="dock-say">
          <div className="row" style={{ gap: 10 }}>
            <span className="label">
              Step {demo.index + 1} of {steps.length}
            </span>
            <Provenance kind={step.kind} detail="Guided demo replays recorded evidence; it starts nothing" />
          </div>
          <p className="say" key={step.id}>
            {step.say}
          </p>
          {demo.mode === "full" && <p className="small muted detail">{step.detail}</p>}
        </div>
        <div className="dock-controls">
          <button type="button" className="btn icon" onClick={prevStep} disabled={demo.index === 0} aria-label="Previous step">
            <svg width="12" height="12" viewBox="0 0 12 12" aria-hidden>
              <path d="M8 2L4 6l4 4" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
          </button>
          <button type="button" className="btn primary play" onClick={togglePlay} aria-label={demo.playing ? "Pause" : done ? "Replay" : "Play"}>
            {demo.playing ? (
              <svg width="12" height="12" viewBox="0 0 12 12" aria-hidden>
                <path d="M3 2v8M9 2v8" stroke="currentColor" strokeWidth="2" strokeLinecap="round" />
              </svg>
            ) : (
              <svg width="12" height="12" viewBox="0 0 12 12" aria-hidden>
                <path d="M3 1.5l7 4.5-7 4.5z" fill="currentColor" />
              </svg>
            )}
            {demo.playing ? "Pause" : done ? "Replay" : "Play"}
          </button>
          <button type="button" className="btn icon" onClick={nextStep} disabled={demo.index === steps.length - 1} aria-label="Next step">
            <svg width="12" height="12" viewBox="0 0 12 12" aria-hidden>
              <path d="M4 2l4 4-4 4" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
          </button>
          <div className="seg" role="group" aria-label="Speed">
            {([1, 1.5, 2] as const).map((s) => (
              <button key={s} type="button" aria-pressed={demo.speed === s} onClick={() => setSpeed(s)}>
                {s}×
              </button>
            ))}
          </div>
          <button type="button" className="btn ghost small" onClick={stopDemo}>
            Exit <span className="kbd">Esc</span>
          </button>
        </div>
      </div>
    </aside>
  );
}
