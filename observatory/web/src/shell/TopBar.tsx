import { useEffect, useRef, useState } from "react";

import { cloudStatus, useCloud } from "../api/cloud";
import { useLabConnection, useLabState } from "../api/lab";
import { startDemo, useDemo } from "../demo/store";
import { totalSeconds } from "../demo/script";
import { recorded } from "../records/recorded";
import { AREAS, href, type Route } from "../state/route";
import { prefsStore, usePrefs, type Layer } from "../state/prefs";

function Mark() {
  return (
    <svg width="22" height="22" viewBox="0 0 32 32" aria-hidden>
      <path d="M4 10c8 0 8 12 16 12s8-12 8-12" fill="none" stroke="var(--site-a)" strokeWidth="2.4" strokeLinecap="round" />
      <path d="M4 22c8 0 8-12 16-12s8 12 8 12" fill="none" stroke="var(--site-b)" strokeWidth="2.4" strokeLinecap="round" />
      <path d="M10 4c0 8 12 8 12 16s-12 8-12 8" fill="none" stroke="var(--site-c)" strokeWidth="2.4" strokeLinecap="round" opacity=".9" />
    </svg>
  );
}

function Source() {
  const connection = useLabConnection();
  const lab = useLabState();
  const phase = lab?.phase ?? "off";
  const [tone, text, title] =
    connection === "offline"
      ? ["off", "Lab backend unreachable", "No answer from /api/state. Recorded evidence is still shown, and labelled as recorded."]
      : connection === "connecting"
        ? ["off", "Connecting", "Waiting for the first answer from the local lab backend."]
        : phase === "ready" || phase === "busy"
          ? ["live", phase === "busy" ? "Local lab · busy" : "Local lab · running", "Five etcd voters and four hospital processes on this machine."]
          : phase === "starting" || phase === "stopping"
            ? ["warn", `Local lab · ${phase}`, "The lab is changing state."]
            : phase === "failed"
              ? ["bad", "Local lab · failed", lab?.error ?? "The last lab operation failed."]
              : ["idle", "Local lab · off", "The backend answers; the lab processes are not running."];
  return (
    <a className={`source ${tone}`} href={href("resilience", "cluster")} title={title}>
      <i aria-hidden />
      <span>{text}</span>
    </a>
  );
}

function CloudSource() {
  const snap = useCloud();
  const status = cloudStatus(snap);
  if (status === "unknown" || status === "disabled") return null;
  const up = snap?.hosts?.filter((h) => h.ec2 === "running" && h.etcd.answering).length ?? 0;
  const [tone, text, title] =
    status === "live"
      ? [up >= 3 ? "live" : "bad", `AWS · ${up}/5 up`, "Read by the backend over SSM every 15 seconds."]
      : status === "waiting"
        ? ["off", "AWS · reading", "Waiting for the first SSM reading."]
        : status === "stale"
          ? ["warn", "AWS · stale", "The last AWS reading is more than a minute old."]
          : ["bad", "AWS · error", snap?.error ?? "The last AWS reading failed."];
  return (
    <a className={`source ${tone}`} href={href("resilience", "aws")} title={title}>
      <i aria-hidden />
      <span>{text}</span>
    </a>
  );
}

const LAYERS: { key: Layer; label: string }[] = [
  { key: "forward", label: "Feature maps (forward)" },
  { key: "backward", label: "Gradients (backward)" },
  { key: "control", label: "Coordination" },
  { key: "artifact", label: "Published versions" },
];

function Settings() {
  const prefs = usePrefs();
  const [open, setOpen] = useState(false);
  const root = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!open) return;
    const close = (e: MouseEvent) => !root.current?.contains(e.target as Node) && setOpen(false);
    const key = (e: KeyboardEvent) => e.key === "Escape" && setOpen(false);
    document.addEventListener("mousedown", close);
    document.addEventListener("keydown", key);
    return () => {
      document.removeEventListener("mousedown", close);
      document.removeEventListener("keydown", key);
    };
  }, [open]);
  return (
    <div className="menu-root" ref={root}>
      <button type="button" className="btn ghost icon" aria-label="View settings" aria-expanded={open} onClick={() => setOpen(!open)}>
        <svg width="16" height="16" viewBox="0 0 16 16" aria-hidden>
          <path d="M2 4h7M12 4h2M2 12h2M7 12h7" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />
          <circle cx="10.5" cy="4" r="1.7" fill="none" stroke="currentColor" strokeWidth="1.5" />
          <circle cx="5.5" cy="12" r="1.7" fill="none" stroke="currentColor" strokeWidth="1.5" />
        </svg>
      </button>
      {open && (
        <div className="menu" role="dialog" aria-label="View settings">
          <fieldset>
            <legend className="label">Motion</legend>
            <div className="seg">
              {(["full", "reduced"] as const).map((m) => (
                <button key={m} type="button" aria-pressed={prefs.motion === m} onClick={() => prefsStore.set({ ...prefs, motion: m })}>
                  {m === "full" ? "Full" : "Reduced"}
                </button>
              ))}
            </div>
          </fieldset>
          <fieldset>
            <legend className="label">Theme</legend>
            <div className="seg">
              {(["night", "paper"] as const).map((t) => (
                <button key={t} type="button" aria-pressed={prefs.theme === t} onClick={() => prefsStore.set({ ...prefs, theme: t })}>
                  {t === "night" ? "Night" : "Paper"}
                </button>
              ))}
            </div>
          </fieldset>
          <fieldset>
            <legend className="label">Map layers</legend>
            {LAYERS.map((l) => (
              <label key={l.key} className="check">
                <input
                  type="checkbox"
                  checked={prefs.layers[l.key]}
                  onChange={(e) => prefsStore.set({ ...prefs, layers: { ...prefs.layers, [l.key]: e.target.checked } })}
                />
                <i style={{ background: `var(--${l.key})` }} aria-hidden />
                {l.label}
              </label>
            ))}
          </fieldset>
        </div>
      )}
    </div>
  );
}

function DemoButton() {
  const demo = useDemo();
  const [open, setOpen] = useState(false);
  const root = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!open) return;
    const close = (e: MouseEvent) => !root.current?.contains(e.target as Node) && setOpen(false);
    document.addEventListener("mousedown", close);
    return () => document.removeEventListener("mousedown", close);
  }, [open]);
  const minutes = (mode: "quick" | "full") => Math.round(totalSeconds(mode) / 60);
  return (
    <div className="menu-root" ref={root}>
      <button type="button" className="btn primary" aria-expanded={open} onClick={() => setOpen(!open)} disabled={demo.active}>
        <svg width="10" height="12" viewBox="0 0 10 12" aria-hidden>
          <path d="M1 1l8 5-8 5z" fill="currentColor" />
        </svg>
        Guided demo
      </button>
      {open && (
        <div className="menu demo-menu" role="dialog" aria-label="Start the guided demo">
          <p className="small muted">A recorded replay of the AWS run and the evaluations. It starts nothing and changes nothing.</p>
          <button
            type="button"
            className="demo-choice"
            onClick={() => {
              setOpen(false);
              startDemo("quick");
            }}
          >
            <b>Quick tour</b>
            <span>{minutes("quick")} minutes · the main ideas</span>
          </button>
          <button
            type="button"
            className="demo-choice"
            onClick={() => {
              setOpen(false);
              startDemo("full");
            }}
          >
            <b>Full walkthrough</b>
            <span>{minutes("full")} minutes · every part, with the evidence</span>
          </button>
        </div>
      )}
    </div>
  );
}

function Fullscreen() {
  const [on, setOn] = useState(Boolean(document.fullscreenElement));
  useEffect(() => {
    const sync = () => setOn(Boolean(document.fullscreenElement));
    document.addEventListener("fullscreenchange", sync);
    return () => document.removeEventListener("fullscreenchange", sync);
  }, []);
  return (
    <button
      type="button"
      className="btn ghost icon"
      aria-label={on ? "Leave full screen" : "Full screen"}
      onClick={() => (on ? document.exitFullscreen() : document.documentElement.requestFullscreen())}
    >
      <svg width="16" height="16" viewBox="0 0 16 16" aria-hidden>
        {on ? (
          <path d="M6 2v4H2M10 2v4h4M6 14v-4H2M10 14v-4h4" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />
        ) : (
          <path d="M2 6V2h4M14 6V2h-4M2 10v4h4M14 10v4h-4" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />
        )}
      </svg>
    </button>
  );
}

export function TopBar({ route, onPalette }: { route: Route; onPalette: () => void }) {
  const lab = useLabState();
  const head = lab?.cluster.run?.head;
  return (
    <header className="topbar">
      <a className="brand" href={href("overview")}>
        <Mark />
        <span>
          MedWeave <em>Observatory</em>
        </span>
      </a>
      <nav className="areas" aria-label="Areas">
        {AREAS.map((a) => (
          <a key={a.key} href={href(a.key, a.subs[0]?.key)} aria-current={route.area === a.key ? "page" : undefined}>
            {a.label}
          </a>
        ))}
      </nav>
      <div className="tools">
        <Source />
        <CloudSource />
        <span className="model-chip" title={head != null ? "Backbone head in the local lab's etcd" : `Final Backbone of the recorded AWS run (${recorded.g3.source.environment})`}>
          PathCNN-v1 · Backbone {head != null ? `v${head}` : "v5 recorded"}
        </span>
        <button type="button" className="btn ghost small palette-btn" onClick={onPalette} aria-label="Go to (Ctrl K)">
          Go to <span className="kbd">Ctrl K</span>
        </button>
        <Settings />
        <Fullscreen />
        <DemoButton />
      </div>
    </header>
  );
}
