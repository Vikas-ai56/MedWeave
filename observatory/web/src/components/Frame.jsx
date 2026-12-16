import { useLab } from "../api.jsx";

export const SCREENS = [
  { key: "cluster", title: "Cluster", mode: "live" },
  { key: "batch", title: "Batch", mode: "explain" },
  { key: "train", title: "Train", mode: "replay" },
  { key: "faults", title: "Faults", mode: "live" },
  { key: "publish", title: "Publish", mode: "live" },
  { key: "recover", title: "Recover", mode: "live" },
  { key: "serve", title: "Serve", mode: "live" },
  { key: "evidence", title: "Evidence", mode: "recorded" },
];

const PHASE = {
  off: ["off", "Lab off"],
  starting: ["busy", "Lab starting"],
  ready: ["live", "Lab running"],
  busy: ["busy", "Lab working"],
  stopping: ["busy", "Lab stopping"],
  failed: ["failed", "Lab failed"],
};

export function TopBar({ index, go, mode }) {
  const { state, offline } = useLab();
  const [dot, text] = offline ? ["failed", "Backend offline"] : PHASE[state?.phase] || PHASE.off;
  return (
    <header className="topbar">
      <button className="brand" onClick={() => go(-1)}>
        MedWeave <span>Observatory</span>
      </button>
      {index >= 0 && (
        <nav className="steps">
          {SCREENS.map((screen, i) => (
            <button key={screen.key} className={i === index ? "on" : ""} onClick={() => go(i)}>
              <b>{i + 1}</b>
              {screen.title}
            </button>
          ))}
        </nav>
      )}
      <div className="right" style={index < 0 ? { marginLeft: "auto" } : undefined}>
        <span className="labchip" title={state?.operation || ""}>
          <i className={`dot ${dot}`} />
          {state?.operation ? `${text}: ${state.operation}` : text}
        </span>
        {mode && <Mode mode={mode} />}
        {index < 0 && (
          <button className="btn primary" onClick={() => go(0)}>
            Start the demo
          </button>
        )}
      </div>
    </header>
  );
}

export function Mode({ mode, suffix }) {
  return (
    <span className="mode">
      <i className={`dot ${mode}`} />
      {mode.toUpperCase()}
      {suffix ? ` ${suffix}` : ""}
    </span>
  );
}

/** One screen: the story on the left, the picture on the right, the source underneath. */
export function Screen({ index, go, eyebrow, title, children, watch, stats, next, source, panel, flag }) {
  return (
    <main className="page">
      <section className="story">
        <div className={`eyebrow${flag ? " flag" : ""}`}>{eyebrow || `Step ${index + 1} of ${SCREENS.length}`}</div>
        <h1>{title}</h1>
        <div className="body">{children}</div>
        {watch && (
          <div className="watch">
            <b>Watch for</b> {watch}
          </div>
        )}
        {stats && <div className="stats">{stats}</div>}
        <div className="nav">
          <button className="btn" onClick={() => go(index - 1)}>
            {index === 0 ? "Overview" : "Back"}
          </button>
          <button className="btn primary" onClick={() => go(index + 1 < SCREENS.length ? index + 1 : -1)}>
            {next}
          </button>
        </div>
      </section>
      <section>{panel}</section>
      <footer className="source">{source}</footer>
    </main>
  );
}

export function Stat({ n, label, tone }) {
  return (
    <div className="stat">
      <div className={`n ${tone || ""}`}>{n}</div>
      <div className="l">{label}</div>
    </div>
  );
}
