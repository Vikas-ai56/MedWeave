const TILES = [
  ["01 · Live", "Cluster", "Five voters agree on who coordinates. Nobody is a permanent server."],
  ["02 · Explain", "One batch", "Images and labels stay home. Only noisy activations travel."],
  ["03 · Replay", "Train together", "All four hospitals train at once from the same version."],
  ["04 · Live", "Faults", "A lost or repeated message never causes a second training step."],
  ["05 · Live", "Publish", "Four updates are averaged, copied to three places, then made official once."],
  ["06 · Live · Flagship", "Recover", "Kill the coordinator mid-publish. The same result still lands, exactly once."],
  ["07 · Live", "Serve", "The new model answers urgent requests before routine and batch ones."],
  ["08 · Recorded", "Evidence", "What we proved, what is partial, and what is still pending."],
];

const LEGEND = [
  ["live", "Live", "Real processes on this machine, read from etcd while they run."],
  ["replay", "Replay", "A real run, played back slower. The times on it stay real."],
  ["explain", "Explain", "A teaching picture. It says exactly which parts of it are measured."],
  ["recorded", "Recorded", "A saved result, shown with the commit and date it was measured at."],
];

export default function Overview({ go }) {
  return (
    <main className="hero">
      <div className="story">
        <div className="eyebrow">The whole training pipeline, in eight screens</div>
      </div>
      <h1>Four hospitals train one model without sharing their data — and keep going when parts fail.</h1>
      <p className="lede">
        Each screen shows one idea: a headline, a few plain sentences on what is happening, one picture, and at most three
        numbers. Every number says where it came from. The live screens start real processes on this laptop and narrate
        what they do as they do it; press <b>Start the demo</b> and follow the yellow buttons.
      </p>
      <div className="tiles">
        {TILES.map(([kicker, title, text], i) => (
          <button key={title} className={`tile${i === 5 ? " flag" : ""}`} onClick={() => go(i)}>
            <div className="k">{kicker}</div>
            <h3>{title}</h3>
            <p>{text}</p>
          </button>
        ))}
      </div>
      <div className="legend">
        {LEGEND.map(([mode, title, text]) => (
          <div key={mode}>
            <b>
              <i className={`dot ${mode}`} />
              {title.toUpperCase()}
            </b>
            <p>{text}</p>
          </div>
        ))}
      </div>
    </main>
  );
}
