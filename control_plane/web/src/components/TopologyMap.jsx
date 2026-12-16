import React from "react";

const COORDS = {
  mumbai: { x: 140, y: 215, label: "Mumbai (IN)", sub: "inst-1 • 10.10.2.5" },
  singapore: { x: 395, y: 330, label: "Singapore (SG)", sub: "inst-2 • 10.20.2.246" },
  seoul: { x: 580, y: 85, label: "Seoul (KR)", sub: "witness-w • etcd only" },
  tokyo: { x: 775, y: 120, label: "Tokyo (JP)", sub: "inst-3 • 10.30.2.191" },
  sydney: { x: 775, y: 365, label: "Sydney (AU)", sub: "inst-4 • 10.40.2.133" },
};

const SITE_TO_NODE = {
  "inst-1": "mumbai",
  "inst-2": "singapore",
  "inst-3": "tokyo",
  "inst-4": "sydney",
  "witness-w": "seoul",
};

const HOSPITAL_MESH = [
  ["mumbai", "singapore"],
  ["mumbai", "tokyo"],
  ["mumbai", "sydney"],
  ["singapore", "tokyo"],
  ["singapore", "sydney"],
  ["tokyo", "sydney"],
];

function arcPath(a, b) {
  if (a.x === b.x && a.y === b.y) {
    // Local hospital Head -> Backbone -> Tail loopback loop above node
    return `M ${a.x - 10} ${a.y - 22} C ${a.x - 50} ${a.y - 85}, ${a.x + 50} ${a.y - 85}, ${a.x + 10} ${a.y - 22}`;
  }
  const mx = (a.x + b.x) / 2;
  const my = (a.y + b.y) / 2;
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  // Subtle curve perpendicular to chord
  const cx = mx - dy * 0.12;
  const cy = my + dx * 0.12;
  return `M ${a.x} ${a.y} Q ${cx} ${cy} ${b.x} ${b.y}`;
}

export default function TopologyMap({ ec2Data, gatewaysData, animations, events, latencyHistory }) {
  const ec2ByName = Object.fromEntries((ec2Data?.nodes || []).map((n) => [n.name, n]));
  const gwByName = Object.fromEntries((gatewaysData?.nodes || []).map((g) => [g.node, g]));

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
      <div className="grid-topo">
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Live 4-Country Federated & Split-Inference Mesh</h2>
              <div className="card-sub">
                Real packet animations triggered only by live gateway RPCs, failover beams, FL gradients, &amp; S3 syncs
              </div>
            </div>
            <div style={{ display: "flex", gap: 8, flexWrap: "wrap", fontSize: 11 }} className="mono">
              <span className="badge badge-info">Cut Tensor (mTLS)</span>
              <span className="badge badge-err">1-Hop Failover</span>
              <span className="badge badge-warn">FL / etcd</span>
              <span className="badge badge-ok">S3 Sync</span>
            </div>
          </div>

          <div className="topo-wrap">
            <svg viewBox="0 0 920 445" className="topo-svg">
              <defs>
                <radialGradient id="glowCyan" cx="50%" cy="50%" r="50%">
                  <stop offset="0%" stopColor="#38bdf8" stopOpacity="0.45" />
                  <stop offset="100%" stopColor="#38bdf8" stopOpacity="0" />
                </radialGradient>
                <radialGradient id="glowRose" cx="50%" cy="50%" r="50%">
                  <stop offset="0%" stopColor="#f43f5e" stopOpacity="0.55" />
                  <stop offset="100%" stopColor="#f43f5e" stopOpacity="0" />
                </radialGradient>
              </defs>

              {/* Grid backdrop lines */}
              {[110, 220, 330].map((y) => (
                <line key={y} x1="0" y1={y} x2="920" y2={y} stroke="rgba(148,163,184,0.06)" />
              ))}
              {[230, 460, 690].map((x) => (
                <line key={x} x1={x} y1="0" x2={x} y2="445" stroke="rgba(148,163,184,0.06)" />
              ))}

              {/* Witness links */}
              {["mumbai", "singapore", "tokyo", "sydney"].map((h) => (
                <path
                  key={`w-${h}`}
                  d={arcPath(COORDS.seoul, COORDS[h])}
                  fill="none"
                  stroke="rgba(167, 139, 250, 0.16)"
                  strokeWidth="1.2"
                  strokeDasharray="4 5"
                />
              ))}

              {/* Hospital full mesh links */}
              {HOSPITAL_MESH.map(([u, v]) => {
                const up =
                  ec2ByName[u]?.state === "running" && ec2ByName[v]?.state === "running";
                return (
                  <path
                    key={`${u}-${v}`}
                    d={arcPath(COORDS[u], COORDS[v])}
                    fill="none"
                    stroke={up ? "rgba(56, 189, 248, 0.25)" : "rgba(100, 116, 139, 0.16)"}
                    strokeWidth={up ? 1.8 : 1.1}
                    strokeDasharray={up ? "6 4" : "3 6"}
                  />
                );
              })}

              {/* Animated Real-Time Packet Arcs & Particles */}
              {animations.map((anim) => {
                const fromKey = SITE_TO_NODE[anim.fromSite] || anim.fromSite;
                const toKey = SITE_TO_NODE[anim.toSite] || anim.toSite;
                const a = COORDS[fromKey];
                const b = COORDS[toKey];
                if (!a || !b) return null;
                const pathD = arcPath(a, b);
                const color =
                  anim.kind === "failover"
                    ? "#f43f5e"
                    : anim.kind === "training"
                    ? "#f59e0b"
                    : anim.kind === "s3"
                    ? "#10b981"
                    : anim.kind === "chaos"
                    ? "#f43f5e"
                    : "#38bdf8";

                return (
                  <g key={anim.id}>
                    <path d={pathD} fill="none" stroke={color} strokeWidth="2.8" strokeOpacity="0.65" />
                    <circle r="6" fill={color}>
                      <animateMotion dur="1.05s" repeatCount="1" path={pathD} fill="freeze" />
                    </circle>
                    <circle r="11" fill={color} fillOpacity="0.25">
                      <animateMotion dur="1.05s" repeatCount="1" path={pathD} fill="freeze" />
                    </circle>
                    {anim.label && (
                      <text
                        x={(a.x + b.x) / 2}
                        y={(a.y + b.y) / 2 - 12}
                        fill={color}
                        fontSize="11"
                        fontFamily="ui-monospace, monospace"
                        textAnchor="middle"
                      >
                        {anim.label}
                      </text>
                    )}
                  </g>
                );
              })}

              {/* Nodes */}
              {Object.entries(COORDS).map(([name, pos]) => {
                const ec2 = ec2ByName[name];
                const gw = gwByName[name];
                const running = ec2?.state === "running";
                const gwHealthy = gw?.reachable;
                const wkHealthy = gw?.reachable && (gw?.releases || []).length > 0;
                const isWitness = name === "seoul";
                const activePulse = animations.find(
                  (an) =>
                    (SITE_TO_NODE[an.fromSite] || an.fromSite) === name ||
                    (SITE_TO_NODE[an.toSite] || an.toSite) === name
                );

                const stroke = !running
                  ? "#475569"
                  : isWitness
                  ? "#a78bfa"
                  : gwHealthy && wkHealthy
                  ? "#10b981"
                  : gwHealthy
                  ? "#f59e0b"
                  : "#f43f5e";

                return (
                  <g key={name} transform={`translate(${pos.x}, ${pos.y})`}>
                    {running && (
                      <circle r="44" fill={gwHealthy || isWitness ? "url(#glowCyan)" : "url(#glowRose)"} />
                    )}
                    {activePulse && (
                      <circle
                        cx="0"
                        cy="0"
                        r="24"
                        fill="none"
                        stroke={activePulse.kind === "failover" || activePulse.kind === "chaos" ? "#f43f5e" : "#38bdf8"}
                        className="pulse-ring"
                      />
                    )}
                    <circle
                      r={isWitness ? 20 : 25}
                      fill="#0b1322"
                      stroke={stroke}
                      strokeWidth="2.8"
                    />
                    <text
                      y="4"
                      textAnchor="middle"
                      fill="#f8fafc"
                      fontSize="11"
                      fontWeight="700"
                      fontFamily="ui-monospace, monospace"
                    >
                      {isWitness ? "ETCD" : name.slice(0, 3).toUpperCase()}
                    </text>

                    {/* Label pill */}
                    <rect
                      x="-76"
                      y="32"
                      width="152"
                      height="38"
                      rx="7"
                      fill="rgba(7,11,18,0.88)"
                      stroke="rgba(148,163,184,0.22)"
                    />
                    <text x="0" y="47" textAnchor="middle" fill="#e2e8f0" fontSize="11.5" fontWeight="700">
                      {pos.label}
                    </text>
                    <text
                      x="0"
                      y="62"
                      textAnchor="middle"
                      fill={!running ? "#64748b" : gwHealthy ? "#6ee7b7" : isWitness ? "#c4b5fd" : "#fda4af"}
                      fontSize="10"
                      fontFamily="ui-monospace, monospace"
                    >
                      {!running
                        ? `EC2 ${ec2?.state || "stopped"}`
                        : isWitness
                        ? "witness running"
                        : `gw:${gwHealthy ? "UP" : "DOWN"} rel:${gw?.releases?.length || 0}${gw?.rtt_ms ? ` ${gw.rtt_ms}ms` : ""}`}
                    </text>
                  </g>
                );
              })}
            </svg>
          </div>
        </div>

        {/* Right Side: Live Latency Sparkline & Gateway Matrix */}
        <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
          <div className="card">
            <div className="card-header">
              <h3 className="card-title">Live Request Latency Telemetry (ms)</h3>
              <span className="badge badge-info">{latencyHistory.length} samples</span>
            </div>
            <LatencyChart points={latencyHistory} />
          </div>

          <div className="card" style={{ flex: 1 }}>
            <div className="card-header">
              <h3 className="card-title">Real-Time Gateway &amp; Worker Status</h3>
              <span className="card-sub mono">mTLS :443 • Worker :8100</span>
            </div>
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Hospital</th>
                    <th>Gateway</th>
                    <th>Active Releases</th>
                    <th>Load</th>
                    <th>Probe</th>
                  </tr>
                </thead>
                <tbody>
                  {(gatewaysData?.nodes || []).map((g) => (
                    <tr key={g.node}>
                      <td>
                        <div style={{ fontWeight: 600, textTransform: "capitalize" }}>{g.node}</div>
                        <div className="mono" style={{ fontSize: 11, color: "var(--muted)" }}>
                          {g.region} • {g.address}
                        </div>
                      </td>
                      <td>
                        <span className={`badge ${g.reachable ? "badge-ok" : "badge-err"}`}>
                          {g.reachable ? "UP (mTLS)" : "DOWN"}
                        </span>
                      </td>
                      <td className="mono" style={{ fontSize: 11 }}>
                        {g.reachable ? (
                          <span style={{ color: "#6ee7b7" }}>
                            {(g.releases || []).map((r) => `${r.model}:${r.release_id.slice(0, 8)}`).join(", ") || "none"}
                          </span>
                        ) : (
                          <span style={{ color: "#fda4af" }}>{g.error || "unreachable"}</span>
                        )}
                      </td>
                      <td className="mono" style={{ fontSize: 11 }}>
                        {g.load ? `${g.load.running}/${g.load.capacity} (q:${g.load.queued})` : "—"}
                      </td>
                      <td className="mono">{g.rtt_ms ? `${g.rtt_ms} ms` : "—"}</td>
                    </tr>
                  ))}
                  {!gatewaysData?.nodes?.length && (
                    <tr>
                      <td colSpan="5" style={{ color: "var(--muted)" }}>
                        {gatewaysData?.in_vpc === false
                          ? "Local workstation mode: gateway probe runs directly inside AWS VPC (Mumbai EC2)."
                          : "Probing hospital gateways..."}
                      </td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      </div>

      {/* Live WebSocket Event Stream */}
      <div className="card">
        <div className="card-header">
          <h3 className="card-title">Live Infrastructure Event Bus</h3>
          <span className="card-sub">Streams every real inference, burst, training step, SSM publish, chaos fault &amp; power op</span>
        </div>
        <div className="log-box">
          {events.slice(0, 40).map((ev) => (
            <div key={ev.seq} className="log-row">
              <span style={{ color: "#64748b", minWidth: 68 }}>
                {new Date((ev.ts || 0) * 1000).toLocaleTimeString()}
              </span>
              <span style={{ color: "#38bdf8", minWidth: 140 }}>{ev.kind}</span>
              <span style={{ color: "#e2e8f0", overflowWrap: "anywhere" }}>
                {JSON.stringify(
                  Object.fromEntries(Object.entries(ev).filter(([k]) => !["seq", "ts", "kind"].includes(k)))
                )}
              </span>
            </div>
          ))}
          {!events.length && <div style={{ color: "var(--muted)" }}>Waiting for live events...</div>}
        </div>
      </div>
    </div>
  );
}

function LatencyChart({ points }) {
  if (!points.length) {
    return (
      <div
        style={{
          height: 120,
          display: "grid",
          placeItems: "center",
          color: "var(--muted)",
          border: "1px dashed var(--border)",
          borderRadius: 10,
          fontSize: 12,
        }}
      >
        Run an inference or burst request to plot real latency (ms)
      </div>
    );
  }
  const vals = points.map((p) => p.ms);
  const max = Math.max(...vals, 50);
  const w = 440;
  const h = 120;
  const pad = 16;
  const step = points.length > 1 ? (w - pad * 2) / (points.length - 1) : 0;
  const poly = points
    .map((p, idx) => {
      const x = pad + idx * step;
      const y = h - pad - (p.ms / max) * (h - pad * 2);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");

  return (
    <svg viewBox={`0 0 ${w} ${h}`} style={{ width: "100%", height: 125, background: "#050911", borderRadius: 10 }}>
      <line x1={pad} y1={h - pad} x2={w - pad} y2={h - pad} stroke="rgba(148,163,184,0.2)" />
      <text x={pad} y={14} fill="#8b9bb4" fontSize="10" fontFamily="ui-monospace, monospace">
        max {max.toFixed(1)} ms • latest {vals[vals.length - 1].toFixed(1)} ms
      </text>
      {points.length > 1 && <polyline fill="none" stroke="#38bdf8" strokeWidth="2.2" points={poly} />}
      {points.map((p, idx) => {
        const x = pad + idx * step;
        const y = h - pad - (p.ms / max) * (h - pad * 2);
        return (
          <circle
            key={idx}
            cx={x}
            cy={y}
            r="3.5"
            fill={p.failover ? "#f43f5e" : "#10b981"}
          />
        );
      })}
    </svg>
  );
}
