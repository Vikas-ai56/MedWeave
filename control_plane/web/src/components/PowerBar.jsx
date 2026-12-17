import React, { useState } from "react";
import medweaveLogo from "../assets/medweave-logo.png";

export default function PowerBar({
  ec2Data,
  wsConnected,
  inVpc,
  onPowerNode,
  onClusterMode,
  onRefresh,
}) {
  const [selectedNode, setSelectedNode] = useState(null);
  const [busy, setBusy] = useState(false);

  const instances = ec2Data?.nodes || [];
  const runningHourly = ec2Data?.hourly_usd ?? 0;
  const activeCount = instances.filter((n) => n.state === "running").length;

  async function handleAction(fn) {
    setBusy(true);
    try {
      await fn();
    } finally {
      setBusy(false);
    }
  }

  return (
    <header className="power-bar">
      <div className="brand">
        <img className="brand-logo" src={medweaveLogo} alt="" width={48} height={48} />
        <div>
          <div className="brand-title">MedWeave</div>
          <div className="brand-sub">
            {inVpc ? "VPC-NATIVE (MUMBAI EC2)" : "LOCAL WORKSTATION"} • ap-south-1 / ap-southeast-1 / ap-northeast-1 / ap-southeast-2
          </div>
        </div>
      </div>

      <div className="ec2-strip">
        {instances.map((inst) => {
          const st = inst.state || "unknown";
          const dotCls =
            st === "running"
              ? "dot-running"
              : st === "stopped"
              ? "dot-stopped"
              : st === "error"
              ? "dot-error"
              : "dot-pending";
          const nextAction = st === "running" ? "stop" : "start";
          return (
            <button
              key={inst.name}
              type="button"
              className="ec2-chip"
              title={`${inst.country} (${inst.instance_id}, ${inst.private_ip}) • ${inst.instance_type} • $${inst.hourly_usd.toFixed(4)}/hr • Click to ${nextAction}`}
              onClick={() => setSelectedNode(selectedNode?.name === inst.name ? null : inst)}
            >
              <span className={`dot ${dotCls}`} />
              <span style={{ fontWeight: 600, textTransform: "capitalize" }}>{inst.name}</span>
              <span className="mono" style={{ fontSize: 11, color: "var(--muted)" }}>
                {inst.site_id === "witness-w" ? "witness" : inst.site_id}
              </span>
            </button>
          );
        })}
      </div>

      <div className="power-controls">
        <span className="cost-pill" title="Estimated live EC2 burn for running instances">
          {activeCount}/5 ON • ${runningHourly.toFixed(3)}/hr
        </span>

        <button
          type="button"
          className="btn btn-emerald"
          disabled={busy}
          onClick={() => handleAction(() => onClusterMode("inference"))}
          title="Start 4 hospital inference nodes (keep Seoul witness stopped)"
        >
          Inference Mode
        </button>
        <button
          type="button"
          className="btn btn-amber"
          disabled={busy}
          onClick={() => handleAction(() => onClusterMode("training"))}
          title="Start all 5 nodes including Seoul etcd witness"
        >
          Training Mode
        </button>
        <button
          type="button"
          className="btn btn-danger"
          disabled={busy}
          onClick={() => {
            if (window.confirm("Stop all remote MedWeave nodes (keeps Mumbai EC2 running)?")) {
              handleAction(() => onClusterMode("stop_all"));
            }
          }}
        >
          Sleep Mesh
        </button>

        <a className="btn" href="/api/export?format=json" download="medweave-snapshot.json">
          JSON
        </a>
        <a className="btn" href="/api/export?format=csv" download="medweave-telemetry.csv">
          CSV
        </a>
        <button type="button" className="btn" onClick={onRefresh}>
          Refresh
        </button>
        <span className="ws-pill">
          <span className={`dot ${wsConnected ? "dot-running" : "dot-error"}`} />
          {wsConnected ? "WS LIVE" : "WS RETRY"}
        </span>
      </div>

      {selectedNode && (
        <div
          style={{
            width: "100%",
            display: "flex",
            flexWrap: "wrap",
            alignItems: "center",
            justifyContent: "space-between",
            gap: 10,
            paddingTop: 8,
            borderTop: "1px solid var(--border)",
            fontSize: 12,
          }}
        >
          <div className="mono">
            <strong>{selectedNode.name.toUpperCase()}</strong> ({selectedNode.country}) • {selectedNode.instance_id} • {selectedNode.private_ip} •{" "}
            {selectedNode.region} • state=<strong>{selectedNode.state}</strong>
          </div>
          <div style={{ display: "flex", gap: 8 }}>
            <button
              type="button"
              className="btn btn-emerald"
              disabled={busy || selectedNode.state === "running"}
              onClick={() => handleAction(() => onPowerNode(selectedNode.name, "start"))}
            >
              Start EC2
            </button>
            <button
              type="button"
              className="btn btn-amber"
              disabled={busy || selectedNode.state !== "running"}
              onClick={() => handleAction(() => onPowerNode(selectedNode.name, "reboot"))}
            >
              Reboot EC2
            </button>
            <button
              type="button"
              className="btn btn-danger"
              disabled={busy || selectedNode.state === "stopped"}
              onClick={() => handleAction(() => onPowerNode(selectedNode.name, "stop"))}
            >
              Stop EC2
            </button>
            <button type="button" className="btn" onClick={() => setSelectedNode(null)}>
              Close
            </button>
          </div>
        </div>
      )}
    </header>
  );
}
