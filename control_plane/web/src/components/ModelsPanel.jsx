import React, { useState } from "react";

export default function ModelsPanel({ data, onPromote, onTransition, onRefresh }) {
  const [modelName, setModelName] = useState("pathcnn-v2");
  const [backboneCkpt, setBackboneCkpt] = useState("");
  const [adapterName, setAdapterName] = useState("path_cnn_v1-group");
  const [criticality, setCriticality] = useState("high");
  const [handoverSec, setHandoverSec] = useState(300);
  const [busy, setBusy] = useState(false);

  const activeEntries = Object.entries(data?.active || {});
  const previousEntries = Object.entries(data?.previous || {});
  const s3Releases = data?.s3_releases || [];
  const checkpoints = data?.checkpoints || [];

  async function handlePromote(e) {
    e.preventDefault();
    if (!backboneCkpt.trim()) return;
    setBusy(true);
    try {
      await onPromote({
        model_name: modelName.trim(),
        backbone_checkpoint: backboneCkpt.trim(),
        adapter_name: adapterName,
        criticality,
        handover_seconds: Number(handoverSec),
      });
    } finally {
      setBusy(false);
    }
  }

  async function handleTransition(payload) {
    setBusy(true);
    try {
      await onTransition(payload);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
      <div className="grid-2">
        {/* Live SSM Manifest Multi-Model Production State */}
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Production Models (SSM /medweave/serving/manifest)</h2>
              <div className="card-sub">Multiple models served simultaneously per hospital worker store</div>
            </div>
            <button type="button" className="btn" onClick={onRefresh}>
              Refresh Registry
            </button>
          </div>

          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Model</th>
                  <th>Active Release</th>
                  <th>Criticality</th>
                  <th>Actions</th>
                </tr>
              </thead>
              <tbody>
                {activeEntries.map(([name, info]) => (
                  <tr key={name}>
                    <td>
                      <strong>{name}</strong>
                      <div className="mono" style={{ fontSize: 11, color: "var(--muted)" }}>
                        {info.contract_id?.slice(0, 12)}
                      </div>
                    </td>
                    <td className="mono" style={{ fontSize: 11.5 }}>
                      <span className="badge badge-ok">{info.release_id?.slice(0, 16)}…</span>
                    </td>
                    <td className="mono">{info.criticality}</td>
                    <td>
                      <button
                        type="button"
                        className="btn btn-amber"
                        disabled={busy}
                        onClick={() => handleTransition({ action: "withdraw", model_name: name })}
                      >
                        Rollback / Withdraw
                      </button>
                    </td>
                  </tr>
                ))}
                {!activeEntries.length && (
                  <tr>
                    <td colSpan="4" style={{ color: "var(--muted)" }}>
                      No active production models found in SSM manifest.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>

          {previousEntries.length > 0 && (
            <div style={{ marginTop: 14 }}>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 8 }}>
                <strong style={{ fontSize: 12.5 }}>Handover Window (Previous Releases Kept Warm)</strong>
                <button
                  type="button"
                  className="btn btn-danger"
                  disabled={busy}
                  onClick={() => handleTransition({ action: "expire", model_name: previousEntries[0][0] })}
                >
                  Expire Due Handovers
                </button>
              </div>
              {previousEntries.map(([name, prev]) => (
                <div
                  key={name}
                  className="mono"
                  style={{
                    fontSize: 11.5,
                    padding: "6px 10px",
                    borderRadius: 8,
                    background: "var(--surface-2)",
                    border: "1px solid var(--border)",
                    marginBottom: 6,
                  }}
                >
                  {name} → prev {prev.release_id?.slice(0, 16)}… • expires {prev.until}
                </div>
              ))}
            </div>
          )}
        </div>

        {/* Promote Checkpoint to Production */}
        <div className="card">
          <div className="card-header">
            <div>
              <h3 className="card-title">Promote Trained Checkpoint → ONNX → 4-Region Rollout</h3>
              <div className="card-sub">Exports Backbone + 4 Site Plugs, publishes to S3, installs on 4 EC2s, updates SSM</div>
            </div>
          </div>

          <form onSubmit={handlePromote}>
            <div className="form-grid">
              <div className="field">
                <label>Production Model Name</label>
                <input value={modelName} onChange={(e) => setModelName(e.target.value)} required />
              </div>
              <div className="field">
                <label>Model Adapter</label>
                <select value={adapterName} onChange={(e) => setAdapterName(e.target.value)}>
                  <option value="path_cnn_v1-group">path_cnn_v1-group</option>
                </select>
              </div>
              <div className="field">
                <label>Criticality</label>
                <select value={criticality} onChange={(e) => setCriticality(e.target.value)}>
                  <option value="high">high</option>
                  <option value="medium">medium</option>
                  <option value="low">low</option>
                </select>
              </div>
              <div className="field">
                <label>Handover Window (s)</label>
                <input
                  type="number"
                  min="10"
                  value={handoverSec}
                  onChange={(e) => setHandoverSec(e.target.value)}
                />
              </div>
            </div>

            <div className="field" style={{ marginTop: 10 }}>
              <label>Backbone Checkpoint Path (.pt)</label>
              <input
                value={backboneCkpt}
                onChange={(e) => setBackboneCkpt(e.target.value)}
                placeholder="/opt/medweave/site/state/.../backbone.pt"
                required
              />
            </div>

            {checkpoints.length > 0 && (
              <div style={{ marginTop: 8 }}>
                <div style={{ fontSize: 11, color: "var(--muted)", marginBottom: 4 }}>
                  Discovered Checkpoints (click to fill):
                </div>
                <div style={{ display: "flex", flexWrap: "wrap", gap: 6, maxHeight: 92, overflowY: "auto" }}>
                  {checkpoints.slice(0, 12).map((c) => (
                    <button
                      key={c.path}
                      type="button"
                      className="btn"
                      style={{ fontSize: 11, padding: "4px 8px" }}
                      onClick={() => setBackboneCkpt(c.path)}
                    >
                      {c.name} ({Math.round(c.size_bytes / 1024)} KB)
                    </button>
                  ))}
                </div>
              </div>
            )}

            <div style={{ marginTop: 12 }}>
              <button type="submit" className="btn btn-primary" disabled={busy || !backboneCkpt.trim()}>
                {busy ? "Promoting Across 4 Regions..." : "Export & Promote to All 4 Countries"}
              </button>
            </div>
          </form>
        </div>
      </div>

      {/* All S3 Published Releases & Rollback Targets */}
      <div className="card">
        <div className="card-header">
          <h3 className="card-title">S3 Artifact Release Archive &amp; Instant Re-Activation</h3>
          <span className="card-sub">Click Activate on any published release to deploy it side-by-side or roll forward/back</span>
        </div>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Model Name</th>
                <th>Release Digest</th>
                <th>Published At</th>
                <th>Mumbai Store</th>
                <th>Action</th>
              </tr>
            </thead>
            <tbody>
              {s3Releases.map((r) => (
                <tr key={r.release_id}>
                  <td style={{ fontWeight: 600 }}>{r.model_name}</td>
                  <td className="mono" style={{ fontSize: 12 }}>
                    {r.release_id}
                  </td>
                  <td className="mono" style={{ fontSize: 11.5 }}>
                    {r.last_modified}
                  </td>
                  <td>
                    <span className={`badge ${r.installed_on_mumbai ? "badge-ok" : "badge-warn"}`}>
                      {r.installed_on_mumbai ? "INSTALLED" : "IN S3"}
                    </span>
                  </td>
                  <td>
                    <button
                      type="button"
                      className="btn btn-emerald"
                      disabled={busy}
                      onClick={() =>
                        handleTransition({
                          action: "activate",
                          model_name: r.model_name,
                          release_id: r.release_id,
                          handover_seconds: Number(handoverSec),
                        })
                      }
                    >
                      Activate Across Mesh
                    </button>
                  </td>
                </tr>
              ))}
              {!s3Releases.length && (
                <tr>
                  <td colSpan="5" style={{ color: "var(--muted)" }}>
                    No releases listed in S3 shared bucket yet.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
