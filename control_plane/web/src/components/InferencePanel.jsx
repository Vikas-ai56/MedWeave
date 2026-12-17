import React, { useEffect, useState } from "react";
import { api } from "../api.js";

export default function InferencePanel({
  activeModels,
  onInferResult,
  onBurstResult,
  durableData,
  onRefreshDurable,
  onDurableSubmit,
  batchPanel,
}) {
  const modelNames = Object.keys(activeModels || {});
  const [siteId, setSiteId] = useState("inst-1");
  const [modelName, setModelName] = useState(modelNames[0] || "pathcnn");
  const [reqClass, setReqClass] = useState("urgent");
  const [sampleIndex, setSampleIndex] = useState(0);
  const [samplePreview, setSamplePreview] = useState(null);
  const [customUploadB64, setCustomUploadB64] = useState(null);
  const [inferRes, setInferRes] = useState(null);
  const [inferBusy, setInferBusy] = useState(false);

  const [targetNode, setTargetNode] = useState("mumbai");
  const [threads, setThreads] = useState(8);
  const [durationS, setDurationS] = useState(4);
  const [urgentPct, setUrgentPct] = useState(20);
  const [routinePct, setRoutinePct] = useState(30);
  const [burstRes, setBurstRes] = useState(null);
  const [burstBusy, setBurstBusy] = useState(false);
  const [durableBusy, setDurableBusy] = useState(false);

  useEffect(() => {
    if (modelNames.length && !modelNames.includes(modelName)) {
      setModelName(modelNames[0]);
    }
  }, [modelNames.join(",")]);

  useEffect(() => {
    let cancelled = false;
    api
      .inferSample(sampleIndex)
      .then((res) => {
        if (!cancelled) setSamplePreview(res);
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [sampleIndex]);

  function handleFileChange(e) {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      setCustomUploadB64(typeof reader.result === "string" ? reader.result : null);
    };
    reader.readAsDataURL(file);
  }

  async function runSingle() {
    setInferBusy(true);
    try {
      const res = await onInferResult({
        site_id: siteId,
        model_name: modelName,
        request_class: reqClass,
        sample_index: Number(sampleIndex),
        image_b64: customUploadB64,
      });
      setInferRes(res);
    } finally {
      setInferBusy(false);
    }
  }

  async function runBurstNow() {
    setBurstBusy(true);
    try {
      const res = await onBurstResult({
        site_id: siteId,
        model_name: modelName,
        target_node: targetNode,
        threads: Number(threads),
        duration_s: Number(durationS),
        urgent_pct: Number(urgentPct),
        routine_pct: Number(routinePct),
      });
      setBurstRes(res);
    } finally {
      setBurstBusy(false);
    }
  }

  async function submitDurable() {
    setDurableBusy(true);
    try {
      await onDurableSubmit({ count: 4, request_class: "routine", node_only: "mumbai" });
    } finally {
      setDurableBusy(false);
    }
  }

  const maxStage = inferRes
    ? Math.max(inferRes.total_ms || 1, (inferRes.head_ms || 0) + (inferRes.rpc_ms || 0) + (inferRes.tail_ms || 0), 1)
    : 1;

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
      <div className="grid-2">
        {/* Left: Live Split Inference Controls */}
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Live Split-Inference Playground</h2>
              <div className="card-sub">Local Hospital Head → mTLS Cut Tensor → Backbone Worker → Local Tail</div>
            </div>
          </div>

          <div className="form-grid" style={{ marginBottom: 12 }}>
            <div className="field">
              <label>Source Hospital</label>
              <select value={siteId} onChange={(e) => setSiteId(e.target.value)}>
                <option value="inst-1">Mumbai (inst-1)</option>
                <option value="inst-2">Singapore (inst-2)</option>
                <option value="inst-3">Tokyo (inst-3)</option>
                <option value="inst-4">Sydney (inst-4)</option>
              </select>
            </div>
            <div className="field">
              <label>Production Model</label>
              <select value={modelName} onChange={(e) => setModelName(e.target.value)}>
                {(modelNames.length ? modelNames : ["pathcnn"]).map((m) => (
                  <option key={m} value={m}>
                    {m}
                  </option>
                ))}
              </select>
            </div>
            <div className="field">
              <label>Priority Class</label>
              <select value={reqClass} onChange={(e) => setReqClass(e.target.value)}>
                <option value="urgent">urgent (QoS high)</option>
                <option value="routine">routine (QoS std)</option>
                <option value="batch">batch (deferrable)</option>
              </select>
            </div>
            <div className="field">
              <label>PathMNIST Index (0-999)</label>
              <input
                type="number"
                min="0"
                max="999"
                value={sampleIndex}
                onChange={(e) => {
                  setCustomUploadB64(null);
                  setSampleIndex(e.target.value);
                }}
              />
            </div>
          </div>

          <div
            style={{
              display: "flex",
              alignItems: "center",
              gap: 14,
              padding: 12,
              borderRadius: 10,
              background: "var(--surface-2)",
              border: "1px solid var(--border)",
              marginBottom: 12,
            }}
          >
            <img
              src={customUploadB64 || samplePreview?.image_data_url || ""}
              alt="Histopathology tissue sample"
              style={{
                width: 72,
                height: 72,
                imageRendering: "pixelated",
                borderRadius: 8,
                border: "1px solid var(--border-strong)",
                background: "var(--surface-2)",
                objectFit: "cover",
              }}
            />
            <div style={{ flex: 1 }}>
              <div style={{ fontWeight: 600, fontSize: 13 }}>
                {customUploadB64
                  ? "Custom Uploaded Image (resized to 28x28 RGB locally)"
                  : `PathMNIST Sample #${samplePreview?.index ?? sampleIndex} • ${samplePreview?.raw_bytes ?? 2352} B RGB`}
              </div>
              <div className="mono" style={{ fontSize: 11, color: "var(--muted)", marginTop: 4 }}>
                Raw image stays inside the hospital device; only the ONNX cut tensor crosses mTLS.
              </div>
              <div style={{ display: "flex", gap: 8, alignItems: "center", marginTop: 8 }}>
                <input type="file" accept="image/*" onChange={handleFileChange} style={{ fontSize: 11.5 }} />
                {customUploadB64 && (
                  <button type="button" className="btn" onClick={() => setCustomUploadB64(null)}>
                    Use Dataset Sample
                  </button>
                )}
              </div>
            </div>
          </div>

          <button type="button" className="btn btn-primary" disabled={inferBusy} onClick={runSingle}>
            {inferBusy ? "Running Split Inference..." : "Run Real Distributed Inference"}
          </button>
        </div>

        {/* Right: Predictions, Waterfall & Privacy Inspector */}
        <div className="card">
          <div className="card-header">
            <h3 className="card-title">Prediction, Stage Waterfall &amp; Wire Privacy</h3>
            {inferRes && (
              <span className={`badge ${inferRes.forwarded ? "badge-err" : "badge-ok"}`}>
                {inferRes.forwarded ? `1-HOP FORWARD → ${inferRes.served_by}` : `LOCAL (${inferRes.entry_node})`} •{" "}
                {inferRes.total_ms} ms
              </span>
            )}
          </div>

          {inferRes ? (
            <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
              <div
                style={{
                  display: "flex",
                  justifyContent: "space-between",
                  alignItems: "center",
                  padding: "8px 12px",
                  borderRadius: 8,
                  background: "var(--bg)",
                  border: "1px solid var(--border)",
                }}
              >
                <div>
                  <span style={{ color: "var(--muted)", fontSize: 11 }}>PREDICTED TISSUE CLASS</span>
                  <div style={{ fontFamily: "var(--display)", fontSize: 20, fontWeight: 500, letterSpacing: "-0.02em", color: "var(--accent)" }}>
                    {inferRes.prediction} ({((inferRes.confidence || 0) * 100).toFixed(1)}%)
                  </div>
                </div>
                <div className="mono" style={{ fontSize: 11, textAlign: "right", color: "var(--muted)" }}>
                  release {inferRes.release_id}
                  <br />
                  {inferRes.site} ({inferRes.request_class}) → {inferRes.served_by}
                </div>
              </div>

              <div>
                <div style={{ fontSize: 11.5, fontWeight: 600, marginBottom: 6 }}>Split Stage Latency Waterfall</div>
                {[
                  ["Hospital Head (local ONNX)", inferRes.head_ms, "var(--text)"],
                  ["mTLS Cut Tensor RPC + Backbone", inferRes.rpc_ms, inferRes.forwarded ? "var(--rose)" : "var(--accent)"],
                  ["Hospital Tail (local ONNX)", inferRes.tail_ms, "var(--text)"],
                ].map(([label, ms, col]) => (
                  <div key={label} style={{ marginBottom: 6 }}>
                    <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11.5 }} className="mono">
                      <span>{label}</span>
                      <span>{ms} ms</span>
                    </div>
                    <div className="bar-track">
                      <div
                        className="bar-fill"
                        style={{ width: `${Math.max(4, Math.min(100, (ms / maxStage) * 100))}%`, background: col }}
                      />
                    </div>
                  </div>
                ))}
              </div>

              <div
                className="mono"
                style={{
                  padding: "8px 10px",
                  borderRadius: 8,
                  background: "var(--accent-tint)",
                  border: "1px solid var(--accent)",
                  fontSize: 11.5,
                }}
              >
                Wire Privacy: raw_image={inferRes.raw_image_bytes} B (kept local) • mTLS protobuf={inferRes.wire_bytes_in} B
                in / {inferRes.wire_bytes_out} B out • cut sha256={inferRes.cut_sha256}
              </div>

              <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(175px, 1fr))", gap: 6 }}>
                {(inferRes.probabilities || []).slice(0, 6).map((p) => (
                  <div
                    key={p.label}
                    style={{
                      padding: "5px 8px",
                      borderRadius: 6,
                      background: "var(--surface-2)",
                      fontSize: 11.5,
                    }}
                  >
                    <div style={{ display: "flex", justifyContent: "space-between" }}>
                      <span>{p.label}</span>
                      <span className="mono">{(p.prob * 100).toFixed(1)}%</span>
                    </div>
                    <div className="bar-track" style={{ marginTop: 3, height: 5 }}>
                      <div
                        className="bar-fill"
                        style={{ width: `${(p.prob * 100).toFixed(1)}%`, background: "var(--text)" }}
                      />
                    </div>
                  </div>
                ))}
              </div>
            </div>
          ) : (
            <div style={{ color: "var(--muted)", fontSize: 13 }}>
              Trigger a real split inference to inspect predictions, ONNX stage timings, and cut-tensor wire telemetry.
            </div>
          )}
        </div>
      </div>

      {batchPanel}

      {/* Burst Runner & Durable PC Queue */}
      <div className="grid-2">
        <div className="card">
          <div className="card-header">
            <div>
              <h3 className="card-title">Live Multi-Class Burst &amp; QoS Benchmark</h3>
              <div className="card-sub">Concurrent mTLS split-inference load across Urgent / Routine / Batch QoS classes</div>
            </div>
          </div>

          <div className="form-grid" style={{ marginBottom: 12 }}>
            <div className="field">
              <label>Entry Gateway</label>
              <select value={targetNode} onChange={(e) => setTargetNode(e.target.value)}>
                <option value="mumbai">Mumbai</option>
                <option value="singapore">Singapore</option>
                <option value="tokyo">Tokyo</option>
                <option value="sydney">Sydney</option>
              </select>
            </div>
            <div className="field">
              <label>Worker Threads</label>
              <input type="number" min="1" max="24" value={threads} onChange={(e) => setThreads(e.target.value)} />
            </div>
            <div className="field">
              <label>Duration (s)</label>
              <input type="number" min="1" max="15" value={durationS} onChange={(e) => setDurationS(e.target.value)} />
            </div>
            <div className="field">
              <label>Urgent % / Routine %</label>
              <div style={{ display: "flex", gap: 6 }}>
                <input type="number" min="0" max="100" value={urgentPct} onChange={(e) => setUrgentPct(e.target.value)} />
                <input type="number" min="0" max="100" value={routinePct} onChange={(e) => setRoutinePct(e.target.value)} />
              </div>
            </div>
          </div>

          <button type="button" className="btn btn-emerald" disabled={burstBusy} onClick={runBurstNow}>
            {burstBusy ? `Running ${durationS}s Burst (${threads} threads)...` : "Run Live Burst Benchmark"}
          </button>

          {burstRes && (
            <div
              className="mono"
              style={{
                marginTop: 12,
                padding: 10,
                borderRadius: 8,
                background: "var(--bg)",
                border: "1px solid var(--border)",
                fontSize: 12,
              }}
            >
              <div>
                OK: <strong>{burstRes.ok}/{burstRes.total}</strong> • Errors: {burstRes.errors} • Throughput:{" "}
                <strong>{burstRes.throughput_rps} req/s</strong> ({burstRes.elapsed_s}s)
              </div>
              <div style={{ marginTop: 4 }}>
                p50: <strong>{burstRes.p50_ms} ms</strong> • p95: <strong>{burstRes.p95_ms} ms</strong> • p99:{" "}
                {burstRes.p99_ms} ms
              </div>
              <div style={{ marginTop: 4, color: "var(--muted)" }}>
                Served by: {JSON.stringify(burstRes.served_by_counts)} • Classes: {JSON.stringify(burstRes.by_class)}
              </div>
            </div>
          )}
        </div>

        {/* Durable Client Queue */}
        <div className="card">
          <div className="card-header">
            <div>
              <h3 className="card-title">Durable Hospital PC Queue (SQLite WAL)</h3>
              <div className="card-sub">Outage-safe local queueing with idempotency keys &amp; auto-drain</div>
            </div>
            <div style={{ display: "flex", gap: 6 }}>
              <button type="button" className="btn" onClick={onRefreshDurable}>
                Refresh
              </button>
              <button type="button" className="btn btn-primary" disabled={durableBusy} onClick={submitDurable}>
                {durableBusy ? "Queueing..." : "Queue 4 Routine Jobs"}
              </button>
            </div>
          </div>

          <div style={{ display: "flex", gap: 10, flexWrap: "wrap", marginBottom: 10 }} className="mono">
            <span className="badge badge-info">pending: {durableData?.counts?.pending ?? 0}</span>
            <span className="badge badge-ok">done: {durableData?.counts?.done ?? 0}</span>
            <span className="badge badge-err">failed: {durableData?.counts?.failed ?? 0}</span>
          </div>

          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Ticket</th>
                  <th>Class</th>
                  <th>State</th>
                  <th>Attempts</th>
                  <th>Reason</th>
                </tr>
              </thead>
              <tbody>
                {(durableData?.rows || []).slice(0, 8).map((it) => (
                  <tr key={it.ticket}>
                    <td className="mono" style={{ fontSize: 11 }}>
                      {it.ticket}…
                    </td>
                    <td className="mono">{it.request_class}</td>
                    <td>
                      <span
                        className={`badge ${
                          it.state === "done" ? "badge-ok" : it.state === "failed" ? "badge-err" : "badge-warn"
                        }`}
                      >
                        {it.state}
                      </span>
                    </td>
                    <td className="mono">{it.attempts}</td>
                    <td className="mono" style={{ fontSize: 11 }}>
                      {it.reason || "—"}
                    </td>
                  </tr>
                ))}
                {!durableData?.rows?.length && (
                  <tr>
                    <td colSpan="5" style={{ color: "var(--muted)" }}>
                      Queue empty. Submit jobs or test fault resilience while a node is down.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  );
}
