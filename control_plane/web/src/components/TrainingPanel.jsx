import React, { useState } from "react";

export default function TrainingPanel({ data, onStart, onStop, onRefresh }) {
  const [form, setForm] = useState({
    adapter: "v1",
    rounds: 3,
    floor: 3,
    budget: 1.0,
    noise_std: 0.0,
    deadline: 60.0,
    batch_size: 64,
    base_rate: 0.01,
    run_id: "",
  });
  const [busy, setBusy] = useState(false);

  const running = data?.running;
  const active = data?.active;
  const etcd = data?.etcd || {};

  async function handleStart(e) {
    e.preventDefault();
    setBusy(true);
    try {
      await onStart({
        ...form,
        rounds: Number(form.rounds),
        floor: Number(form.floor),
        budget: Number(form.budget),
        noise_std: Number(form.noise_std),
        deadline: Number(form.deadline),
        batch_size: Number(form.batch_size),
        base_rate: Number(form.base_rate),
        run_id: form.run_id.trim() || null,
      });
    } finally {
      setBusy(false);
    }
  }

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
      {/* Live etcd Raft Quorum */}
      <div className="card">
        <div className="card-header">
          <div>
            <h2 className="card-title">5-Node etcd Raft Control Quorum</h2>
            <div className="card-sub">
              {etcd.reachable
                ? `Term ${etcd.raft_term ?? "—"} • Leader ID ${etcd.leader_id ?? "—"} • ${etcd.quorum}/${etcd.total_members} healthy`
                : etcd.reason || "Checking etcd Raft quorum..."}
            </div>
          </div>
          <button type="button" className="btn" onClick={onRefresh}>
            Poll etcd &amp; Runs
          </button>
        </div>

        <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(180px, 1fr))", gap: 10 }}>
          {(etcd.members || []).map((m) => (
            <div
              key={m.endpoint}
              style={{
                padding: 10,
                borderRadius: 10,
                background: "var(--surface-2)",
                border: `1px solid ${m.is_leader ? "rgba(16,185,129,0.5)" : "var(--border)"}`,
              }}
            >
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                <strong style={{ textTransform: "capitalize" }}>{m.node}</strong>
                <span className={`badge ${m.error ? "badge-err" : m.is_leader ? "badge-ok" : "badge-info"}`}>
                  {m.error ? "OFFLINE" : m.is_leader ? "RAFT LEADER" : "FOLLOWER"}
                </span>
              </div>
              <div className="mono" style={{ fontSize: 11, color: "var(--muted)", marginTop: 6 }}>
                rev={m.revision ?? "—"} • db={m.db_size ? `${Math.round(m.db_size / 1024)} KB` : "—"}
              </div>
            </div>
          ))}
        </div>
      </div>

      <div className="grid-2">
        {/* Launch FL Job Form */}
        <div className="card">
          <div className="card-header">
            <h3 className="card-title">Launch Federated Split-Training Job</h3>
            <span className={`badge ${running ? "badge-warn" : "badge-info"}`}>
              {running ? "JOB RUNNING" : "READY"}
            </span>
          </div>

          <form onSubmit={handleStart}>
            <div className="form-grid">
              <div className="field">
                <label>Run ID (optional)</label>
                <input
                  value={form.run_id}
                  onChange={(e) => setForm({ ...form, run_id: e.target.value })}
                  placeholder="auto-generated"
                />
              </div>
              <div className="field">
                <label>Model Adapter</label>
                <select value={form.adapter} onChange={(e) => setForm({ ...form, adapter: e.target.value })}>
                  <option value="v1">PathCNN v1</option>
                  <option value="v2">PathCNN v2</option>
                </select>
              </div>
              <div className="field">
                <label>FL Rounds</label>
                <input
                  type="number"
                  min="1"
                  max="20"
                  value={form.rounds}
                  onChange={(e) => setForm({ ...form, rounds: e.target.value })}
                />
              </div>
              <div className="field">
                <label>Quorum Floor</label>
                <input
                  type="number"
                  min="2"
                  max="4"
                  value={form.floor}
                  onChange={(e) => setForm({ ...form, floor: e.target.value })}
                />
              </div>
              <div className="field">
                <label>Privacy Budget (ε)</label>
                <input
                  type="number"
                  step="0.1"
                  value={form.budget}
                  onChange={(e) => setForm({ ...form, budget: e.target.value })}
                />
              </div>
              <div className="field">
                <label>DP Noise σ</label>
                <input
                  type="number"
                  step="0.05"
                  min="0"
                  value={form.noise_std}
                  onChange={(e) => setForm({ ...form, noise_std: e.target.value })}
                />
              </div>
              <div className="field">
                <label>Round Deadline (s)</label>
                <input
                  type="number"
                  step="1"
                  min="5"
                  value={form.deadline}
                  onChange={(e) => setForm({ ...form, deadline: e.target.value })}
                />
              </div>
              <div className="field">
                <label>Batch Size</label>
                <input
                  type="number"
                  min="8"
                  max="512"
                  value={form.batch_size}
                  onChange={(e) => setForm({ ...form, batch_size: e.target.value })}
                />
              </div>
            </div>

            <div style={{ display: "flex", gap: 10, marginTop: 14 }}>
              <button type="submit" className="btn btn-primary" disabled={busy || running}>
                {running ? "Training Active..." : "Start Real FL Training"}
              </button>
              <button type="button" className="btn btn-danger" disabled={!running} onClick={onStop}>
                Stop Active Job
              </button>
            </div>
          </form>
        </div>

        {/* Active / Latest Run Progress */}
        <div className="card">
          <div className="card-header">
            <h3 className="card-title">
              {active ? `Run: ${active.run_id}` : "Hospital Training Progress"}
            </h3>
            {active && (
              <span
                className={`badge ${
                  active.status === "completed"
                    ? "badge-ok"
                    : active.status === "failed" || active.status === "paused"
                    ? "badge-err"
                    : "badge-warn"
                }`}
              >
                {active.status} • round {active.current_round}/{active.config?.rounds}
              </span>
            )}
          </div>

          {active ? (
            <>
              <div className="table-wrap" style={{ marginBottom: 12 }}>
                <table>
                  <thead>
                    <tr>
                      <th>Site</th>
                      <th>Status</th>
                      <th>Loss</th>
                      <th>Accuracy</th>
                      <th>Samples</th>
                    </tr>
                  </thead>
                  <tbody>
                    {Object.entries(active.sites || {}).map(([siteId, s]) => (
                      <tr key={siteId}>
                        <td className="mono">{siteId}</td>
                        <td>
                          <span className={`badge ${s.error ? "badge-err" : s.status === "completed" ? "badge-ok" : "badge-info"}`}>
                            {s.verdict || s.status}
                          </span>
                        </td>
                        <td className="mono">{s.loss ?? "—"}</td>
                        <td className="mono">{s.accuracy != null ? `${(s.accuracy * 100).toFixed(1)}%` : "—"}</td>
                        <td className="mono">{s.samples || "—"}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <RoundMetricsStrip rounds={active.rounds_history || []} />
            </>
          ) : (
            <div style={{ color: "var(--muted)", fontSize: 13 }}>
              No active run in this session yet. Start a federated run (ensure Training Mode EC2s are up).
            </div>
          )}
        </div>
      </div>

      {/* Logs & History */}
      <div className="grid-2">
        <div className="card">
          <div className="card-header">
            <h3 className="card-title">Coordinator Live Console</h3>
          </div>
          <div className="log-box">
            {(data?.logs || []).map((line, i) => (
              <div key={i} className="log-row">
                <span>{line}</span>
              </div>
            ))}
            {!data?.logs?.length && <div style={{ color: "var(--muted)" }}>Coordinator logs will stream here...</div>}
          </div>
        </div>

        <div className="card">
          <div className="card-header">
            <h3 className="card-title">Past Federated Runs &amp; Site Trace</h3>
          </div>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Run ID</th>
                  <th>Adapter</th>
                  <th>Rounds</th>
                  <th>Status</th>
                  <th>Head Version</th>
                </tr>
              </thead>
              <tbody>
                {(data?.history || []).map((h) => (
                  <tr key={h.run_id}>
                    <td className="mono">{h.run_id}</td>
                    <td className="mono">{h.config?.adapter}</td>
                    <td className="mono">
                      {h.current_round}/{h.config?.rounds}
                    </td>
                    <td>
                      <span className={`badge ${h.status === "completed" ? "badge-ok" : "badge-warn"}`}>
                        {h.status}
                      </span>
                    </td>
                    <td className="mono">{h.head_version ?? "—"}</td>
                  </tr>
                ))}
                {!data?.history?.length && (
                  <tr>
                    <td colSpan="5" style={{ color: "var(--muted)" }}>
                      {data?.site_trace?.length
                        ? `Found ${data.site_trace.length} historical site-agent events in /opt/medweave/site/trace.jsonl`
                        : "No archived runs recorded yet"}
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

function RoundMetricsStrip({ rounds }) {
  if (!rounds.length) return null;
  return (
    <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
      {rounds.map((r) => (
        <div
          key={r.round}
          className="mono"
          style={{
            padding: "6px 10px",
            borderRadius: 8,
            background: "var(--bg)",
            border: "1px solid var(--border)",
            fontSize: 11.5,
          }}
        >
          <strong>R{r.round}</strong> • loss {r.avg_loss ?? "—"} • acc{" "}
          {r.avg_accuracy != null ? `${(r.avg_accuracy * 100).toFixed(1)}%` : "—"} • cohort {r.included}
        </div>
      ))}
    </div>
  );
}
