import React, { useState } from "react";

export default function ChaosSecurityPanel({
  syncData,
  pkiData,
  onRefreshSync,
  onRefreshPki,
  onChaos,
  onIssueCert,
  onDenyAction,
  onPrivacyScan,
}) {
  const [chaosNode, setChaosNode] = useState("mumbai");
  const [chaosTarget, setChaosTarget] = useState("worker");
  const [chaosBusy, setChaosBusy] = useState(false);
  const [chaosResult, setChaosResult] = useState(null);

  const [newSite, setNewSite] = useState("inst-1");
  const [newDevice, setNewDevice] = useState("clinician-workstation-02");
  const [pkiBusy, setPkiBusy] = useState(false);

  const [scanNode, setScanNode] = useState("mumbai");
  const [scanRes, setScanRes] = useState(null);
  const [scanBusy, setScanBusy] = useState(false);

  async function runChaos(action) {
    setChaosBusy(true);
    try {
      const res = await onChaos(chaosNode, chaosTarget, action);
      setChaosResult(res);
    } finally {
      setChaosBusy(false);
    }
  }

  async function handleIssue(e) {
    e.preventDefault();
    setPkiBusy(true);
    try {
      await onIssueCert(newSite, newDevice);
      setNewDevice("");
    } finally {
      setPkiBusy(false);
    }
  }

  async function handleScan() {
    setScanBusy(true);
    try {
      const res = await onPrivacyScan(scanNode);
      setScanRes(res);
    } finally {
      setScanBusy(false);
    }
  }

  const syncNodes = syncData?.regions || [];
  const manifestSet = new Set(syncNodes.map((n) => `${n.ssm_manifest_version}:${(n.ssm_models || []).join(",")}`));
  const denySet = new Set(syncNodes.map((n) => n.ssm_deny_sha256));
  const allInSync = syncNodes.length > 0 && manifestSet.size <= 1 && denySet.size <= 1;
  const devices = pkiData?.devices || [];
  const denylist = pkiData?.denylist || [];

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
      {/* Live Chaos & Failover Trigger */}
      <div className="grid-2">
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Live Chaos &amp; Fault Injection (Real SSM Signals)</h2>
              <div className="card-sub">
                Kill or freeze a hospital worker to watch 1-hop failover in Topology &amp; Inference, then recover cleanly
              </div>
            </div>
          </div>

          <div className="form-grid" style={{ marginBottom: 12 }}>
            <div className="field">
              <label>Target EC2 Node</label>
              <select value={chaosNode} onChange={(e) => setChaosNode(e.target.value)}>
                <option value="mumbai">Mumbai (inst-1)</option>
                <option value="singapore">Singapore (inst-2)</option>
                <option value="tokyo">Tokyo (inst-3)</option>
                <option value="sydney">Sydney (inst-4)</option>
              </select>
            </div>
            <div className="field">
              <label>Target Service</label>
              <select value={chaosTarget} onChange={(e) => setChaosTarget(e.target.value)}>
                <option value="worker">medweave-inference-worker</option>
                <option value="gateway">medweave-inference (gateway)</option>
                <option value="site-agent">medweave-site-agent (FL)</option>
              </select>
            </div>
          </div>

          <div style={{ display: "flex", flexWrap: "wrap", gap: 8 }}>
            <button type="button" className="btn btn-danger" disabled={chaosBusy} onClick={() => runChaos("sigkill")}>
              SIGKILL
            </button>
            <button type="button" className="btn btn-danger" disabled={chaosBusy} onClick={() => runChaos("stop")}>
              systemctl stop
            </button>
            <button type="button" className="btn btn-amber" disabled={chaosBusy} onClick={() => runChaos("sigstop")}>
              SIGSTOP (Freeze)
            </button>
            <button type="button" className="btn btn-emerald" disabled={chaosBusy} onClick={() => runChaos("sigcont")}>
              SIGCONT (Unfreeze)
            </button>
            <button type="button" className="btn btn-emerald" disabled={chaosBusy} onClick={() => runChaos("start")}>
              systemctl start
            </button>
            <button type="button" className="btn" disabled={chaosBusy} onClick={() => runChaos("restart")}>
              Restart Unit
            </button>
          </div>

          {chaosResult && (
            <pre
              className="log-box"
              style={{ marginTop: 10, maxHeight: 110, whiteSpace: "pre-wrap" }}
            >
              {JSON.stringify(chaosResult, null, 2)}
            </pre>
          )}
        </div>

        {/* Live Privacy Journalctl Inspector */}
        <div className="card">
          <div className="card-header">
            <div>
              <h3 className="card-title">Live EC2 Log Privacy Leak Audit</h3>
              <div className="card-sub">Scans real journalctl output on EC2 for raw pixel / patient data leakage</div>
            </div>
            <button type="button" className="btn btn-primary" disabled={scanBusy} onClick={handleScan}>
              {scanBusy ? "Scanning..." : "Scan Journalctl"}
            </button>
          </div>

          <div className="field" style={{ maxWidth: 240, marginBottom: 10 }}>
            <label>Audit EC2 Node</label>
            <select value={scanNode} onChange={(e) => setScanNode(e.target.value)}>
              <option value="mumbai">Mumbai</option>
              <option value="singapore">Singapore</option>
              <option value="tokyo">Tokyo</option>
              <option value="sydney">Sydney</option>
            </select>
          </div>

          {scanRes ? (
            <>
              <div style={{ display: "flex", gap: 8, marginBottom: 8 }} className="mono">
                <span className={`badge ${scanRes.leak_hits > 0 ? "badge-err" : "badge-ok"}`}>
                  {scanRes.leak_hits > 0 ? `${scanRes.leak_hits} LEAK HITS` : "0 RAW PIXELS / 0 LEAKS"}
                </span>
                <span className="badge badge-info">{scanRes.lines?.length || 0} log lines inspected</span>
              </div>
              <div className="log-box" style={{ maxHeight: 150 }}>
                {(scanRes.lines || []).slice(-20).map((line, i) => (
                  <div key={i} className="log-row">
                    <span>{line}</span>
                  </div>
                ))}
              </div>
            </>
          ) : (
            <div style={{ color: "var(--muted)", fontSize: 13 }}>
              Click Scan Journalctl to inspect recent live gateway/worker logs via SSM.
            </div>
          )}
        </div>
      </div>

      {/* 4x4 Cross-Region Drift & Sync Matrix */}
      <div className="card">
        <div className="card-header">
          <div>
            <h3 className="card-title">4×4 Cross-Region Service &amp; Manifest Parity Matrix</h3>
            <div className="card-sub">
              Verifies all 4 hospital EC2s run identical SSM manifest, deny-list SHA-256, and systemd health
            </div>
          </div>
          <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
            {syncData && (
              <span className={`badge ${allInSync ? "badge-ok" : "badge-warn"}`}>
                {allInSync ? "ALL 4 REGIONS IN SYNC" : "DRIFT DETECTED"}
              </span>
            )}
            <button type="button" className="btn" onClick={onRefreshSync}>
              Run Sync Audit
            </button>
          </div>
        </div>

        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Node (Region)</th>
                <th>etcd</th>
                <th>site-agent</th>
                <th>worker</th>
                <th>gateway</th>
                <th>SSM Manifest</th>
                <th>Deny-List Hash</th>
                <th>Releases</th>
              </tr>
            </thead>
            <tbody>
              {syncNodes.map((n) => (
                <tr key={n.node}>
                  <td>
                    <strong style={{ textTransform: "capitalize" }}>{n.node}</strong>
                    <div className="mono" style={{ fontSize: 11, color: "var(--muted)" }}>
                      {n.region}
                    </div>
                  </td>
                  {["medweave-etcd", "medweave-site-agent", "medweave-inference-worker", "medweave-inference"].map(
                    (svc) => {
                      const st = n.services?.[svc] || "unknown";
                      return (
                        <td key={svc}>
                          <span className={`badge ${st === "active" ? "badge-ok" : "badge-err"}`}>{st}</span>
                        </td>
                      );
                    }
                  )}
                  <td className="mono" style={{ fontSize: 11 }}>
                    v{n.ssm_manifest_version ?? "?"} • {(n.ssm_models || []).join(", ") || "—"}
                  </td>
                  <td className="mono" style={{ fontSize: 11 }}>
                    {n.ssm_deny_sha256 || "—"} ({n.ssm_deny_count ?? 0})
                  </td>
                  <td className="mono" style={{ fontSize: 11 }}>
                    {(n.installed_releases || []).join(", ") || "—"}
                  </td>
                </tr>
              ))}
              {!syncNodes.length && (
                <tr>
                  <td colSpan="8" style={{ color: "var(--muted)" }}>
                    Click Run Sync Audit to query all 4 EC2 nodes and SSM regions in parallel.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </div>

      {/* Device PKI & SSM Deny-List */}
      <div className="card">
        <div className="card-header">
          <div>
            <h3 className="card-title">Hospital Device PKI &amp; Real-Time 4-Region Revocation</h3>
            <div className="card-sub">
              Syncs SHA-256 fingerprints into SSM /medweave/serving/deny-list across Mumbai, Singapore, Tokyo &amp; Sydney
            </div>
          </div>
          <button type="button" className="btn" onClick={onRefreshPki}>
            Refresh PKI
          </button>
        </div>

        <form onSubmit={handleIssue} style={{ display: "flex", flexWrap: "wrap", gap: 10, alignItems: "end", marginBottom: 14 }}>
          <div className="field" style={{ minWidth: 160 }}>
            <label>Site SAN</label>
            <select value={newSite} onChange={(e) => setNewSite(e.target.value)}>
              <option value="inst-1">inst-1 (Mumbai)</option>
              <option value="inst-2">inst-2 (Singapore)</option>
              <option value="inst-3">inst-3 (Tokyo)</option>
              <option value="inst-4">inst-4 (Sydney)</option>
            </select>
          </div>
          <div className="field" style={{ minWidth: 230 }}>
            <label>New Device Common Name</label>
            <input
              value={newDevice}
              onChange={(e) => setNewDevice(e.target.value)}
              placeholder="e.g. scanner-03"
              required
            />
          </div>
          <button type="submit" className="btn btn-primary" disabled={pkiBusy || !pkiData?.can_issue}>
            {pkiData?.can_issue ? "Issue mTLS Device Cert" : "CA Key Unavailable Here"}
          </button>
        </form>

        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Device ID</th>
                <th>Hospital Site</th>
                <th>SHA-256 Fingerprint</th>
                <th>Expires</th>
                <th>SSM Status</th>
                <th>Action</th>
              </tr>
            </thead>
            <tbody>
              {devices.map((d) => (
                <tr key={d.fingerprint}>
                  <td className="mono" style={{ fontWeight: 600 }}>
                    {d.device_id}
                  </td>
                  <td className="mono">{d.site_id}</td>
                  <td className="mono" style={{ fontSize: 11 }}>
                    {d.fingerprint.slice(0, 24)}…
                  </td>
                  <td className="mono" style={{ fontSize: 11 }}>
                    {d.not_valid_after?.slice(0, 10)}
                  </td>
                  <td>
                    <span className={`badge ${d.revoked ? "badge-err" : "badge-ok"}`}>
                      {d.revoked ? "REVOKED" : "TRUSTED"}
                    </span>
                  </td>
                  <td>
                    <button
                      type="button"
                      className={`btn ${d.revoked ? "btn-emerald" : "btn-danger"}`}
                      disabled={pkiBusy}
                      onClick={async () => {
                        setPkiBusy(true);
                        try {
                          await onDenyAction(d.revoked ? "unblock" : "revoke", d.fingerprint);
                        } finally {
                          setPkiBusy(false);
                        }
                      }}
                    >
                      {d.revoked ? "Unblock Across 4 Regions" : "Revoke Everywhere"}
                    </button>
                  </td>
                </tr>
              ))}
              {denylist
                .filter((fp) => !devices.some((d) => d.fingerprint === fp))
                .map((fp) => (
                  <tr key={fp}>
                    <td className="mono">(external cert)</td>
                    <td>—</td>
                    <td className="mono" style={{ fontSize: 11 }}>
                      {fp}
                    </td>
                    <td>—</td>
                    <td>
                      <span className="badge badge-err">REVOKED</span>
                    </td>
                    <td>
                      <button
                        type="button"
                        className="btn btn-emerald"
                        onClick={() => onDenyAction("unblock", fp)}
                      >
                        Unblock
                      </button>
                    </td>
                  </tr>
                ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
