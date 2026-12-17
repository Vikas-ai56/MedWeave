const API_BASE = "";

async function request(path, options = {}) {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  const text = await res.text();
  let data = null;
  try {
    data = text ? JSON.parse(text) : null;
  } catch {
    data = { detail: text };
  }
  if (!res.ok) {
    throw new Error(data?.detail || `HTTP ${res.status}`);
  }
  return data;
}

export const api = {
  overview: () => request("/api/overview"),
  ec2States: () => request("/api/ec2/states"),
  ec2Power: (node, action) =>
    request("/api/ec2/power", { method: "POST", body: JSON.stringify({ node, action }) }),
  clusterMode: (mode) =>
    request("/api/cluster/mode", { method: "POST", body: JSON.stringify({ mode }) }),
  syncAudit: () => request("/api/sync"),
  gateways: () => request("/api/gateways"),
  trainingStatus: () => request("/api/training/status"),
  trainingStart: (params) =>
    request("/api/training/start", { method: "POST", body: JSON.stringify(params) }),
  trainingStop: () => request("/api/training/stop", { method: "POST" }),
  models: () => request("/api/models"),
  promoteModel: (payload) =>
    request("/api/models/promote", { method: "POST", body: JSON.stringify(payload) }),
  transitionModel: (payload) =>
    request("/api/models/transition", { method: "POST", body: JSON.stringify(payload) }),
  pki: () => request("/api/security/pki"),
  issueCert: (site_id, device_id) =>
    request("/api/security/issue", { method: "POST", body: JSON.stringify({ site_id, device_id }) }),
  denyList: (action, fingerprint) =>
    request("/api/security/denylist", { method: "POST", body: JSON.stringify({ action, fingerprint }) }),
  inferSample: (index) => request(`/api/infer/sample?index=${index}`),
  infer: (payload) =>
    request("/api/infer", { method: "POST", body: JSON.stringify(payload) }),
  inferBurst: (payload) =>
    request("/api/infer/burst", { method: "POST", body: JSON.stringify(payload) }),
  batchStart: (payload) =>
    request("/api/infer/batch", { method: "POST", body: JSON.stringify(payload) }),
  batchStatus: (jobId, rows = false) => request(`/api/infer/batch/${jobId}${rows ? "?rows=true" : ""}`),
  batchCancel: (jobId) => request(`/api/infer/batch/${jobId}/cancel`, { method: "POST" }),
  batchLatest: () => request("/api/infer/batch/latest"),
  durableStatus: () => request("/api/durable/status"),
  durableSubmit: (payload) =>
    request("/api/durable/submit", { method: "POST", body: JSON.stringify(payload) }),
  chaosInject: (node, target, action) =>
    request("/api/chaos/inject", { method: "POST", body: JSON.stringify({ node, target, action }) }),
  privacyScan: (node) => request(`/api/privacy/scan?node=${encodeURIComponent(node)}`),
};

export function connectEventSocket(onEvent, onStatus) {
  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  const url = `${proto}//${window.location.host}/ws`;
  let ws;
  let closed = false;
  let timer;

  function open() {
    if (closed) return;
    ws = new WebSocket(url);
    ws.onopen = () => onStatus(true);
    ws.onclose = () => {
      onStatus(false);
      if (!closed) {
        timer = setTimeout(open, 2000);
      }
    };
    ws.onerror = () => {
      onStatus(false);
    };
    ws.onmessage = (msg) => {
      try {
        const parsed = JSON.parse(msg.data);
        if (parsed.type === "init" && Array.isArray(parsed.events)) {
          parsed.events.forEach((ev) => onEvent(ev, true));
        } else if (parsed.type === "event" && parsed.event) {
          onEvent(parsed.event, false);
        }
      } catch {
        // ignore malformed frames
      }
    };
  }

  open();
  return () => {
    closed = true;
    clearTimeout(timer);
    if (ws) ws.close();
  };
}
