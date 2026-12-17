import React, { useCallback, useEffect, useState } from "react";
import { api, connectEventSocket } from "./api.js";
import ChaosSecurityPanel from "./components/ChaosSecurityPanel.jsx";
import BatchInference from "./components/BatchInference.jsx";
import InferencePanel from "./components/InferencePanel.jsx";
import ModelsPanel from "./components/ModelsPanel.jsx";
import PowerBar from "./components/PowerBar.jsx";
import TopologyMap from "./components/TopologyMap.jsx";
import TrainingPanel from "./components/TrainingPanel.jsx";

const TABS = [
  { id: "topology", label: "1. Live 4-Country Topology" },
  { id: "training", label: "2. Federated Training & etcd" },
  { id: "models", label: "3. Model Versioning & Registry" },
  { id: "inference", label: "4. Distributed Inference & Burst" },
  { id: "security", label: "5. Chaos, Privacy & Sync Audit" },
];

export default function App() {
  const [tab, setTab] = useState("topology");
  const [overview, setOverview] = useState(null);
  const [gateways, setGateways] = useState(null);
  const [training, setTraining] = useState(null);
  const [models, setModels] = useState(null);
  const [syncData, setSyncData] = useState(null);
  const [pkiData, setPkiData] = useState(null);
  const [durableData, setDurableData] = useState(null);

  const [wsConnected, setWsConnected] = useState(false);
  const [events, setEvents] = useState([]);
  const [animations, setAnimations] = useState([]);
  const [latencyHistory, setLatencyHistory] = useState([]);
  const [toast, setToast] = useState(null);

  const notify = useCallback((message, isError = false) => {
    setToast({ message, isError, id: Date.now() });
    setTimeout(() => {
      setToast((cur) => (cur && Date.now() - cur.id >= 4200 ? null : cur));
    }, 4400);
  }, []);

  const spawnAnim = useCallback((anim) => {
    const id = `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
    setAnimations((prev) => [...prev.slice(-24), { ...anim, id }]);
    setTimeout(() => {
      setAnimations((prev) => prev.filter((item) => item.id !== id));
    }, 1450);
  }, []);

  const refreshCore = useCallback(async () => {
    try {
      const [ov, gw] = await Promise.all([api.overview(), api.gateways()]);
      setOverview(ov);
      setGateways(gw);
    } catch (err) {
      notify(err.message, true);
    }
  }, [notify]);

  const refreshModels = useCallback(async () => {
    try {
      setModels(await api.models());
    } catch (err) {
      notify(err.message, true);
    }
  }, [notify]);

  const refreshTraining = useCallback(async () => {
    try {
      setTraining(await api.trainingStatus());
    } catch (err) {
      notify(err.message, true);
    }
  }, [notify]);

  const refreshSync = useCallback(async () => {
    try {
      setSyncData(await api.syncAudit());
    } catch (err) {
      notify(err.message, true);
    }
  }, [notify]);

  const refreshPki = useCallback(async () => {
    try {
      setPkiData(await api.pki());
    } catch (err) {
      notify(err.message, true);
    }
  }, [notify]);

  const refreshDurable = useCallback(async () => {
    try {
      setDurableData(await api.durableStatus());
    } catch (err) {
      notify(err.message, true);
    }
  }, [notify]);

  useEffect(() => {
    refreshCore();
    refreshModels();
    refreshTraining();
    refreshDurable();
    const timer = setInterval(() => {
      api.gateways().then(setGateways).catch(() => {});
    }, 6000);
    return () => clearInterval(timer);
  }, [refreshCore, refreshModels, refreshTraining, refreshDurable]);

  useEffect(() => {
    if (tab === "security") {
      if (!syncData) refreshSync();
      if (!pkiData) refreshPki();
    } else if (tab === "training") {
      refreshTraining();
    } else if (tab === "models") {
      refreshModels();
    }
  }, [tab]);

  useEffect(() => {
    return connectEventSocket(
      (ev, isInit) => {
        setEvents((prev) => {
          if (prev.some((x) => x.seq === ev.seq)) return prev;
          return [ev, ...prev].slice(0, 120);
        });

        if (isInit) return;

        if (ev.kind === "inference_packet") {
          spawnAnim({
            fromSite: ev.source || ev.site,
            toSite: ev.served_by || ev.entry_node || ev.source,
            kind: ev.forwarded ? "failover" : "infer",
            label: `${ev.model} ${ev.total_ms}ms`,
          });
          setLatencyHistory((prev) => [
            ...prev.slice(-39),
            { ms: ev.total_ms, failover: Boolean(ev.forwarded), site: ev.site },
          ]);
        } else if (ev.kind === "burst_complete") {
          spawnAnim({
            fromSite: ev.target_node || "mumbai",
            toSite: ev.target_node || "mumbai",
            kind: "infer",
            label: `${ev.throughput_rps} req/s`,
          });
          if (ev.p50_ms != null) {
            setLatencyHistory((prev) => [
              ...prev.slice(-39),
              { ms: ev.p50_ms, failover: false, site: ev.target_node },
            ]);
          }
        } else if (ev.kind === "packet_flow") {
          const animKind =
            ev.flow_type === "s3_replicate"
              ? "s3"
              : ev.flow_type?.startsWith("training")
              ? "training"
              : "infer";
          spawnAnim({
            fromSite: ev.from_site,
            toSite: ev.to_site,
            kind: animKind,
            label: ev.round ? `R${ev.round}` : "",
          });
        } else if (ev.kind === "s3_replicate") {
          spawnAnim({
            fromSite: "inst-1",
            toSite: ev.site_id || ev.node,
            kind: "s3",
            label: "S3 Sync",
          });
        } else if (ev.kind === "chaos_inject") {
          spawnAnim({
            fromSite: ev.node,
            toSite: ev.node,
            kind: "chaos",
            label: `${ev.target}:${ev.action}`,
          });
          api.gateways().then(setGateways).catch(() => {});
        } else if (ev.kind === "training_progress" || ev.kind === "training_finished") {
          setTraining((prev) => (prev ? { ...prev, active: ev.run, running: ev.kind === "training_progress" } : prev));
        } else if (ev.kind === "registry_updated") {
          refreshModels();
        } else if (ev.kind === "security_event") {
          refreshPki();
        }
      },
      setWsConnected
    );
  }, [spawnAnim, refreshModels, refreshPki]);

  async function runWithToast(label, fn) {
    try {
      const res = await fn();
      notify(`${label} succeeded`);
      return res;
    } catch (err) {
      notify(`${label}: ${err.message}`, true);
      throw err;
    }
  }

  return (
    <div className="app-shell">
      <PowerBar
        ec2Data={overview?.ec2}
        wsConnected={wsConnected}
        inVpc={overview?.in_vpc}
        onPowerNode={(node, action) =>
          runWithToast(`EC2 ${action} (${node})`, async () => {
            await api.ec2Power(node, action);
            await refreshCore();
          })
        }
        onClusterMode={(mode) =>
          runWithToast(`Cluster mode -> ${mode}`, async () => {
            await api.clusterMode(mode);
            await refreshCore();
          })
        }
        onRefresh={() => {
          refreshCore();
          refreshModels();
          refreshTraining();
          notify("Refreshed live cluster state");
        }}
      />

      <nav className="nav-tabs" aria-label="Control Plane Sections">
        {TABS.map((t) => (
          <button
            key={t.id}
            type="button"
            className={`nav-tab ${tab === t.id ? "active" : ""}`}
            onClick={() => setTab(t.id)}
          >
            {t.label}
          </button>
        ))}
      </nav>

      {tab === "topology" && (
        <TopologyMap
          ec2Data={overview?.ec2}
          gatewaysData={gateways}
          animations={animations}
          events={events}
          latencyHistory={latencyHistory}
        />
      )}

      {tab === "training" && (
        <TrainingPanel
          data={training}
          onRefresh={refreshTraining}
          onStart={(params) =>
            runWithToast("Start FL training", async () => {
              await api.trainingStart(params);
              await refreshTraining();
            })
          }
          onStop={() =>
            runWithToast("Stop FL training", async () => {
              await api.trainingStop();
              await refreshTraining();
            })
          }
        />
      )}

      {tab === "models" && (
        <ModelsPanel
          data={models}
          onRefresh={refreshModels}
          onPromote={(payload) =>
            runWithToast(`Promote ${payload.model_name}`, async () => {
              await api.promoteModel(payload);
              await refreshModels();
            })
          }
          onTransition={(payload) =>
            runWithToast(`Model ${payload.action}`, async () => {
              await api.transitionModel(payload);
              await refreshModels();
            })
          }
        />
      )}

      {tab === "inference" && (
        <InferencePanel
          activeModels={models?.active}
          batchPanel={<BatchInference activeModels={models?.active} notify={notify} />}
          durableData={durableData}
          onRefreshDurable={refreshDurable}
          onInferResult={(payload) => runWithToast("Distributed Inference", () => api.infer(payload))}
          onBurstResult={(payload) => runWithToast("Live Burst Benchmark", () => api.inferBurst(payload))}
          onDurableSubmit={(payload) =>
            runWithToast("Durable Queue Batch", async () => {
              const res = await api.durableSubmit(payload);
              await refreshDurable();
              return res;
            })
          }
        />
      )}

      {tab === "security" && (
        <ChaosSecurityPanel
          syncData={syncData}
          pkiData={pkiData}
          onRefreshSync={() => runWithToast("4x4 Sync Audit", refreshSync)}
          onRefreshPki={refreshPki}
          onChaos={(node, target, action) =>
            runWithToast(`Chaos ${target} ${action} on ${node}`, () => api.chaosInject(node, target, action))
          }
          onIssueCert={(siteId, deviceId) =>
            runWithToast(`Issue cert ${deviceId}`, async () => {
              const res = await api.issueCert(siteId, deviceId);
              await refreshPki();
              return res;
            })
          }
          onDenyAction={(action, fp) =>
            runWithToast(`Deny-list ${action}`, async () => {
              await api.denyList(action, fp);
              await refreshPki();
            })
          }
          onPrivacyScan={(node) => api.privacyScan(node)}
        />
      )}

      {toast && <div className={`toast ${toast.isError ? "toast-err" : ""}`}>{toast.message}</div>}
    </div>
  );
}
