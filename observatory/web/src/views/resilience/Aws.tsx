import { cloudStatus, useCloud } from "../../api/cloud";
import type { CloudHost, CloudSnapshot } from "../../api/types";
import { Empty, ErrorLine, Figure, Provenance, Status, type Tone } from "../../components/ui";
import { site, siteByLetter } from "../../domain/sites";

const UNIT_ORDER = ["etcd", "site-agent", "inference-worker", "inference", "control-plane"];

/** etcd member names are hospital-a … hospital-d and witness-w; the page speaks in letters and cities. */
function memberCity(name?: string | null): string {
  const found = name ? siteByLetter(name.slice(-1).toUpperCase()) : undefined;
  return found ? `${found.letter} · ${found.city}` : (name ?? "—");
}

function unitTone(state: string): Tone {
  if (state === "active") return "ok";
  if (state === "activating" || state === "reloading") return "warn";
  if (state === "failed") return "bad";
  return "off";
}

function hostLine(host: CloudHost): [Tone, string] {
  if (host.ec2 !== "running") return ["off", `instance ${host.ec2 ?? "unknown"}`];
  if (host.reachable) return ["ok", "running · SSM answers"];
  return ["bad", `running · SSM ${host.error ?? "no answer"}`];
}

function HostCard({ host }: { host: CloudHost }) {
  const where = site(host.site);
  const [tone, line] = hostLine(host);
  const units = UNIT_ORDER.filter((u) => host.units[u] !== undefined && host.units[u] !== "inactive");
  const leads = Boolean(host.etcd.leader) && host.etcd.member === host.etcd.leader;
  return (
    <div className={`site-card${tone === "ok" ? "" : " down"}${leads ? " leads" : ""}`} style={{ ["--c" as string]: where?.color ?? "var(--faint)" }}>
      <div className="spread">
        <b>
          {where?.label ?? host.site} · {where?.city ?? host.region}
        </b>
        {leads && <span className="chip">Raft leader</span>}
      </div>
      <span className="small muted mono">{host.region}</span>
      <Status tone={tone}>{line}</Status>
      {host.etcd.answering ? (
        <span className="small mono">
          etcd {host.etcd.version} · term {host.etcd.raft_term} · index {host.etcd.raft_index} · {host.etcd.members} members
        </span>
      ) : (
        host.ec2 === "running" && <Status tone="bad">etcd not answering</Status>
      )}
      {units.length > 0 && (
        <ul className="unit-list" aria-label={`Services on ${where?.city ?? host.site}`}>
          {units.map((u) => (
            <li key={u}>
              <Status tone={unitTone(host.units[u]!)}>
                {u} <span className="faint">{host.units[u]}</span>
              </Status>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

function Live({ snap }: { snap: CloudSnapshot }) {
  const hosts = snap.hosts ?? [];
  const running = hosts.filter((h) => h.ec2 === "running").length;
  const answering = hosts.filter((h) => h.etcd.answering).length;
  const term = Math.max(0, ...hosts.map((h) => h.etcd.raft_term ?? 0));
  const seen = snap.leaders_seen ?? [];
  const split = seen.length > 1;
  const namespaces = snap.record?.namespaces ?? [];
  return (
    <div className="stack" style={{ gap: 20 }}>
      <div className="figures">
        <Figure value={`${running} / 5`} label="instances running" tone={running === 5 ? "ok" : running >= 3 ? "warn" : "bad"} />
        <Figure value={`${answering} / 5`} label="etcd voters answering" tone={answering >= 3 ? "ok" : "bad"} />
        <Figure
          value={split ? "split" : snap.leader ? memberCity(snap.leader) : "—"}
          label={split ? `hosts name different leaders: ${seen.map(memberCity).join(", ")}` : `Raft leader${term ? `, term ${term}` : ""}`}
          tone={split ? "warn" : undefined}
        />
        <Figure value={snap.hourly_usd != null ? `$${snap.hourly_usd.toFixed(2)}` : "—"} label="per hour while running (EC2 on-demand)" />
      </div>

      <section className="sites-grid" aria-label="AWS hosts">
        {hosts.map((h) => (
          <HostCard key={h.site} host={h} />
        ))}
      </section>

      <section className="stack" style={{ gap: 8 }}>
        <span className="label">Training record in the AWS etcd</span>
        {namespaces.length === 0 ? (
          <p className="small muted">No MedWeave keys in etcd yet.</p>
        ) : (
          <table className="table">
            <thead>
              <tr>
                <th>Namespace</th>
                <th>Epoch</th>
                <th>Coordinator</th>
                <th>Run</th>
                <th>Latest Backbone</th>
              </tr>
            </thead>
            <tbody>
              {namespaces.flatMap((ns) =>
                (ns.runs.length ? ns.runs : [{ run: "—", latest_version: null }]).map((r) => (
                  <tr key={`${ns.namespace}/${r.run}`}>
                    <td className="mono">{ns.namespace}</td>
                    <td className="mono">{ns.epoch ?? "—"}</td>
                    <td>{ns.coordinator ? memberCity(ns.coordinator) : <span className="muted">nobody holds the lease</span>}</td>
                    <td className="mono">{r.run}</td>
                    <td className="mono">{r.latest_version != null ? `v${r.latest_version}` : "—"}</td>
                  </tr>
                )),
              )}
            </tbody>
          </table>
        )}
      </section>

      {!namespaces.some((ns) => ns.coordinator) && (
        <div className="note">
          The servers are up but no training round is running, so no hospital holds the coordinator lease. This page only reads; starting a round on
          AWS is a separate, deliberate step.
        </div>
      )}
    </div>
  );
}

export default function Aws() {
  const snap = useCloud();
  const status = cloudStatus(snap);
  return (
    <div className="stage">
      <header className="stage-head">
        <div className="row">
          <span className="label">Resilience › AWS</span>
          {status === "live" ? (
            <Provenance kind="live-cloud" detail="Read by the backend over SSM every 15 seconds" />
          ) : status === "stale" ? (
            <Provenance kind="pending" detail="The last reading is more than a minute old" />
          ) : (
            <Provenance kind="offline" detail="The backend is not reading AWS" />
          )}
        </div>
        <h1>The same five sites, in five AWS regions.</h1>
        <p className="lede">
          Mumbai, Singapore, Tokyo and Sydney each run a hospital; Seoul runs the witness. The backend asks each host over AWS Systems Manager which
          services are up and what its etcd voter sees. Nothing here can start, stop or change a server.
        </p>
      </header>

      {status === "unknown" && <Empty title="Backend not reachable">Start the backend to read the AWS deployment.</Empty>}
      {status === "disabled" && (
        <Empty title="Cloud reading is off">
          The backend was started without <code>--cloud</code>. Restart it with <code>python -m observatory --cloud</code>. It reads AWS with the{" "}
          <code>medweave</code> profile (or <code>AWS_PROFILE</code>) on the server; no credential reaches the browser.
        </Empty>
      )}
      {status === "waiting" && (
        <div className="view-loading">
          <span className="spinner" /> First reading from AWS, usually under ten seconds
        </div>
      )}
      {status === "error" && <ErrorLine>The last AWS reading failed: {snap?.error}. The backend tries again every 15 seconds.</ErrorLine>}
      {snap && (status === "live" || status === "stale") && <Live snap={snap} />}
      {snap?.age_s != null && <p className="small faint">Read {Math.round(snap.age_s)} s ago. Instance ids, the account and addresses stay on the server.</p>}
    </div>
  );
}
