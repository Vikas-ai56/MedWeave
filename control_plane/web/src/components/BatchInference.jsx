import React, { useEffect, useMemo, useRef, useState } from "react";
import { api } from "../api.js";

const SITES = ["inst-1", "inst-2", "inst-3", "inst-4"];
const SOURCES = [
  ["pathmnist", "PathMNIST test set"],
  ["upload", "Image files"],
  ["npz", ".npz file"],
];
const CLASSES = [
  ["batch", "Batch"],
  ["routine", "Routine"],
  ["urgent", "Urgent"],
  ["mixed", "Mixed (20 / 30 / 50)"],
];
const FILTERS = [
  ["all", "All"],
  ["wrong", "Wrong"],
  ["low", "Low confidence"],
  ["missed", "Not answered"],
];
const LOW_CONFIDENCE = 0.5;
const SHOWN_ROWS = 200;
const POLL_MS = 600;
const NODE_SHADES = ["var(--ink)", "var(--stone-600)", "var(--stone-300)", "var(--orange)", "var(--faint)"];

function readFile(file, as) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = () => reject(reader.error);
    if (as === "text") reader.readAsText(file);
    else reader.readAsDataURL(file);
  });
}

function percent(part, whole) {
  return whole ? `${((100 * part) / whole).toFixed(part === whole ? 0 : 1)}%` : "—";
}

function ms(value) {
  return value == null ? "—" : value < 10 ? `${value.toFixed(1)} ms` : `${Math.round(value)} ms`;
}

function rate(value) {
  return value >= 100 ? Math.round(value).toLocaleString() : value.toFixed(1);
}

function bytes(value) {
  if (value >= 1e6) return `${(value / 1e6).toFixed(1)} MB`;
  if (value >= 1e3) return `${(value / 1e3).toFixed(1)} KB`;
  return `${value} B`;
}

function toCsv(rows) {
  const header = ["index", "name", "outcome", "prediction", "confidence", "truth", "correct", "asked_class", "served_class", "latency_ms", "node", "served_by", "forwarded", "attempts", "reason"];
  const escape = (value) => {
    const text = value == null ? "" : String(value);
    return /[",\n]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text;
  };
  return [header.join(","), ...rows.map((row) => header.map((key) => escape(row[key])).join(","))].join("\n");
}

export default function BatchInference({ activeModels, notify }) {
  const modelNames = Object.keys(activeModels || {});
  const [source, setSource] = useState("pathmnist");
  const [start, setStart] = useState(0);
  const [count, setCount] = useState(200);
  const [uploads, setUploads] = useState([]);
  const [labelsCsv, setLabelsCsv] = useState(null);
  const [npz, setNpz] = useState(null);
  const [siteId, setSiteId] = useState("inst-1");
  const [modelName, setModelName] = useState(modelNames[0] || "pathcnn");
  const [requestClass, setRequestClass] = useState("batch");
  const [concurrency, setConcurrency] = useState(8);
  const [job, setJob] = useState(null);
  const [busy, setBusy] = useState(false);
  const [filter, setFilter] = useState("all");
  const polling = useRef(null);

  useEffect(() => {
    if (modelNames.length && !modelNames.includes(modelName)) setModelName(modelNames[0]);
  }, [modelNames.join(",")]);

  useEffect(() => {
    api
      .batchLatest()
      .then((res) => res?.job && follow(res.job))
      .catch(() => {});
    return () => clearTimeout(polling.current);
  }, []);

  function follow(snapshot) {
    clearTimeout(polling.current);
    setJob(snapshot);
    if (snapshot.status === "running") {
      polling.current = setTimeout(() => {
        api
          .batchStatus(snapshot.job_id)
          .then(follow)
          .catch((err) => notify(`Batch status: ${err.message}`, true));
      }, POLL_MS);
    } else if (!snapshot.rows && snapshot.status !== "failed") {
      api
        .batchStatus(snapshot.job_id, true)
        .then(setJob)
        .catch((err) => notify(`Batch results: ${err.message}`, true));
    }
  }

  async function chooseImages(event) {
    const files = Array.from(event.target.files || []);
    setUploads(await Promise.all(files.map(async (file) => ({ name: file.name, data: await readFile(file) }))));
  }

  async function chooseLabels(event) {
    const file = event.target.files?.[0];
    setLabelsCsv(file ? await readFile(file, "text") : null);
  }

  async function chooseNpz(event) {
    const file = event.target.files?.[0];
    setNpz(file ? await readFile(file) : null);
  }

  async function run() {
    setBusy(true);
    setFilter("all");
    try {
      const snapshot = await api.batchStart({
        site_id: siteId,
        model_name: modelName,
        request_class: requestClass,
        concurrency: Number(concurrency),
        source,
        start: Number(start),
        count: Number(count),
        images: source === "upload" ? uploads : [],
        labels_csv: source === "upload" ? labelsCsv : null,
        npz_b64: source === "npz" ? npz : null,
      });
      follow(snapshot);
    } catch (err) {
      notify(`Batch inference: ${err.message}`, true);
    } finally {
      setBusy(false);
    }
  }

  async function cancel() {
    try {
      follow(await api.batchCancel(job.job_id));
    } catch (err) {
      notify(`Cancel: ${err.message}`, true);
    }
  }

  function download() {
    const blob = new Blob([toCsv(job.rows || [])], { type: "text/csv" });
    const link = document.createElement("a");
    link.href = URL.createObjectURL(blob);
    link.download = `medweave-batch-${job.job_id}.csv`;
    link.click();
    URL.revokeObjectURL(link.href);
  }

  const running = job?.status === "running";
  const ready =
    !busy && !running && (source === "pathmnist" || (source === "upload" ? uploads.length > 0 : Boolean(npz)));

  return (
    <div className="card">
      <div className="card-header">
        <div>
          <h3 className="card-title">Batch inference</h3>
          <div className="card-sub">
            Many images through the split chain, every prediction kept. Each image is its own request; only cut tensors
            leave the hospital PC.
          </div>
        </div>
        {job && <StatusBadge job={job} />}
      </div>

      <div className="form-grid">
        <div className="field">
          <label>Images from</label>
          <select value={source} onChange={(e) => setSource(e.target.value)}>
            {SOURCES.map(([id, label]) => (
              <option key={id} value={id}>
                {label}
              </option>
            ))}
          </select>
        </div>
        {source !== "upload" && (
          <>
            <div className="field">
              <label>First image</label>
              <input type="number" min="0" value={start} onChange={(e) => setStart(e.target.value)} />
            </div>
            <div className="field">
              <label>How many (max 1000)</label>
              <input type="number" min="1" max="1000" value={count} onChange={(e) => setCount(e.target.value)} />
            </div>
          </>
        )}
        <div className="field">
          <label>Hospital</label>
          <select value={siteId} onChange={(e) => setSiteId(e.target.value)}>
            {SITES.map((site) => (
              <option key={site} value={site}>
                {site}
              </option>
            ))}
          </select>
        </div>
        <div className="field">
          <label>Model</label>
          <select value={modelName} onChange={(e) => setModelName(e.target.value)}>
            {(modelNames.length ? modelNames : ["pathcnn"]).map((name) => (
              <option key={name} value={name}>
                {name}
              </option>
            ))}
          </select>
        </div>
        <div className="field">
          <label>Request class</label>
          <select value={requestClass} onChange={(e) => setRequestClass(e.target.value)}>
            {CLASSES.map(([id, label]) => (
              <option key={id} value={id}>
                {label}
              </option>
            ))}
          </select>
        </div>
        <div className="field">
          <label>In flight at once</label>
          <input type="number" min="1" max="16" value={concurrency} onChange={(e) => setConcurrency(e.target.value)} />
        </div>
      </div>

      {source === "upload" && (
        <div className="batch-files">
          <div className="field">
            <label>Images</label>
            <input type="file" accept="image/*" multiple onChange={chooseImages} />
            <div className="hint">{uploads.length ? `${uploads.length} chosen` : "PNG or JPEG, resized to 28×28 RGB"}</div>
          </div>
          <div className="field">
            <label>True labels (optional)</label>
            <input type="file" accept=".csv,text/csv" onChange={chooseLabels} />
            <div className="hint">CSV rows of file name, label; the label is a class number or name</div>
          </div>
        </div>
      )}
      {source === "npz" && (
        <div className="batch-files">
          <div className="field">
            <label>.npz file</label>
            <input type="file" accept=".npz" onChange={chooseNpz} />
            <div className="hint">test_images or images [N, H, W, 3]; test_labels or labels optional</div>
          </div>
        </div>
      )}

      <div className="batch-actions">
        <button type="button" className="btn btn-primary" disabled={!ready} onClick={run}>
          {busy ? "Starting…" : "Run batch"}
        </button>
        {running && (
          <button type="button" className="btn btn-danger" onClick={cancel}>
            Cancel
          </button>
        )}
        {job?.rows && (
          <button type="button" className="btn" onClick={download}>
            Download CSV
          </button>
        )}
      </div>

      {job && <Progress job={job} />}
      {job?.status === "failed" && <div className="batch-error">{job.error}</div>}
      {job?.metrics && <Results job={job} filter={filter} onFilter={setFilter} />}
    </div>
  );
}

function StatusBadge({ job }) {
  const tone = { running: "badge-warn", done: "badge-ok", cancelled: "badge-info", failed: "badge-err" }[job.status];
  return <span className={`badge ${tone}`}>{job.status}</span>;
}

function Progress({ job }) {
  const { done, answered, not_answered: missed, labelled, correct } = job.progress;
  const elapsed = ((job.finished_at || Date.now() / 1000) - job.started_at).toFixed(1);
  return (
    <div className="batch-progress">
      <div className="batch-progress-track">
        <div className="batch-progress-answered" style={{ width: percent(answered, job.total) }} />
        <div className="batch-progress-missed" style={{ width: percent(missed, job.total) }} />
      </div>
      <div className="batch-progress-text">
        <span>
          <strong>{done}</strong> of {job.total} images
        </span>
        <span>{answered} answered</span>
        {missed > 0 && <span className="text-err">{missed} not answered</span>}
        {labelled > 0 && <span>accuracy so far {percent(correct, labelled)}</span>}
        <span>{elapsed} s</span>
        <span className="muted">
          {job.source} · {job.site_id} · release {job.release_id.slice(0, 12)}
        </span>
      </div>
    </div>
  );
}

function Results({ job, filter, onFilter }) {
  const metrics = job.metrics;
  return (
    <div className="batch-results">
      <section>
        <p className="section-label">Timing</p>
        <div className="kpis">
          <Kpi label="Images" value={metrics.total} />
          <Kpi label="Answered" value={percent(metrics.answered, metrics.total)} />
          <Kpi label="Images per second" value={rate(metrics.images_per_s)} />
          <Kpi label="p50" value={ms(metrics.latency.p50_ms)} />
          <Kpi label="p95" value={ms(metrics.latency.p95_ms)} />
        </div>
        <TimingRows byClass={metrics.by_class} />
        <ServedBy servedBy={metrics.served_by} answered={metrics.answered} forwarded={metrics.forwarded} />
        <p className="batch-note">
          Kept on the PC: {bytes(metrics.image_bytes_kept)} of images · for answered images, cut tensors sent{" "}
          {bytes(metrics.tensor_bytes_sent)} and features received {bytes(metrics.tensor_bytes_received)} ·{" "}
          {metrics.elapsed_s} s in all
          {metrics.refused + metrics.unanswered + metrics.failed + metrics.skipped > 0 &&
            ` · refused ${metrics.refused}, unanswered ${metrics.unanswered}, failed ${metrics.failed}, skipped ${metrics.skipped}`}
        </p>
      </section>

      <section>
        <p className="section-label">Predictions</p>
        <PredictionBars predictions={metrics.predictions} answered={metrics.answered} />
        <p className="batch-note">
          Mean confidence {metrics.mean_confidence != null ? percent(metrics.mean_confidence, 1) : "—"} ·{" "}
          {metrics.low_confidence} answers below {LOW_CONFIDENCE * 100}% confidence
        </p>
      </section>

      {metrics.quality && (
        <section>
          <p className="section-label">Quality against the true labels</p>
          <div className="kpis">
            <Kpi label="Accuracy" value={percent(metrics.quality.correct, metrics.quality.labelled)} accent />
            <Kpi label="Balanced accuracy" value={percent(metrics.quality.balanced_accuracy, 1)} />
            <Kpi label="Labelled and answered" value={metrics.quality.labelled} />
          </div>
          <div className="quality-grid">
            <ClassScores classes={metrics.quality.classes} />
            <Confusion matrix={metrics.quality.confusion} names={job.class_names} />
          </div>
        </section>
      )}

      {job.rows && <Review rows={job.rows} />}
      {job.rows && <RowsTable rows={job.rows} filter={filter} onFilter={onFilter} />}
    </div>
  );
}

function Kpi({ label, value, accent }) {
  return (
    <div className={`kpi ${accent ? "kpi-accent" : ""}`}>
      <div className="kpi-label">{label}</div>
      <div className="kpi-value">{value}</div>
    </div>
  );
}

function TimingRows({ byClass }) {
  const entries = Object.entries(byClass);
  const scale = Math.max(1, ...entries.map(([, timing]) => timing.latency.p95_ms || 0)) * 1.08;
  const at = (value) => `${(100 * (value || 0)) / scale}%`;
  return (
    <div className="timing">
      <div className="timing-head">
        <span>Class</span>
        <span>Answered</span>
        <span>Latency, same scale (0 – {ms(scale)}): fastest to p95, dot at p50</span>
        <span />
      </div>
      {entries.map(([name, timing]) => (
        <div className="timing-row" key={name}>
          <span className="timing-name">{name}</span>
          <span className="timing-answered">
            <span className="mini-track">
              <span className="mini-fill" style={{ width: percent(timing.answered, timing.asked) }} />
            </span>
            {percent(timing.answered, timing.asked)}
          </span>
          <span className="whisker">
            {timing.latency.count > 0 && (
              <>
                <span
                  className="whisker-line"
                  style={{ left: at(timing.latency.min_ms), width: `calc(${at(timing.latency.p95_ms)} - ${at(timing.latency.min_ms)})` }}
                />
                <span className="whisker-dot" style={{ left: at(timing.latency.p50_ms) }} />
              </>
            )}
          </span>
          <span className="timing-values">
            p50 {ms(timing.latency.p50_ms)} · p95 {ms(timing.latency.p95_ms)}
          </span>
        </div>
      ))}
    </div>
  );
}

function ServedBy({ servedBy, answered, forwarded }) {
  const entries = Object.entries(servedBy).sort((a, b) => b[1] - a[1]);
  if (!entries.length) return null;
  return (
    <div className="served-by">
      <span className="timing-label">Served by</span>
      <span className="stack-bar">
        {entries.map(([node, count], index) => (
          <span
            key={node}
            title={`${node}: ${count}`}
            style={{ width: percent(count, answered), background: NODE_SHADES[index % NODE_SHADES.length] }}
          />
        ))}
      </span>
      <span className="served-legend">
        {entries.map(([node, count], index) => (
          <span key={node}>
            <i style={{ background: NODE_SHADES[index % NODE_SHADES.length] }} />
            {node} {percent(count, answered)}
          </span>
        ))}
        {forwarded > 0 && <span className="muted">{forwarded} handed to a neighbour</span>}
      </span>
    </div>
  );
}

function PredictionBars({ predictions, answered }) {
  const peak = Math.max(1, ...Object.values(predictions));
  return (
    <div className="class-bars">
      {Object.entries(predictions).map(([name, count]) => (
        <div className="class-bar" key={name}>
          <span className="class-name" title={name}>
            {name}
          </span>
          <span className="mini-track wide">
            <span className="mini-fill" style={{ width: `${(100 * count) / peak}%` }} />
          </span>
          <span className="class-count">
            {count} <span className="muted">{percent(count, answered)}</span>
          </span>
        </div>
      ))}
    </div>
  );
}

function ClassScores({ classes }) {
  return (
    <div className="class-bars">
      <div className="class-bar class-bar-head">
        <span>True class</span>
        <span>Recall (found of all that were this class)</span>
        <span>Precision</span>
      </div>
      {classes.map((score) => (
        <div className="class-bar" key={score.name}>
          <span className="class-name" title={score.name}>
            {score.name} <span className="muted">({score.support})</span>
          </span>
          <span className="mini-track wide">
            {score.recall != null && <span className="mini-fill ok" style={{ width: `${100 * score.recall}%` }} />}
          </span>
          <span className="class-count">
            {score.recall != null ? percent(score.recall, 1) : "—"}
            <span className="muted"> · {score.precision != null ? percent(score.precision, 1) : "—"}</span>
          </span>
        </div>
      ))}
    </div>
  );
}

function Confusion({ matrix, names }) {
  return (
    <div className="confusion">
      <div className="confusion-title">Confusion matrix · rows are the true class, columns the prediction</div>
      <table>
        <thead>
          <tr>
            <th />
            {names.map((_, column) => (
              <th key={column} title={names[column]}>
                {column}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {matrix.map((row, truth) => {
            const total = row.reduce((sum, value) => sum + value, 0);
            return (
              <tr key={truth}>
                <th title={names[truth]}>
                  {truth} <span className="confusion-name">{names[truth]}</span>
                </th>
                {row.map((value, predicted) => {
                  const share = total ? value / total : 0;
                  const tint = predicted === truth ? "var(--ok)" : "var(--orange)";
                  return (
                    <td
                      key={predicted}
                      title={`${names[truth]} → ${names[predicted]}: ${value}`}
                      style={{
                        background: value ? `color-mix(in srgb, ${tint} ${Math.round(12 + 78 * share)}%, white)` : undefined,
                        color: share > 0.5 ? "var(--paper)" : undefined,
                      }}
                    >
                      {value || ""}
                    </td>
                  );
                })}
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

function Review({ rows }) {
  const flagged = useMemo(
    () =>
      rows
        .filter((row) => row.correct === false || (row.outcome === "answered" && row.confidence < LOW_CONFIDENCE))
        .slice(0, 24),
    [rows]
  );
  if (!flagged.length) return null;
  return (
    <section>
      <p className="section-label">Worth a look · wrong or below {LOW_CONFIDENCE * 100}% confidence</p>
      <div className="thumbs">
        {flagged.map((row) => (
          <figure key={row.index} className={row.correct === false ? "wrong" : ""}>
            <img src={row.thumbnail} alt={row.name} />
            <figcaption>
              <b>{row.prediction}</b> {percent(row.confidence, 1)}
              {row.truth && <span>true: {row.truth}</span>}
            </figcaption>
          </figure>
        ))}
      </div>
    </section>
  );
}

function RowsTable({ rows, filter, onFilter }) {
  const chosen = rows.filter(
    (row) =>
      filter === "all" ||
      (filter === "wrong" && row.correct === false) ||
      (filter === "low" && row.outcome === "answered" && row.confidence < LOW_CONFIDENCE) ||
      (filter === "missed" && row.outcome !== "answered")
  );
  return (
    <section>
      <div className="rows-head">
        <p className="section-label">Every image</p>
        <div className="chips">
          {FILTERS.map(([id, label]) => (
            <button key={id} type="button" className={`chip ${filter === id ? "on" : ""}`} onClick={() => onFilter(id)}>
              {label}
            </button>
          ))}
        </div>
      </div>
      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th />
              <th>Image</th>
              <th>Prediction</th>
              <th>Confidence</th>
              <th>True class</th>
              <th>Class asked → served</th>
              <th>Latency</th>
              <th>Served by</th>
            </tr>
          </thead>
          <tbody>
            {chosen.slice(0, SHOWN_ROWS).map((row) => (
              <tr key={row.index}>
                <td>
                  <img className="row-thumb" src={row.thumbnail} alt={row.name} />
                </td>
                <td className="mono">{row.name}</td>
                <td>{row.outcome === "answered" ? row.prediction : <span className="text-err">{row.outcome}: {row.reason}</span>}</td>
                <td className="mono">{row.confidence != null ? percent(row.confidence, 1) : "—"}</td>
                <td>
                  {row.truth ?? "—"}{" "}
                  {row.correct === true && <span className="text-ok">✓</span>}
                  {row.correct === false && <span className="text-err">✗</span>}
                </td>
                <td className="mono">
                  {row.asked_class}
                  {row.served_class && row.served_class !== row.asked_class ? ` → ${row.served_class}` : ""}
                </td>
                <td className="mono">{ms(row.latency_ms)}</td>
                <td className="mono">
                  {row.served_by || "—"}
                  {row.forwarded ? ` (via ${row.node})` : ""}
                </td>
              </tr>
            ))}
            {!chosen.length && (
              <tr>
                <td colSpan="8" className="muted">
                  No images match this filter.
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
      {chosen.length > SHOWN_ROWS && (
        <p className="batch-note">
          Showing the first {SHOWN_ROWS} of {chosen.length}; the CSV has every row.
        </p>
      )}
    </section>
  );
}
