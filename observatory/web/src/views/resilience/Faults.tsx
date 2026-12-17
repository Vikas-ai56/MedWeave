import { useState } from "react";

import { ApiError, postJson } from "../../api/http";
import type { FaultEvent, FaultResult } from "../../api/types";
import { ErrorLine, Figure, Segmented } from "../../components/ui";
import { LabProvenance } from "../../components/lab";

type FaultName = "drop-reply" | "duplicate" | "delay" | "reorder" | "exhaust";

const FAULTS: Record<FaultName, { chip: string; title: string; body: string[] }> = {
  "drop-reply": {
    chip: "Drop reply",
    title: "A lost reply never means a second training step.",
    body: [
      "B's reply is dropped on purpose. A cannot tell whether B did the work, so it sends the exact same request again.",
      "B recognises the request, skips the work and sends back the answer it saved.",
    ],
  },
  duplicate: {
    chip: "Duplicate request",
    title: "A request that arrives twice is still trained once.",
    body: ["The network hands B the same request twice, back to back, as happens when a packet is retransmitted.", "B runs the step for the first copy and answers the second from memory."],
  },
  delay: {
    chip: "Delay",
    title: "A slow reply is not a reason to train again.",
    body: [
      "B's reply is held up for 1.5 seconds but A waits only one, so A asks again.",
      "B has already done the work and answers from memory. When the slow reply finally lands, nobody needs it.",
    ],
  },
  reorder: {
    chip: "Reorder",
    title: "An old request arriving late changes nothing.",
    body: [
      "A's backward request gets stuck. A resends it, B trains on the resend, and the conversation moves on.",
      "Then the stuck original shows up out of order. B sees it is old news and does not train on it again.",
    ],
  },
  exhaust: {
    chip: "Use up retries",
    title: "When every try fails, A stops and says it does not know.",
    body: [
      "Every reply for one step is lost. A tries three times, then reports the outcome as unknown: B may or may not have trained.",
      "It never guesses and never moves on to the next batch. Deciding what happens next is the coordinator's job.",
    ],
  },
};

type Tone = "good" | "bad" | "";
const step = (e: FaultEvent) => `${e.kind} step of batch ${e.sequence}`;

/** One plain sentence per injector trace event, in the order they happened. */
function sentence(e: FaultEvent, count: number, history: { replies: number; lateArrival: boolean }): [string, string, Tone] {
  if (e.type === "compute") return [`B runs the ${step(e)}`, `step ${count}`, "good"];
  const d = e.delivery ?? 1;
  if (e.direction === "request") {
    if (e.action === "drop") return ["A's request is lost before it reaches B", "lost", "bad"];
    if (e.action === "duplicate" && e.note.startsWith("copy")) return ["The second copy reaches B; B recognises it and answers from memory", "no new step", "good"];
    if (e.action === "duplicate") return ["The network delivers A's request twice", "duplicated", "bad"];
    if (e.action === "hold" && e.note === "held") return ["A's request gets stuck in the network", "held", "bad"];
    if (e.action === "hold") return ["The stuck original finally reaches B, after newer messages", "late", "bad"];
    return [d === 1 ? `A sends the ${step(e)} to B` : `A sends the identical request again (try ${d})`, `delivery ${d}`, ""];
  }
  if (e.action === "drop") return ["B's reply is dropped on purpose", "lost", "bad"];
  if (e.action === "delay") return ["B's reply is held up 1.5 s, longer than A waits", "slow", "bad"];
  if (e.note.startsWith("rejected")) return [`B turns the stale copy away (${e.note.replace("rejected: ", "")})`, "no new step", "good"];
  if (history.lateArrival) return ["B answers the stale copy from memory without training; A has already moved on", "no new step", "good"];
  if (history.replies > 0) return ["B recognises the repeat, skips the work and resends its saved reply", "no new step", "good"];
  return ["B's reply reaches A", "answered", ""];
}

function Trace({ result }: { result: FaultResult }) {
  let computed = 0;
  const history = { replies: 0, lateArrival: false };
  const rows = result.target.map((e) => {
    if (e.type === "compute") computed += 1;
    const row = sentence(e, computed, history);
    if (e.type === "message" && e.direction === "reply") history.replies += 1;
    if (e.type === "message" && e.direction === "request") history.lateArrival = e.note === "released";
    return row;
  });
  if (result.failure) rows.push([`A gives up after ${result.failure.sends} sends: "outcome unknown". It sent ${result.sent_after_failure ?? 0} messages after this step`, "stopped", "bad"]);
  return (
    <ol className="trace">
      {rows.map(([text, tag, tone], i) => (
        <li key={`${result.fault}-${i}`} data-tone={tone} style={{ animationDelay: `${i * 120}ms` }}>
          <span className="n mono">{i + 1}</span>
          <span>{text}</span>
          <span className="tag">{tag}</span>
        </li>
      ))}
    </ol>
  );
}

export default function Faults() {
  const [fault, setFault] = useState<FaultName>("drop-reply");
  const [results, setResults] = useState<Partial<Record<FaultName, FaultResult>>>({});
  const [running, setRunning] = useState<FaultName | null>(null);
  const [error, setError] = useState<string | null>(null);
  const result = results[fault];
  const copy = FAULTS[fault];

  const run = async (name: FaultName) => {
    setFault(name);
    setError(null);
    setRunning(name);
    try {
      const next = await postJson<FaultResult>(`/api/faults/${name}`, undefined, 300_000);
      setResults((old) => ({ ...old, [name]: next }));
    } catch (failure) {
      setError(failure instanceof ApiError ? failure.message : String(failure));
    } finally {
      setRunning(null);
    }
  };

  const verdict = !result ? null : result.failure ? "Stopped, nothing guessed" : result.equal ? "Equal to the no-fault run" : "Different from the no-fault run";

  return (
    <div className="stage">
      <header className="stage-head">
        <div className="row">
          <span className="label">Resilience › Message faults</span>
          <LabProvenance detail="A real five-batch turn through the production client, server and fault injector over mutual TLS" />
        </div>
        <h1>{copy.title}</h1>
        {copy.body.map((p) => (
          <p key={p} className="lede">
            {p}
          </p>
        ))}
      </header>

      <div className="row" style={{ flexWrap: "wrap", gap: 12 }}>
        <Segmented
          label="Fault"
          value={fault}
          onChange={setFault}
          options={(Object.keys(FAULTS) as FaultName[]).map((name) => ({ value: name, label: FAULTS[name].chip, disabled: Boolean(running) }))}
        />
        <button type="button" className="btn primary" disabled={Boolean(running)} onClick={() => run(fault)}>
          {running ? (
            <>
              <span className="spinner" /> Running
            </>
          ) : result ? (
            "Run again"
          ) : (
            "Run this fault"
          )}
        </button>
      </div>

      {running && (
        <p className="small muted">Running a real five-batch turn between A and B with this fault scheduled, and the same turn with no fault to compare against.</p>
      )}
      {error && (
        <ErrorLine>
          {error} The fault runs need the Observatory backend (<code>python -m observatory</code>); they do not need the lab.
        </ErrorLine>
      )}
      {result && (
        <>
          <div className="figures">
            <Figure value={result.deliveries} label={result.failure ? "tries" : "deliveries"} />
            <Figure value={result.training_steps} label="training steps on B" tone="ok" />
            <Figure value={verdict} label="Head, Tail and Backbone fingerprints" tone={result.failure ? "warn" : result.equal ? "ok" : "bad"} />
          </div>
          <Trace result={result} />
          <details className="record">
            <summary>Fingerprints after the turn</summary>
            <pre>
              {Object.keys(result.fingerprints)
                .map((k) => `${k.padEnd(9)} ${result.fingerprints[k]}\n${"reference".padEnd(9)} ${result.reference[k]}\n`)
                .join("\n")}
            </pre>
          </details>
          <p className="small faint">
            Each request carries task, attempt, batch number and a delivery count, so B can tell a repeat from new work. Rows are the fault injector's own
            trace of the {result.step ? `${result.step.kind} step of batch ${result.step.sequence}` : "targeted step"}, plus the moment B computed. Data: {result.data}.
          </p>
        </>
      )}
      {!result && !running && !error && (
        <p className="small muted">Nothing has run yet. Each run takes a few seconds and uses two local processes; nothing outside this machine is touched.</p>
      )}
    </div>
  );
}
