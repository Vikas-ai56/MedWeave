import { useEffect, useState } from "react";

import { post } from "../api.jsx";
import { Screen, Stat } from "../components/Frame.jsx";

const FAULTS = {
  "drop-reply": {
    chip: "Drop reply",
    title: "A lost reply never means a second training step.",
    body: [
      "We drop B's reply on purpose. A can't tell whether B did the work, so it sends the exact same request again.",
      "B recognises the request, skips the work, and sends back the answer it saved.",
    ],
    watch: "two deliveries but only one training step.",
  },
  duplicate: {
    chip: "Duplicate request",
    title: "A request that arrives twice is still trained once.",
    body: [
      "The network hands B the same request twice, back to back. That happens in real networks when a packet is retransmitted.",
      "B runs the step for the first copy and answers the second one from memory.",
    ],
    watch: "two arrivals, one training step.",
  },
  delay: {
    chip: "Delay",
    title: "A slow reply is not a reason to train again.",
    body: [
      "B's reply is held up for 1.5 seconds, but A only waits one second, so A gives up on it and asks again.",
      "B has already done the work, so it answers the second ask from memory. When the slow reply finally lands, nobody needs it.",
    ],
    watch: "A asking twice while B trains once.",
  },
  reorder: {
    chip: "Reorder",
    title: "An old request arriving late changes nothing.",
    body: [
      "A's backward request gets stuck in the network. A resends it, B trains on the resend, and the conversation moves on to the next batch.",
      "Then the stuck original finally shows up, out of order. B sees it is old news and does not train on it again.",
    ],
    watch: "the late arrival at the end, and still one training step.",
  },
  exhaust: {
    chip: "Use up retries",
    title: "When every try fails, A stops and says it doesn't know.",
    body: [
      "Every reply for one step is lost. A tries three times, then stops and reports the outcome as unknown: B may or may not have trained.",
      "It never guesses and never moves on to the next batch. Deciding what happens next is the coordinator's job (screen 6 shows how that stays safe).",
    ],
    watch: "the third failed try, and nothing sent after it.",
  },
};

const BATCH = (e) => `${e.kind} step of batch ${e.sequence}`;

function sentence(event, count, history) {
  if (event.type === "compute") return [`B runs the ${BATCH(event)}`, `step ${count}`, "good"];
  const d = event.delivery;
  if (event.direction === "request") {
    if (event.action === "drop") return ["A's request is lost before it reaches B", "lost", "bad"];
    if (event.action === "duplicate" && event.note.startsWith("copy")) return ["The second copy reaches B; B recognises it and answers from memory", "no new step", "good"];
    if (event.action === "duplicate") return ["The network delivers A's request twice", "duplicated", "bad"];
    if (event.action === "hold" && event.note === "held") return ["A's request gets stuck in the network", "held", "bad"];
    if (event.action === "hold") return ["The stuck original finally reaches B, after newer messages", "late", "bad"];
    return [d === 1 ? `A sends the ${BATCH(event)} to B` : `A sends the identical request again (try ${d})`, `delivery ${d}`, ""];
  }
  if (event.action === "drop") return ["B's reply is dropped on purpose", "lost", "bad"];
  if (event.action === "delay") return ["B's reply is held up 1.5 s, longer than A waits", "slow", "bad"];
  if (event.note.startsWith("rejected")) return [`B turns the stale copy away (${event.note.replace("rejected: ", "")})`, "no new step", "good"];
  if (history.lateArrival) return ["B answers the stale copy from memory without training; A has already moved on", "no new step", "good"];
  if (history.replies > 0) return ["B recognises the repeat, skips the work and resends its saved reply", "no new step", "good"];
  return ["B's reply reaches A", "answered", ""];
}

function Steps({ result }) {
  let computed = 0;
  const history = { replies: 0, lateArrival: false }; // what B has already answered for this step
  const rows = result.target.map((event) => {
    if (event.type === "compute") computed += 1;
    const row = sentence(event, computed, history);
    if (event.type === "message" && event.direction === "reply") history.replies += 1;
    if (event.type === "message" && event.direction === "request") history.lateArrival = event.note === "released";
    return row;
  });
  if (result.failure) {
    rows.push([`A gives up after ${result.failure.sends} sends: "outcome unknown". It sent ${result.sent_after_failure} messages after this step`, "stopped", "bad"]);
  }
  return (
    <div className="steplist">
      {rows.map(([text, tag, tone], i) => (
        <div key={`${result.fault}-${i}`} className={`stepi ${tone}`} style={{ animationDelay: `${i * 0.12}s` }}>
          <span className="num">{i + 1}</span>
          <span>{text}</span>
          <span className={`tag ${tone === "bad" ? "red" : tone === "good" ? "teal" : "blue"}`}>{tag}</span>
        </div>
      ))}
    </div>
  );
}

export default function Faults({ index, go }) {
  const [fault, setFault] = useState("drop-reply");
  const [results, setResults] = useState({});
  const [running, setRunning] = useState(null);
  const [error, setError] = useState(null);
  const result = results[fault];
  const copy = FAULTS[fault];

  const run = async (name) => {
    setFault(name);
    setError(null);
    setRunning(name);
    try {
      const next = await post(`/api/faults/${name}`);
      setResults((old) => ({ ...old, [name]: next }));
    } catch (failure) {
      setError(failure.message);
    } finally {
      setRunning(null);
    }
  };

  useEffect(() => {
    if (!results["drop-reply"]) run("drop-reply");
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  const verdict = !result ? ["…", ""] : result.failure ? ["Stopped", "gold"] : result.equal ? ["Equal", "teal"] : ["Different", "red"];
  return (
    <Screen
      index={index}
      go={go}
      title={copy.title}
      watch={copy.watch}
      next="Next: publish"
      stats={
        <>
          <Stat n={result ? result.deliveries : "…"} label={result?.failure ? "tries" : "deliveries"} />
          <Stat n={result ? result.training_steps : "…"} label="training step" />
          <Stat n={verdict[0]} label={result?.failure ? "outcome unknown, nothing guessed" : "to the no-fault run"} tone={verdict[1]} />
        </>
      }
      panel={
        <div className="panel">
          <div className="label">Choose a fault</div>
          <div className="chips">
            {Object.entries(FAULTS).map(([name, f]) => (
              <button key={name} className={`chip${fault === name ? " on" : ""}`} disabled={Boolean(running)} onClick={() => run(name)}>
                {f.chip}
              </button>
            ))}
          </div>
          {running ? (
            <div className="row muted" style={{ marginTop: 22 }}>
              <span className="spinner" /> Running a real five-batch turn between A and B with this fault scheduled, plus the same turn with no
              fault to compare against…
            </div>
          ) : result ? (
            <Steps result={result} />
          ) : null}
          {error && <div className="error">{error}</div>}
          <p className="muted" style={{ fontSize: 14, marginTop: 18, lineHeight: 1.55 }}>
            Every request carries the task, attempt, batch number and a delivery count, so B can tell a repeat from new work.
            These rows are the fault injector's own trace of the {result?.step ? `${result.step.kind} step of batch ${result.step.sequence}` : "targeted step"},
            plus the moment B actually computed.
          </p>
          {result && (
            <details className="muted" style={{ fontSize: 13 }}>
              <summary style={{ cursor: "pointer" }}>Fingerprints after the turn</summary>
              <pre className="mono" style={{ whiteSpace: "pre-wrap", fontSize: 12 }}>
                {Object.keys(result.fingerprints).map((k) => `${k.padEnd(9)} ${result.fingerprints[k]}\n${"reference".padEnd(9)} ${result.reference[k]}\n`).join("\n")}
              </pre>
            </details>
          )}
        </div>
      }
      source={
        <>
          Source: a live turn just run on this machine through the production client, server and fault injector over mutual TLS
          {result ? ` (${result.data})` : ""}. "Equal" is shown only after the Head, Tail and Backbone fingerprints are compared with the
          same work trained with no fault at all.
        </>
      }
    >
      {copy.body.map((p) => (
        <p key={p}>{p}</p>
      ))}
    </Screen>
  );
}
