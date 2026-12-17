import { useEffect, useMemo, useRef, useState } from "react";

import { startDemo } from "../demo/store";
import { AREAS, navigate } from "../state/route";
import { prefsStore } from "../state/prefs";

interface Command {
  label: string;
  group: string;
  run: () => void;
}

function commands(): Command[] {
  const list: Command[] = [];
  for (const area of AREAS) {
    if (!area.subs.length) list.push({ label: area.label, group: "Go to", run: () => navigate(area.key) });
    for (const sub of area.subs) list.push({ label: `${area.label} › ${sub.label}`, group: "Go to", run: () => navigate(area.key, sub.key) });
  }
  list.push(
    { label: "Start the quick guided demo", group: "Demo", run: () => startDemo("quick") },
    { label: "Start the full guided demo", group: "Demo", run: () => startDemo("full") },
    { label: "Reduce motion", group: "View", run: () => prefsStore.set((p) => ({ ...p, motion: "reduced" })) },
    { label: "Full motion", group: "View", run: () => prefsStore.set((p) => ({ ...p, motion: "full" })) },
    { label: "Paper theme", group: "View", run: () => prefsStore.set((p) => ({ ...p, theme: "paper" })) },
    { label: "Night theme", group: "View", run: () => prefsStore.set((p) => ({ ...p, theme: "night" })) },
  );
  return list;
}

export function CommandPalette({ onClose }: { onClose: () => void }) {
  const [query, setQuery] = useState("");
  const [index, setIndex] = useState(0);
  const input = useRef<HTMLInputElement>(null);
  const all = useMemo(commands, []);
  const shown = all.filter((c) => c.label.toLowerCase().includes(query.trim().toLowerCase()));

  useEffect(() => input.current?.focus(), []);
  useEffect(() => setIndex(0), [query]);

  const run = (command: Command | undefined) => {
    if (!command) return;
    onClose();
    command.run();
  };

  return (
    <>
      <div className="sheet-backdrop" onClick={onClose} aria-hidden />
      <div className="palette" role="dialog" aria-modal="true" aria-label="Go to">
        <input
          ref={input}
          value={query}
          placeholder="Where to?"
          aria-label="Search places and actions"
          onChange={(e) => setQuery(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Escape") onClose();
            else if (e.key === "ArrowDown") {
              e.preventDefault();
              setIndex((i) => Math.min(shown.length - 1, i + 1));
            } else if (e.key === "ArrowUp") {
              e.preventDefault();
              setIndex((i) => Math.max(0, i - 1));
            } else if (e.key === "Enter") run(shown[index]);
          }}
        />
        <ul role="listbox" aria-label="Results">
          {shown.map((c, i) => (
            <li key={c.label} role="option" aria-selected={i === index}>
              <button type="button" onMouseEnter={() => setIndex(i)} onClick={() => run(c)}>
                <span>{c.label}</span>
                <span className="faint small">{c.group}</span>
              </button>
            </li>
          ))}
          {!shown.length && <li className="faint small" style={{ padding: 12 }}>Nothing matches.</li>}
        </ul>
      </div>
    </>
  );
}
