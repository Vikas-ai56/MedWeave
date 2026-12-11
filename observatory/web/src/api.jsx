import { createContext, useCallback, useContext, useEffect, useRef, useState } from "react";

export async function call(path, options = {}) {
  const response = await fetch(path, { method: options.method || "GET", headers: { "Content-Type": "application/json" } });
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(body.detail || `${response.status} ${response.statusText}`);
  return body;
}

export const post = (path) => call(path, { method: "POST" });

const LabContext = createContext(null);
export const useLab = () => useContext(LabContext);

export function LabProvider({ children }) {
  const [state, setState] = useState(null);
  const [events, setEvents] = useState([]);
  const [offline, setOffline] = useState(false);
  const seq = useRef(0);

  const refresh = useCallback(async () => {
    try {
      const next = await call(`/api/state?since=${seq.current}`);
      if (next.events.length) {
        seq.current = next.events[next.events.length - 1].seq + 1;
        setEvents((old) => [...old, ...next.events].slice(-300));
      }
      setState(next);
      setOffline(false);
    } catch {
      setOffline(true);
    }
  }, []);

  useEffect(() => {
    refresh();
    const timer = setInterval(refresh, 500);
    return () => clearInterval(timer);
  }, [refresh]);

  return <LabContext.Provider value={{ state, events, offline, refresh }}>{children}</LabContext.Provider>;
}

/** Runs a POST, keeps its error for display, and refreshes the lab state right after. */
export function useAction() {
  const { refresh } = useLab();
  const [error, setError] = useState(null);
  const [pending, setPending] = useState(false);
  const run = useCallback(
    async (path) => {
      setError(null);
      setPending(true);
      try {
        const result = await post(path);
        await refresh();
        return result;
      } catch (failure) {
        setError(failure.message);
        return null;
      } finally {
        setPending(false);
      }
    },
    [refresh],
  );
  return { run, error, pending };
}

/** GET once (and again on demand). */
export function useFetch(path) {
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);
  const load = useCallback(() => {
    setError(null);
    call(path).then(setData, (failure) => setError(failure.message));
  }, [path]);
  useEffect(load, [load]);
  return { data, error, reload: load };
}

export const LETTER = { "inst-1": "A", "inst-2": "B", "inst-3": "C", "inst-4": "D" };
export const ownerOf = (contribution) => LETTER[contribution.split("/")[1].replace(/^r\d+-/, "")];
export const short = (hash, n = 4) => (hash ? `${hash.slice(0, n)}…${hash.slice(-n)}` : "—");
