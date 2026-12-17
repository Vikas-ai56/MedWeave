export const ms = (value: number | null | undefined, digits = 0) => (value == null ? "—" : `${value.toLocaleString(undefined, { maximumFractionDigits: digits, minimumFractionDigits: digits })} ms`);
export const sec = (value: number | null | undefined, digits = 1) => (value == null ? "—" : `${value.toFixed(digits)} s`);
export const pct = (value: number | null | undefined, digits = 1) => (value == null ? "—" : `${(value * 100).toFixed(digits)}%`);
export const int = (value: number | null | undefined) => (value == null ? "—" : Math.round(value).toLocaleString());
export const short = (hash: string | null | undefined, n = 6) => (hash ? `${hash.slice(0, n)}…${hash.slice(-4)}` : "—");

export function bytes(value: number | null | undefined): string {
  if (value == null) return "—";
  if (value < 1024) return `${value} B`;
  if (value < 1024 * 1024) return `${(value / 1024).toFixed(1)} KiB`;
  if (value < 1024 ** 3) return `${(value / 1024 / 1024).toFixed(2)} MiB`;
  return `${(value / 1024 ** 3).toFixed(2)} GiB`;
}

export const clock = (at: string | number | Date) =>
  new Date(at).toLocaleTimeString(undefined, { hour: "2-digit", minute: "2-digit", second: "2-digit", hour12: false });
