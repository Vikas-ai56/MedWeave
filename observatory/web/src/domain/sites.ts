export type SiteId = "inst-1" | "inst-2" | "inst-3" | "inst-4" | "witness-w";
export type HospitalId = Exclude<SiteId, "witness-w">;
export type Letter = "A" | "B" | "C" | "D" | "W";

export interface Site {
  id: SiteId;
  letter: Letter;
  city: string;
  country: string;
  region: string;
  role: "hospital" | "witness";
  lat: number;
  lon: number;
  color: string;
  label: string;
}

export const SITES: readonly Site[] = [
  { id: "inst-1", letter: "A", city: "Mumbai", country: "India", region: "ap-south-1", role: "hospital", lat: 19.076, lon: 72.8777, color: "var(--site-a)", label: "Hospital A" },
  { id: "inst-2", letter: "B", city: "Singapore", country: "Singapore", region: "ap-southeast-1", role: "hospital", lat: 1.3521, lon: 103.8198, color: "var(--site-b)", label: "Hospital B" },
  { id: "inst-3", letter: "C", city: "Tokyo", country: "Japan", region: "ap-northeast-1", role: "hospital", lat: 35.6762, lon: 139.6503, color: "var(--site-c)", label: "Hospital C" },
  { id: "inst-4", letter: "D", city: "Sydney", country: "Australia", region: "ap-southeast-2", role: "hospital", lat: -33.8688, lon: 151.2093, color: "var(--site-d)", label: "Hospital D" },
  { id: "witness-w", letter: "W", city: "Seoul", country: "South Korea", region: "ap-northeast-2", role: "witness", lat: 37.5665, lon: 126.978, color: "var(--site-w)", label: "Witness" },
];

/** Hex values for WebGL, which cannot read CSS variables. Kept equal to tokens.css. */
export const SITE_HEX: Record<SiteId, number> = {
  "inst-1": 0x2fb08c,
  "inst-2": 0x5b95dd,
  "inst-3": 0xcc6ea2,
  "inst-4": 0xbf8a36,
  "witness-w": 0x8b96a0,
};

export const HOSPITALS = SITES.filter((s) => s.role === "hospital");
export const WITNESS = SITES.find((s) => s.role === "witness")!;

const byId = new Map(SITES.map((s) => [s.id, s]));
const byLetter = new Map(SITES.map((s) => [s.letter, s]));
const byCity = new Map(SITES.map((s) => [s.city.toLowerCase(), s]));

export const site = (id: string): Site | undefined => byId.get(id as SiteId);
export const siteByLetter = (letter: string): Site | undefined => byLetter.get(letter as Letter);
export const siteByCity = (city: string): Site | undefined => byCity.get(city.toLowerCase());
export const cityOf = (id: string): string => site(id)?.city ?? id;
export const letterOf = (id: string): string => site(id)?.letter ?? id;

/** The fixed ring the local lab and the first AWS round use: each owner's Backbone runs on the next site. */
export const RING: Record<HospitalId, HospitalId> = { "inst-1": "inst-2", "inst-2": "inst-3", "inst-3": "inst-4", "inst-4": "inst-1" };

/** Great-circle distance in km. */
export function distanceKm(a: Site, b: Site): number {
  const rad = Math.PI / 180;
  const dLat = (b.lat - a.lat) * rad;
  const dLon = (b.lon - a.lon) * rad;
  const h = Math.sin(dLat / 2) ** 2 + Math.cos(a.lat * rad) * Math.cos(b.lat * rad) * Math.sin(dLon / 2) ** 2;
  return 2 * 6371 * Math.asin(Math.sqrt(h));
}
