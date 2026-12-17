import { Vector3 } from "three";
import type { MultiLineString, MultiPolygon, Polygon, Position } from "geojson";
import { feature, mesh } from "topojson-client";
import type { GeometryCollection, Topology } from "topojson-specification";

const RAD = Math.PI / 180;

/**
 * Latitude/longitude to a point on the unit sphere, in the orientation three's SphereGeometry gives an
 * equirectangular texture: longitude 0 on +X, longitude -90 on +Z, north on +Y.
 */
export function toVector(lat: number, lon: number, radius = 1, target = new Vector3()): Vector3 {
  const phi = lat * RAD;
  const lambda = lon * RAD;
  return target.set(Math.cos(phi) * Math.cos(lambda) * radius, Math.sin(phi) * radius, -Math.cos(phi) * Math.sin(lambda) * radius);
}

export interface LandShapes {
  polygons: Position[][][];
  lines: Position[][];
}

export async function loadLand(): Promise<LandShapes> {
  const topology = (await import("world-atlas/land-50m.json")).default as unknown as Topology<{ land: GeometryCollection }>;
  const land = feature(topology, topology.objects.land);
  const features = "features" in land ? land.features : [land];
  const polygons: Position[][][] = [];
  for (const f of features) {
    const g = f.geometry as Polygon | MultiPolygon;
    if (g.type === "Polygon") polygons.push(g.coordinates);
    else polygons.push(...g.coordinates);
  }
  const outline = mesh(topology, topology.objects.land) as MultiLineString;
  return { polygons, lines: outline.coordinates };
}

/** Unwrap a ring's longitudes so it never jumps across the antimeridian; close rings that circle a pole. */
function unwrap(ring: Position[]): Position[] {
  const out: Position[] = [];
  let offset = 0;
  let previous: number | null = null;
  for (const [lon = 0, lat = 0] of ring) {
    if (previous !== null) {
      const delta = lon + offset - previous;
      if (delta > 180) offset -= 360;
      else if (delta < -180) offset += 360;
    }
    previous = lon + offset;
    out.push([previous, lat]);
  }
  const first = out[0];
  const last = out[out.length - 1];
  if (first && last && Math.abs(last[0]! - first[0]!) > 300) {
    const pole = (first[1]! + last[1]!) / 2 < 0 ? -90 : 90;
    out.push([last[0]!, pole], [first[0]!, pole]);
  }
  return out;
}

/**
 * An equirectangular dot texture of the land: a mask from the polygons, then dots spaced evenly on the sphere
 * (wider apart in texture space toward the poles), so the land reads as a fine, even grain on the globe.
 */
export function landTexture(shapes: LandShapes, width = 4096): HTMLCanvasElement {
  const height = width / 2;
  const maskWidth = 2048;
  const mask = document.createElement("canvas");
  mask.width = maskWidth;
  mask.height = maskWidth / 2;
  const m = mask.getContext("2d", { willReadFrequently: true })!;
  const mx = (lon: number) => ((lon + 180) / 360) * maskWidth;
  const my = (lat: number) => ((90 - lat) / 180) * (maskWidth / 2);
  m.fillStyle = "#fff";
  for (const polygon of shapes.polygons) {
    for (const shift of [-360, 0, 360]) {
      m.beginPath();
      for (const ring of polygon) {
        unwrap(ring).forEach(([lon, lat], i) => (i ? m.lineTo(mx(lon! + shift), my(lat!)) : m.moveTo(mx(lon! + shift), my(lat!))));
        m.closePath();
      }
      m.fill("evenodd");
    }
  }
  const pixels = m.getImageData(0, 0, maskWidth, maskWidth / 2).data;
  const isLand = (lat: number, lon: number) => {
    const x = Math.min(maskWidth - 1, Math.max(0, Math.floor(mx(lon))));
    const y = Math.min(maskWidth / 2 - 1, Math.max(0, Math.floor(my(lat))));
    return pixels[(y * maskWidth + x) * 4]! > 128;
  };

  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const c = canvas.getContext("2d")!;
  const step = 0.42;
  const dot = (width / 360) * step * 0.32;
  c.fillStyle = "#fff";
  for (let lat = -84; lat <= 84; lat += step) {
    const stretch = 1 / Math.max(0.08, Math.cos(lat * RAD));
    const lonStep = step * stretch;
    const y = ((90 - lat) / 180) * height;
    for (let lon = -180; lon < 180; lon += lonStep) {
      if (!isLand(lat, lon)) continue;
      c.beginPath();
      c.ellipse(((lon + 180) / 360) * width, y, dot * stretch, dot, 0, 0, Math.PI * 2);
      c.fill();
    }
  }
  return canvas;
}

/** Coastline segments on a sphere of the given radius, as a flat array for a LineSegments geometry. */
export function coastlinePositions(shapes: LandShapes, radius: number): Float32Array {
  const out: number[] = [];
  const a = new Vector3();
  const b = new Vector3();
  for (const line of shapes.lines) {
    for (let i = 1; i < line.length; i += 1) {
      const [lon1 = 0, lat1 = 0] = line[i - 1]!;
      const [lon2 = 0, lat2 = 0] = line[i]!;
      if (Math.abs(lon2 - lon1) > 180) continue;
      toVector(lat1, lon1, radius, a);
      toVector(lat2, lon2, radius, b);
      out.push(a.x, a.y, a.z, b.x, b.y, b.z);
    }
  }
  return new Float32Array(out);
}

export function graticulePositions(radius: number, every = 15): Float32Array {
  const out: number[] = [];
  const a = new Vector3();
  const b = new Vector3();
  for (let lon = -180; lon < 180; lon += every) {
    for (let lat = -80; lat < 80; lat += 2) {
      toVector(lat, lon, radius, a);
      toVector(lat + 2, lon, radius, b);
      out.push(a.x, a.y, a.z, b.x, b.y, b.z);
    }
  }
  for (let lat = -75; lat <= 75; lat += every) {
    for (let lon = -180; lon < 180; lon += 2) {
      toVector(lat, lon, radius, a);
      toVector(lat, lon + 2, radius, b);
      out.push(a.x, a.y, a.z, b.x, b.y, b.z);
    }
  }
  return new Float32Array(out);
}

/** Points of a raised great-circle arc between two sites; height grows with distance. */
export function arcPoints(fromLat: number, fromLon: number, toLat: number, toLon: number, segments = 96): Vector3[] {
  const a = toVector(fromLat, fromLon);
  const b = toVector(toLat, toLon);
  const angle = a.angleTo(b);
  const lift = 0.04 + 0.22 * (angle / Math.PI);
  const points: Vector3[] = [];
  for (let i = 0; i <= segments; i += 1) {
    const t = i / segments;
    const p = slerp(a, b, angle, t);
    points.push(p.multiplyScalar(1.004 + lift * Math.sin(Math.PI * t)));
  }
  return points;
}

function slerp(a: Vector3, b: Vector3, angle: number, t: number): Vector3 {
  if (angle < 1e-6) return a.clone();
  const s = Math.sin(angle);
  return a
    .clone()
    .multiplyScalar(Math.sin((1 - t) * angle) / s)
    .add(b.clone().multiplyScalar(Math.sin(t * angle) / s));
}
