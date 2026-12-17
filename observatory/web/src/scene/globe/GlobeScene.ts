import {
  AdditiveBlending,
  BackSide,
  BufferAttribute,
  BufferGeometry,
  CanvasTexture,
  Color,
  Group,
  Line,
  LineBasicMaterial,
  LineSegments,
  Mesh,
  MeshBasicMaterial,
  PerspectiveCamera,
  Points,
  Raycaster,
  RingGeometry,
  Scene,
  ShaderMaterial,
  SphereGeometry,
  SRGBColorSpace,
  Vector2,
  Vector3,
  WebGLRenderer,
} from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

import { SITE_HEX, SITES, type Site } from "../../domain/sites";
import { arcPoints, coastlinePositions, graticulePositions, landTexture, loadLand, toVector } from "./geo";

export type FlowKind = "forward" | "backward" | "control" | "artifact" | "inference";

export interface Flow {
  from: string;
  to: string;
  kind: FlowKind;
  /** Milliseconds between packets on this link: the measured batch cycle where one exists. */
  periodMs: number;
  /** Arc only, no packets: the link exists but nothing is moving now. */
  idle?: boolean;
}

export interface GlobeCallbacks {
  onHover: (id: string | null) => void;
  onSelect: (id: string | null) => void;
  onReady: () => void;
}

const KIND_HEX: Record<FlowKind, number> = {
  forward: 0x73b8f6,
  backward: 0xe9b65c,
  control: 0x8b96a0,
  artifact: 0x63e6be,
  inference: 0xf2f5f4,
};

const MAX_PACKETS = 320;
const HOME = { lat: 12, lon: 112, distance: 3.25 };
const BASE_FOV = 32;
/** tan of the smallest horizontal half-angle: about 27°, room for the globe (18° at HOME) plus its labels. */
const MIN_HALF_WIDTH_TAN = 0.51;

interface Arc {
  key: string;
  line: Line<BufferGeometry, ShaderMaterial>;
  points: Vector3[];
  flow: Flow;
  phase: number;
}

interface Packet {
  arc: Arc;
  born: number;
  travelMs: number;
  reverse: boolean;
  color: Color;
}

const globeVertex = /* glsl */ `
  varying vec3 vNormal;
  varying vec3 vView;
  varying vec2 vUv;
  void main() {
    vUv = uv;
    vec4 world = modelMatrix * vec4(position, 1.0);
    vNormal = normalize(mat3(modelMatrix) * normal);
    vView = normalize(cameraPosition - world.xyz);
    gl_Position = projectionMatrix * viewMatrix * world;
  }
`;

const globeFragment = /* glsl */ `
  uniform sampler2D land;
  uniform vec3 ocean;
  uniform vec3 dots;
  uniform vec3 rim;
  uniform float hasLand;
  varying vec3 vNormal;
  varying vec3 vView;
  varying vec2 vUv;
  void main() {
    float facing = clamp(dot(vNormal, vView), 0.0, 1.0);
    float key = clamp(dot(vNormal, normalize(vec3(-0.45, 0.55, 0.7))), 0.0, 1.0);
    float light = 0.5 + 0.5 * pow(facing, 0.7) * (0.65 + 0.35 * key);
    float l = hasLand * texture2D(land, vUv).a;
    vec3 color = mix(ocean, dots, l * 0.92) * light;
    color += rim * pow(1.0 - facing, 3.2) * 0.55;
    gl_FragColor = vec4(color, 1.0);
  }
`;

const atmosphereFragment = /* glsl */ `
  uniform vec3 tint;
  varying vec3 vNormal;
  varying vec3 vView;
  void main() {
    float edge = 1.0 - abs(dot(vNormal, vView));
    float glow = pow(edge, 5.0) * 0.55;
    gl_FragColor = vec4(tint, glow);
  }
`;

const arcVertex = /* glsl */ `
  attribute float t;
  varying float vT;
  void main() {
    vT = t;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`;

const arcFragment = /* glsl */ `
  uniform vec3 color;
  uniform float opacity;
  uniform float head;
  uniform float dashed;
  uniform float sweep;
  varying float vT;
  void main() {
    float base = opacity * 0.42;
    float d = vT - head;
    float trail = sweep * exp(-d * d / 0.0035) * step(d, 0.0) + sweep * exp(-d * d / 0.0004);
    float dash = mix(1.0, step(0.5, fract(vT * 46.0)), dashed);
    float ends = smoothstep(0.0, 0.04, vT) * smoothstep(1.0, 0.96, vT);
    gl_FragColor = vec4(color, (base + trail * opacity) * dash * ends);
  }
`;

const packetVertex = /* glsl */ `
  attribute vec3 tint;
  attribute float size;
  varying vec3 vTint;
  uniform float scale;
  void main() {
    vTint = tint;
    vec4 mv = modelViewMatrix * vec4(position, 1.0);
    gl_PointSize = size * scale / -mv.z;
    gl_Position = projectionMatrix * mv;
  }
`;

const packetFragment = /* glsl */ `
  varying vec3 vTint;
  void main() {
    vec2 c = gl_PointCoord - 0.5;
    float r = length(c);
    float a = smoothstep(0.5, 0.0, r);
    gl_FragColor = vec4(vTint + 0.25 * (1.0 - r * 2.0), a);
  }
`;

const easeInOut = (t: number) => (t < 0.5 ? 4 * t * t * t : 1 - (-2 * t + 2) ** 3 / 2);

export class GlobeScene {
  private readonly renderer: WebGLRenderer;
  private readonly scene = new Scene();
  private readonly camera: PerspectiveCamera;
  private readonly controls: OrbitControls;
  private readonly root = new Group();
  private readonly arcsGroup = new Group();
  private readonly markers = new Map<string, { core: Mesh; ring: Mesh; hit: Mesh; site: Site }>();
  private readonly raycaster = new Raycaster();
  private readonly pointer = new Vector2(9, 9);
  private readonly globeMaterial: ShaderMaterial;
  private readonly packetGeometry = new BufferGeometry();
  private readonly packetPositions = new Float32Array(MAX_PACKETS * 3);
  private readonly packetTints = new Float32Array(MAX_PACKETS * 3);
  private readonly packetSizes = new Float32Array(MAX_PACKETS);
  private readonly packetMaterial: ShaderMaterial;
  private readonly resizeObserver: ResizeObserver;
  private readonly visibility: IntersectionObserver;
  private arcs: Arc[] = [];
  private packets: Packet[] = [];
  private labels = new Map<string, HTMLElement>();
  private selected: string | null = null;
  private hovered: string | null = null;
  private focus: string | null = null;
  private reduced = false;
  private visible = true;
  private flight: { from: Vector3; to: Vector3; start: number; duration: number } | null = null;
  private downAt: { x: number; y: number } | null = null;
  private lastEmit: Map<Arc, number> = new Map();
  private disposed = false;

  constructor(
    private readonly host: HTMLElement,
    private readonly callbacks: GlobeCallbacks,
  ) {
    this.renderer = new WebGLRenderer({ antialias: true, alpha: true, powerPreference: "high-performance" });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.setClearColor(0x000000, 0);
    this.renderer.domElement.className = "globe-canvas";
    host.prepend(this.renderer.domElement);

    this.camera = new PerspectiveCamera(BASE_FOV, 1, 0.1, 100);
    this.camera.position.copy(toVector(HOME.lat, HOME.lon, HOME.distance));
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.07;
    this.controls.enablePan = false;
    this.controls.rotateSpeed = 0.45;
    this.controls.zoomSpeed = 0.6;
    this.controls.minDistance = 1.7;
    this.controls.maxDistance = 5.2;
    this.controls.addEventListener("start", () => (this.flight = null));

    this.globeMaterial = new ShaderMaterial({
      vertexShader: globeVertex,
      fragmentShader: globeFragment,
      uniforms: {
        land: { value: null },
        hasLand: { value: 0 },
        ocean: { value: new Color(0x0b1117) },
        dots: { value: new Color(0x3c4a56) },
        rim: { value: new Color(0x4f8fb0) },
      },
    });
    this.root.add(new Mesh(new SphereGeometry(1, 128, 96), this.globeMaterial));

    const atmosphere = new Mesh(
      new SphereGeometry(1.085, 96, 64),
      new ShaderMaterial({
        vertexShader: globeVertex,
        fragmentShader: atmosphereFragment,
        uniforms: { tint: { value: new Color(0x5fb7d9) } },
        side: BackSide,
        transparent: true,
        blending: AdditiveBlending,
        depthWrite: false,
      }),
    );
    this.root.add(atmosphere);

    const graticule = new BufferGeometry();
    graticule.setAttribute("position", new BufferAttribute(graticulePositions(1.0015), 3));
    this.root.add(new LineSegments(graticule, new LineBasicMaterial({ color: 0x1b252e, transparent: true, opacity: 0.55, depthWrite: false })));

    this.buildMarkers();
    this.root.add(this.arcsGroup);

    this.packetGeometry.setAttribute("position", new BufferAttribute(this.packetPositions, 3));
    this.packetGeometry.setAttribute("tint", new BufferAttribute(this.packetTints, 3));
    this.packetGeometry.setAttribute("size", new BufferAttribute(this.packetSizes, 1));
    this.packetGeometry.setDrawRange(0, 0);
    this.packetMaterial = new ShaderMaterial({
      vertexShader: packetVertex,
      fragmentShader: packetFragment,
      uniforms: { scale: { value: 1 } },
      transparent: true,
      depthWrite: false,
      blending: AdditiveBlending,
    });
    const packets = new Points(this.packetGeometry, this.packetMaterial);
    packets.frustumCulled = false;
    this.root.add(packets);
    this.scene.add(this.root);

    const canvas = this.renderer.domElement;
    canvas.addEventListener("pointermove", this.onPointerMove);
    canvas.addEventListener("pointerdown", this.onPointerDown);
    canvas.addEventListener("pointerup", this.onPointerUp);
    canvas.addEventListener("pointerleave", this.onPointerLeave);

    this.resizeObserver = new ResizeObserver(() => this.resize());
    this.resizeObserver.observe(host);
    this.visibility = new IntersectionObserver(([entry]) => (this.visible = Boolean(entry?.isIntersecting)));
    this.visibility.observe(host);
    this.resize();
    this.renderer.setAnimationLoop(this.frame);

    void loadLand().then((shapes) => {
      if (this.disposed) return;
      const texture = new CanvasTexture(landTexture(shapes));
      texture.colorSpace = SRGBColorSpace;
      texture.anisotropy = Math.min(8, this.renderer.capabilities.getMaxAnisotropy());
      this.globeMaterial.uniforms.land!.value = texture;
      this.globeMaterial.uniforms.hasLand!.value = 1;
      const coast = new BufferGeometry();
      coast.setAttribute("position", new BufferAttribute(coastlinePositions(shapes, 1.0012), 3));
      this.root.add(new LineSegments(coast, new LineBasicMaterial({ color: 0x5b6b78, transparent: true, opacity: 0.5, depthWrite: false })));
      this.callbacks.onReady();
    });
  }

  private buildMarkers(): void {
    for (const s of SITES) {
      const normal = toVector(s.lat, s.lon);
      const witness = s.role === "witness";
      const color = SITE_HEX[s.id];
      const core = new Mesh(
        witness ? new RingGeometry(0.0085, 0.0125, 4) : new RingGeometry(0, 0.0105, 32),
        new MeshBasicMaterial({ color, transparent: true, depthWrite: false }),
      );
      const ring = new Mesh(new RingGeometry(0.019, 0.0215, 48), new MeshBasicMaterial({ color, transparent: true, opacity: 0, depthWrite: false }));
      const hit = new Mesh(new SphereGeometry(0.045, 8, 8), new MeshBasicMaterial({ visible: false }));
      for (const mesh of [core, ring]) {
        mesh.position.copy(normal).multiplyScalar(1.003);
        mesh.lookAt(normal.clone().multiplyScalar(2));
      }
      hit.position.copy(normal);
      hit.userData.site = s.id;
      this.root.add(core, ring, hit);
      this.markers.set(s.id, { core, ring, hit, site: s });
    }
  }

  /** Label elements are owned by React; the scene only moves them. */
  attachLabels(labels: Map<string, HTMLElement>): void {
    this.labels = labels;
  }

  setFlows(flows: Flow[]): void {
    const keep = new Map(this.arcs.map((arc) => [arc.key, arc]));
    const next: Arc[] = [];
    for (const flow of flows) {
      const key = `${flow.kind}:${flow.from}>${flow.to}`;
      const existing = keep.get(key);
      if (existing) {
        existing.flow = flow;
        keep.delete(key);
        next.push(existing);
        continue;
      }
      const a = SITES.find((s) => s.id === flow.from);
      const b = SITES.find((s) => s.id === flow.to);
      if (!a || !b || a === b) continue;
      const points = arcPoints(a.lat, a.lon, b.lat, b.lon);
      if (flow.kind === "backward") points.forEach((p, i) => p.multiplyScalar(1 + 0.014 * Math.sin((Math.PI * i) / (points.length - 1))));
      const geometry = new BufferGeometry().setFromPoints(points);
      geometry.setAttribute("t", new BufferAttribute(new Float32Array(points.map((_, i) => i / (points.length - 1))), 1));
      const material = new ShaderMaterial({
        vertexShader: arcVertex,
        fragmentShader: arcFragment,
        uniforms: {
          color: { value: new Color(KIND_HEX[flow.kind]) },
          opacity: { value: 0 },
          head: { value: -1 },
          dashed: { value: flow.kind === "control" ? 1 : 0 },
          sweep: { value: 0 },
        },
        transparent: true,
        depthWrite: false,
      });
      const line = new Line(geometry, material);
      this.arcsGroup.add(line);
      next.push({ key, line, points, flow, phase: Math.random() });
    }
    for (const stale of keep.values()) {
      this.arcsGroup.remove(stale.line);
      stale.line.geometry.dispose();
      stale.line.material.dispose();
      this.lastEmit.delete(stale);
    }
    this.arcs = next;
    this.packets = this.packets.filter((p) => next.includes(p.arc));
  }

  setSelected(id: string | null): void {
    this.selected = id;
  }

  setHovered(id: string | null): void {
    this.hovered = id;
  }

  /** Emphasise one site's links without selecting it (used by the guided demo). */
  setFocus(id: string | null): void {
    this.focus = id;
  }

  setReducedMotion(reduced: boolean): void {
    this.reduced = reduced;
    if (reduced) this.packets = [];
  }

  flyTo(lat: number, lon: number, distance: number, duration = 1100): void {
    const to = toVector(lat, lon, distance);
    if (this.reduced) {
      this.camera.position.copy(to);
      this.controls.update();
      return;
    }
    this.flight = { from: this.camera.position.clone(), to, start: performance.now(), duration };
  }

  flyToSite(id: string): void {
    const s = SITES.find((x) => x.id === id);
    if (s) this.flyTo(s.lat - 4, s.lon, 2.35);
  }

  resetView(): void {
    this.flyTo(HOME.lat, HOME.lon, HOME.distance, 1200);
  }

  private resize(): void {
    const { clientWidth: w, clientHeight: h } = this.host;
    if (!w || !h) return;
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    // Widen the view in narrower frames so the globe and the labels beside its limb stay inside.
    const verticalFov = 2 * Math.atan(MIN_HALF_WIDTH_TAN / (w / h)) * (180 / Math.PI);
    this.camera.fov = Math.max(BASE_FOV, verticalFov);
    this.camera.updateProjectionMatrix();
    this.packetMaterial.uniforms.scale!.value = h * 0.5 * Math.min(window.devicePixelRatio, 2);
  }

  private onPointerMove = (event: PointerEvent): void => {
    const rect = this.renderer.domElement.getBoundingClientRect();
    this.pointer.set(((event.clientX - rect.left) / rect.width) * 2 - 1, -((event.clientY - rect.top) / rect.height) * 2 + 1);
    const id = this.pick();
    if (id !== this.hovered) {
      this.hovered = id;
      this.callbacks.onHover(id);
    }
    this.renderer.domElement.style.cursor = id ? "pointer" : "grab";
  };

  private onPointerDown = (event: PointerEvent): void => {
    this.downAt = { x: event.clientX, y: event.clientY };
  };

  private onPointerUp = (event: PointerEvent): void => {
    if (!this.downAt) return;
    const moved = Math.hypot(event.clientX - this.downAt.x, event.clientY - this.downAt.y);
    this.downAt = null;
    if (moved > 5) return;
    this.callbacks.onSelect(this.pick());
  };

  private onPointerLeave = (): void => {
    this.pointer.set(9, 9);
    if (this.hovered) {
      this.hovered = null;
      this.callbacks.onHover(null);
    }
  };

  private pick(): string | null {
    this.raycaster.setFromCamera(this.pointer, this.camera);
    const hits = this.raycaster.intersectObjects([...this.markers.values()].map((m) => m.hit), false);
    const first = hits[0];
    if (!first) return null;
    const id = first.object.userData.site as string;
    const normal = toVector(this.markers.get(id)!.site.lat, this.markers.get(id)!.site.lon);
    return normal.dot(this.camera.position.clone().normalize()) > 0.15 ? id : null;
  }

  private emphasis(arc: Arc): number {
    const anchor = this.selected ?? this.hovered ?? this.focus;
    const enabled = !arc.flow.idle;
    if (!anchor) return enabled ? 0.85 : 0.35;
    return arc.flow.from === anchor || arc.flow.to === anchor ? 1 : 0.12;
  }

  private frame = (now: number): void => {
    if (!this.visible || document.hidden) return;
    if (this.flight) {
      const t = Math.min(1, (now - this.flight.start) / this.flight.duration);
      const k = easeInOut(t);
      const radius = this.flight.from.length() + (this.flight.to.length() - this.flight.from.length()) * k;
      this.camera.position.copy(this.flight.from.clone().normalize().lerp(this.flight.to.clone().normalize(), k).normalize().multiplyScalar(radius));
      if (t >= 1) this.flight = null;
    }
    this.controls.update();

    for (const arc of this.arcs) {
      const material = arc.line.material;
      const target = this.emphasis(arc);
      const current = material.uniforms.opacity!.value as number;
      material.uniforms.opacity!.value = current + (target - current) * 0.12;
      const animate = !this.reduced && !arc.flow.idle && arc.flow.kind !== "control";
      material.uniforms.sweep!.value = animate ? 0.9 : 0;
      if (animate) {
        const period = Math.max(900, arc.flow.periodMs * 3);
        material.uniforms.head!.value = ((now / period + arc.phase) % 1.2) - 0.1;
      }
      if (!this.reduced && !arc.flow.idle && arc.flow.kind !== "control") this.emit(arc, now);
    }
    this.updatePackets(now);
    this.updateMarkers(now);
    this.renderer.render(this.scene, this.camera);
    this.updateLabels();
  };

  private emit(arc: Arc, now: number): void {
    const last = this.lastEmit.get(arc) ?? now - Math.random() * arc.flow.periodMs;
    if (now - last < arc.flow.periodMs || this.packets.length >= MAX_PACKETS) {
      if (!this.lastEmit.has(arc)) this.lastEmit.set(arc, last);
      return;
    }
    this.lastEmit.set(arc, now);
    const reverse = arc.flow.kind === "backward";
    this.packets.push({
      arc,
      born: now,
      travelMs: Math.min(2400, Math.max(900, arc.points[0]!.distanceTo(arc.points[arc.points.length - 1]!) * 1400)),
      reverse,
      color: new Color(KIND_HEX[arc.flow.kind]),
    });
  }

  private updatePackets(now: number): void {
    this.packets = this.packets.filter((p) => now - p.born < p.travelMs);
    let n = 0;
    for (const p of this.packets) {
      const progress = (now - p.born) / p.travelMs;
      const t = p.reverse ? 1 - progress : progress;
      const f = t * (p.arc.points.length - 1);
      const i = Math.min(p.arc.points.length - 2, Math.floor(f));
      const a = p.arc.points[i]!;
      const b = p.arc.points[i + 1]!;
      const k = f - i;
      const fade = this.emphasis(p.arc);
      this.packetPositions.set([a.x + (b.x - a.x) * k, a.y + (b.y - a.y) * k, a.z + (b.z - a.z) * k], n * 3);
      this.packetTints.set([p.color.r * fade, p.color.g * fade, p.color.b * fade], n * 3);
      this.packetSizes[n] = 0.05 * (0.6 + 0.4 * fade);
      n += 1;
    }
    this.packetGeometry.setDrawRange(0, n);
    for (const name of ["position", "tint", "size"]) (this.packetGeometry.getAttribute(name) as BufferAttribute).needsUpdate = true;
  }

  private updateMarkers(now: number): void {
    const distance = this.camera.position.length();
    const scale = distance / HOME.distance;
    for (const [id, marker] of this.markers) {
      const active = id === this.selected || id === this.hovered || id === this.focus;
      marker.core.scale.setScalar(scale * (active ? 1.35 : 1));
      const ringMaterial = marker.ring.material as MeshBasicMaterial;
      const pulse = this.reduced ? 0.5 : 0.5 + 0.5 * Math.sin(now / 520);
      ringMaterial.opacity = active ? 0.45 + 0.4 * pulse : 0;
      marker.ring.scale.setScalar(scale * (active && !this.reduced ? 1 + 0.25 * pulse : 1));
    }
  }

  private updateLabels(): void {
    if (!this.labels.size) return;
    const { clientWidth: w, clientHeight: h } = this.host;
    const view = this.camera.position.clone().normalize();
    const v = new Vector3();
    for (const [id, element] of this.labels) {
      const marker = this.markers.get(id);
      if (!marker) continue;
      const normal = toVector(marker.site.lat, marker.site.lon);
      const facing = normal.dot(view);
      v.copy(normal).multiplyScalar(1.01).project(this.camera);
      const x = (v.x * 0.5 + 0.5) * w;
      const y = (-v.y * 0.5 + 0.5) * h;
      element.style.transform = `translate3d(${x.toFixed(1)}px, ${y.toFixed(1)}px, 0)`;
      element.style.opacity = facing > 0.2 ? "1" : facing > 0.05 ? String((facing - 0.05) / 0.15) : "0";
      element.dataset.active = String(id === this.selected || id === this.hovered || id === this.focus);
    }
  }

  dispose(): void {
    this.disposed = true;
    this.renderer.setAnimationLoop(null);
    this.resizeObserver.disconnect();
    this.visibility.disconnect();
    const canvas = this.renderer.domElement;
    canvas.removeEventListener("pointermove", this.onPointerMove);
    canvas.removeEventListener("pointerdown", this.onPointerDown);
    canvas.removeEventListener("pointerup", this.onPointerUp);
    canvas.removeEventListener("pointerleave", this.onPointerLeave);
    this.controls.dispose();
    this.scene.traverse((object) => {
      const mesh = object as Mesh;
      mesh.geometry?.dispose?.();
      const material = mesh.material as { dispose?: () => void; uniforms?: Record<string, { value: unknown }> } | undefined;
      const texture = material?.uniforms?.land?.value as { dispose?: () => void } | undefined;
      texture?.dispose?.();
      material?.dispose?.();
    });
    this.renderer.dispose();
    canvas.remove();
  }
}

export function webglAvailable(): boolean {
  try {
    const canvas = document.createElement("canvas");
    return Boolean(canvas.getContext("webgl2") || canvas.getContext("webgl"));
  } catch {
    return false;
  }
}
