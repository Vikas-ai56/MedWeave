import {
  AmbientLight,
  BoxGeometry,
  Color,
  DirectionalLight,
  EdgesGeometry,
  Group,
  LineBasicMaterial,
  LineSegments,
  Mesh,
  MeshStandardMaterial,
  PerspectiveCamera,
  PlaneGeometry,
  Raycaster,
  Scene,
  SRGBColorSpace,
  TextureLoader,
  Vector2,
  WebGLRenderer,
  type Material,
  type Texture,
} from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

import { INPUT, LAYERS, type Layer, type Part } from "../../domain/model";

export interface ModelCallbacks {
  onHover: (key: string | null) => void;
}

const PART_COLOR: Record<Part, number> = { head: 0x2fb08c, backbone: 0x5b95dd, tail: 0x2fb08c };

/**
 * One box per layer output. Depth along the flow grows with the square root of the channel count; height and width
 * follow the spatial size; a vector output becomes a thin column. Sizes are relative, not to scale.
 */
function boxSize(layer: Layer): [number, number, number] {
  const [c, h, w] = layer.out;
  if (h === 1 && w === 1) return [0.08, Math.sqrt(c) * 0.12, 0.08];
  return [0.06 * Math.sqrt(c), h * 0.055, w * 0.055];
}

interface Block {
  key: string;
  part: Part;
  group: Group;
  face: MeshStandardMaterial;
  edge: LineBasicMaterial;
  base: number;
}

export class ModelScene {
  private readonly renderer: WebGLRenderer;
  private readonly scene = new Scene();
  private readonly camera = new PerspectiveCamera(30, 1, 0.1, 100);
  private readonly controls: OrbitControls;
  private readonly raycaster = new Raycaster();
  private readonly pointer = new Vector2();
  private readonly blocks: Block[] = [];
  private readonly parts: Record<Part, Group> = { head: new Group(), backbone: new Group(), tail: new Group() };
  private readonly boundary: Mesh;
  private readonly resizeObserver: ResizeObserver;
  private texture: Texture | null = null;
  private explode = 0.6;
  private shown = 0.6;
  private highlighted: string | null = null;
  private hovered: string | null = null;
  private visible = true;
  private reduced = false;

  constructor(
    private readonly host: HTMLElement,
    private readonly callbacks: ModelCallbacks,
    imageUrl: string | null,
  ) {
    this.renderer = new WebGLRenderer({ antialias: true, alpha: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.setClearColor(0x000000, 0);
    host.prepend(this.renderer.domElement);

    this.camera.position.set(1.2, 1.0, 5.0);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.enablePan = false;
    this.controls.minDistance = 3;
    this.controls.maxDistance = 11;
    this.controls.autoRotateSpeed = 0.6;

    this.scene.add(new AmbientLight(0xffffff, 1.4));
    const key = new DirectionalLight(0xffffff, 1.6);
    key.position.set(3, 4, 5);
    this.scene.add(key);

    let x = 0;
    const all = [INPUT, ...LAYERS];
    for (const layer of all) {
      const [dx, dy, dz] = boxSize(layer);
      const color = new Color(layer.key === "input" ? 0xd6dde2 : PART_COLOR[layer.part]);
      const face = new MeshStandardMaterial({ color, transparent: true, opacity: 0.22, roughness: 0.6, metalness: 0, depthWrite: false });
      const edge = new LineBasicMaterial({ color, transparent: true, opacity: 0.9 });
      const geometry = new BoxGeometry(dx, dy, dz);
      const mesh = new Mesh(geometry, face);
      mesh.userData.key = layer.key;
      const lines = new LineSegments(new EdgesGeometry(geometry), edge);
      const group = new Group();
      group.add(mesh, lines);
      x += dx / 2;
      group.position.x = x;
      x += dx / 2 + 0.34;
      this.parts[layer.part].add(group);
      this.blocks.push({ key: layer.key, part: layer.part, group, face, edge, base: 0.22 });
    }
    const center = x / 2;
    for (const part of Object.values(this.parts)) {
      part.position.x = -center;
      this.scene.add(part);
    }

    this.boundary = new Mesh(
      new PlaneGeometry(2.2, 2.2),
      new MeshStandardMaterial({ color: 0xa0abb4, transparent: true, opacity: 0.06, depthWrite: false, side: 2 }),
    );
    this.boundary.rotation.y = Math.PI / 2;
    this.scene.add(this.boundary);
    const frame = new LineSegments(new EdgesGeometry(new PlaneGeometry(2.2, 2.2)), new LineBasicMaterial({ color: 0xa0abb4, transparent: true, opacity: 0.35 }));
    this.boundary.add(frame);

    if (imageUrl) {
      new TextureLoader().load(imageUrl, (texture) => {
        texture.colorSpace = SRGBColorSpace;
        texture.magFilter = 1003;
        this.texture = texture;
        const input = this.blocks[0]!;
        const front = new Mesh(new PlaneGeometry(boxSize(INPUT)[2], boxSize(INPUT)[1]), new MeshStandardMaterial({ map: texture, roughness: 1, side: 2 }));
        // The face toward the Head, which the camera sees from its starting position.
        front.rotation.y = Math.PI / 2;
        front.position.x = boxSize(INPUT)[0] / 2 + 0.002;
        front.userData.key = "input";
        input.group.add(front);
      });
    }

    const canvas = this.renderer.domElement;
    canvas.addEventListener("pointermove", this.onPointerMove);
    canvas.addEventListener("pointerleave", this.onPointerLeave);
    this.resizeObserver = new ResizeObserver(() => this.resize());
    this.resizeObserver.observe(host);
    document.addEventListener("visibilitychange", this.onVisibility);
    this.resize();
    this.renderer.setAnimationLoop(this.frame);
  }

  setExplode(value: number): void {
    this.explode = value;
    if (this.reduced) this.shown = value;
  }

  setHighlight(key: string | null): void {
    this.highlighted = key;
  }

  setReducedMotion(reduced: boolean): void {
    this.reduced = reduced;
    this.controls.autoRotate = !reduced;
  }

  private readonly onVisibility = () => (this.visible = document.visibilityState === "visible");

  private resize(): void {
    const w = this.host.clientWidth || 1;
    const h = this.host.clientHeight || 1;
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  private readonly onPointerMove = (event: PointerEvent) => {
    const rect = this.renderer.domElement.getBoundingClientRect();
    this.pointer.set(((event.clientX - rect.left) / rect.width) * 2 - 1, -((event.clientY - rect.top) / rect.height) * 2 + 1);
    this.raycaster.setFromCamera(this.pointer, this.camera);
    const hit = this.raycaster.intersectObjects(this.scene.children, true).find((h) => h.object.userData.key);
    const key = (hit?.object.userData.key as string | undefined) ?? null;
    if (key !== this.hovered) {
      this.hovered = key;
      this.callbacks.onHover(key);
      this.renderer.domElement.style.cursor = key ? "pointer" : "grab";
    }
  };

  private readonly onPointerLeave = () => {
    this.hovered = null;
    this.callbacks.onHover(null);
  };

  private readonly frame = () => {
    if (!this.visible) return;
    this.shown += (this.explode - this.shown) * (this.reduced ? 1 : 0.08);
    this.parts.backbone.position.x = this.parts.head.position.x + this.shown * 1.1;
    this.parts.tail.position.x = this.parts.head.position.x + this.shown * 2.2;
    const lastHead = this.blocks.filter((b) => b.part === "head").pop()!;
    const firstBackbone = this.blocks.find((b) => b.part === "backbone")!;
    const left = this.parts.head.position.x + lastHead.group.position.x;
    const right = this.parts.backbone.position.x + firstBackbone.group.position.x;
    this.boundary.position.x = (left + right) / 2;
    (this.boundary.material as MeshStandardMaterial).opacity = 0.03 + this.shown * 0.07;

    const focus = this.hovered ?? this.highlighted;
    for (const b of this.blocks) {
      const on = !focus || focus === b.key || focus === b.part;
      b.face.opacity = focus === b.key || focus === b.part ? 0.5 : on ? b.base : 0.06;
      b.edge.opacity = on ? 0.95 : 0.2;
    }
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  };

  dispose(): void {
    this.renderer.setAnimationLoop(null);
    this.resizeObserver.disconnect();
    document.removeEventListener("visibilitychange", this.onVisibility);
    const canvas = this.renderer.domElement;
    canvas.removeEventListener("pointermove", this.onPointerMove);
    canvas.removeEventListener("pointerleave", this.onPointerLeave);
    this.controls.dispose();
    this.scene.traverse((object) => {
      const mesh = object as Mesh;
      mesh.geometry?.dispose?.();
      (mesh.material as Material | undefined)?.dispose?.();
    });
    this.texture?.dispose();
    this.renderer.dispose();
    canvas.remove();
  }
}
