// Vue 3D : décodage des aperçus, éclaté, contre-dépouilles, boîte de comparaison.
import * as THREE from "./vendor/three.module.min.js";
import { OrbitControls } from "./vendor/OrbitControls.js";

const COLORS = { moule_haut: 0x86a8cc, moule_bas: 0xdcb87a, coque_A: 0x86a8cc, coque_B: 0xdcb87a, socle: 0x8fbf9f, noyau: 0xb79ad6, piece: 0xe6ebef, silicone: 0xf2a3b8,
  silicone_haut: 0xf2a3b8, silicone_bas: 0xe98ba5, bac: 0x86a8cc, outil_haut: 0x86a8cc, outil_bas: 0xdcb87a, plaque_haut: 0x86a8cc, plaque_bas: 0xdcb87a };
const RED = [0.9, 0.09, 0.1];

function decode(buffer) {
  const head = new DataView(buffer);
  if (head.getUint32(0, false) !== 0x414d5031) throw new Error("Aperçu illisible");
  const nv = head.getUint32(4, true), nf = head.getUint32(8, true), masked = head.getUint32(12, true);
  const positions = new Float32Array(buffer, 16, nv * 3);
  const faces = new Uint32Array(buffer, 16 + nv * 12, nf * 3);
  const mask = masked ? new Uint8Array(buffer, 16 + nv * 12 + nf * 12, nf) : null;
  return { positions, faces, mask };
}

// Normales lissées sauf sur les arêtes vives (> 32°).
function toGeometry({ positions, faces, mask }) {
  const nf = faces.length / 3, nv = positions.length / 3;
  const normals = new Float32Array(faces.length), start = new Uint32Array(nv + 1);
  const areaWeighted = new Float32Array(faces.length);
  for (let f = 0; f < nf; f++) {
    const [a, b, c] = [faces[3 * f] * 3, faces[3 * f + 1] * 3, faces[3 * f + 2] * 3];
    const ux = positions[b] - positions[a], uy = positions[b + 1] - positions[a + 1], uz = positions[b + 2] - positions[a + 2];
    const vx = positions[c] - positions[a], vy = positions[c + 1] - positions[a + 1], vz = positions[c + 2] - positions[a + 2];
    const n = [uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx], length = Math.hypot(...n) || 1;
    for (let k = 0; k < 3; k++) { areaWeighted[3 * f + k] = n[k]; normals[3 * f + k] = n[k] / length; }
  }
  for (const v of faces) start[v + 1]++;
  for (let v = 0; v < nv; v++) start[v + 1] += start[v];
  const cursor = start.slice(), around = new Uint32Array(faces.length);
  faces.forEach((v, i) => { around[cursor[v]++] = Math.floor(i / 3); });
  const outP = new Float32Array(faces.length * 3), outN = new Float32Array(faces.length * 3);
  const limit = Math.cos((32 * Math.PI) / 180);
  for (let i = 0; i < faces.length; i++) {
    const v = faces[i], f = Math.floor(i / 3);
    let x = 0, y = 0, z = 0;
    for (let k = start[v]; k < start[v + 1]; k++) {
      const g = around[k];
      if (normals[3 * f] * normals[3 * g] + normals[3 * f + 1] * normals[3 * g + 1] + normals[3 * f + 2] * normals[3 * g + 2] >= limit) {
        x += areaWeighted[3 * g]; y += areaWeighted[3 * g + 1]; z += areaWeighted[3 * g + 2];
      }
    }
    const length = Math.hypot(x, y, z) || 1;
    outN.set([x / length, y / length, z / length], 3 * i);
    outP.set([positions[3 * v], positions[3 * v + 1], positions[3 * v + 2]], 3 * i);
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.BufferAttribute(outP, 3));
  geometry.setAttribute("normal", new THREE.BufferAttribute(outN, 3));
  if (mask) {
    const base = new THREE.Color(COLORS.piece), colors = new Float32Array(faces.length * 3);
    for (let i = 0; i < faces.length; i++) colors.set(mask[Math.floor(i / 3)] ? RED : [base.r, base.g, base.b], 3 * i);
    geometry.setAttribute("color", new THREE.BufferAttribute(colors, 3));
  }
  return geometry;
}

export class Viewer {
  constructor(canvas) {
    this.canvas = canvas;
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(32, 1, 1, 20000);
    this.camera.up.set(0, 0, 1);
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enablePan = true;
    this.controls.addEventListener("change", () => this.draw());
    this.scene.add(new THREE.HemisphereLight(0xffffff, 0x4a6578, 1.7));
    for (const [x, y, z, power] of [[-3, -5, 7, 2.2], [6, 2, 3, 0.9]]) {
      const light = new THREE.DirectionalLight(0xffffff, power);
      light.position.set(x, y, z);
      this.camera.add(light);
      light.position.set(x, z, y + 9);
    }
    this.scene.add(this.camera);
    this.group = new THREE.Group();
    this.scene.add(this.group);
    this.parts = new Map();
    this.spread = 0.55;
    this.show = { undercut: true, silicone: false, box: false, alone: false };
    this.eye = [0.62, -0.95, 0.62];
    this.framed = true;  // redevient faux dès que l'utilisateur choisit sa propre vue
    this.controls.addEventListener("start", () => { this.framed = false; });
    new ResizeObserver(() => this.resize()).observe(canvas.parentElement);
    canvas.addEventListener("keydown", (e) => this.key(e));
  }

  key(event) {
    const step = { ArrowLeft: [-0.15, 0], ArrowRight: [0.15, 0], ArrowUp: [0, -0.12], ArrowDown: [0, 0.12] }[event.key];
    if (!step) return;
    event.preventDefault();
    this.framed = false;
    const s = new THREE.Spherical().setFromVector3(this.camera.position.clone().sub(this.controls.target).applyAxisAngle(new THREE.Vector3(1, 0, 0), -Math.PI / 2));
    s.theta += step[0];
    s.phi = Math.min(Math.max(s.phi + step[1], 0.05), 3.09);
    this.camera.position.setFromSpherical(s).applyAxisAngle(new THREE.Vector3(1, 0, 0), Math.PI / 2).add(this.controls.target);
    this.controls.update();
    this.draw();
  }

  draw() {
    if (this.pending) return;
    this.pending = requestAnimationFrame(() => { this.pending = 0; this.renderer.render(this.scene, this.camera); });
  }

  resize() {
    const { clientWidth: w, clientHeight: h } = this.canvas.parentElement;
    if (!w || !h) return;
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.draw();
  }

  clear(names = [...this.parts.keys()]) {
    for (const name of names) {
      const part = this.parts.get(name);
      if (!part) continue;
      this.group.remove(part.object);
      part.object.traverse((o) => { o.geometry?.dispose(); o.material?.dispose(); });
      this.parts.delete(name);
    }
  }

  setPiece(buffer) {
    this.clear();
    this.merged = false;
    const material = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.62 });
    this.add("piece", new THREE.Mesh(toGeometry(decode(buffer)), material), [0, 0, 0]);
    this.frame();
  }

  setKit(kit, buffers) {
    this.clear([...this.parts.keys()].filter((n) => n !== "piece"));
    this.eye = { silicone: [0.95, -0.42, 0.5], tray: [0.55, -0.9, 0.75], duo: [0.35, -1, 0.55] }[kit.mode] || [0.62, -0.95, 0.42];  // face au joint : la pièce reste visible
    this.merged = kit.mode === "tray";  // la pièce fait déjà corps avec le bac
    const piece = this.parts.get("piece");
    piece.object.matrixAutoUpdate = false;
    piece.object.matrix.set(...kit.to_assembly.flat());
    for (const part of kit.parts) {
      if (!buffers[part.name]) continue;
      const material = new THREE.MeshStandardMaterial({ color: COLORS[part.name], roughness: 0.6 });
      this.add(part.name, new THREE.Mesh(toGeometry(decode(buffers[part.name])), material), part.explode);
    }
    for (const { name, explode } of kit.extras || []) {
      const around = kit.mode === "silicone";  // chaussette en place autour de la pièce : translucide
      const material = new THREE.MeshStandardMaterial({ color: COLORS[name], roughness: 0.35, ...(around ? { transparent: true, opacity: 0.5, depthWrite: false } : {}) });
      this.add(name, new THREE.Mesh(toGeometry(decode(buffers[name])), material), explode);
    }
    if (kit.box) {
      const [low, high] = kit.box.map((p) => new THREE.Vector3(...p));
      const size = high.clone().sub(low), shape = new THREE.BoxGeometry(size.x, size.y, size.z);
      const box = new THREE.Group();
      box.add(new THREE.LineSegments(new THREE.EdgesGeometry(shape), new THREE.LineBasicMaterial({ color: 0xeaf1f4 })));
      box.add(new THREE.Mesh(shape, new THREE.MeshBasicMaterial({ color: 0xeaf1f4, transparent: true, opacity: 0.1, depthWrite: false })));
      box.position.copy(low).add(high).multiplyScalar(0.5);
      box.children.forEach((c) => { c.renderOrder = 2; });
      this.add("box", box, [0, 0, 0]);
    }
    this.apply();
  }

  add(name, object, explode) {
    this.parts.set(name, { object, explode: new THREE.Vector3(...explode), home: object.position.clone() });
    this.group.add(object);
  }

  apply() {
    for (const [name, { object, explode, home }] of this.parts) {
      if (object.matrixAutoUpdate) object.position.copy(home).addScaledVector(explode, this.spread);
      const soft = name.startsWith("silicone");
      if (soft) object.visible = this.show.silicone;
      if (name === "box") object.visible = this.show.box;
      if (name !== "piece" && this.show.alone) object.visible = false;
      else if (!soft && name !== "box") object.visible = name !== "piece" || !this.merged || this.show.alone;
      if (name === "piece") { object.material.vertexColors = this.show.undercut; object.material.color.set(this.show.undercut ? 0xffffff : COLORS.piece); object.material.needsUpdate = true; }
    }
    this.draw();
  }

  // Cadre l'ensemble à l'éclatement courant.
  frame() {
    this.framed = true;
    this.apply();
    this.group.updateMatrixWorld(true);
    const bounds = new THREE.Box3();
    for (const { object } of this.parts.values()) if (object.visible) bounds.expandByObject(object, false);
    const sphere = bounds.getBoundingSphere(new THREE.Sphere());
    const vertical = (this.camera.fov * Math.PI) / 360, horizontal = Math.atan(Math.tan(vertical) * this.camera.aspect);
    const distance = (sphere.radius / Math.sin(Math.min(vertical, horizontal))) * 0.94;
    this.controls.target.copy(sphere.center);
    this.camera.position.copy(sphere.center).add(new THREE.Vector3(...this.eye).normalize().multiplyScalar(distance));
    this.camera.near = distance / 50;
    this.camera.far = distance * 20;
    this.camera.updateProjectionMatrix();
    this.controls.minDistance = distance * 0.12;
    this.controls.maxDistance = distance * 4;
    this.controls.update();
    this.draw();
  }
}
