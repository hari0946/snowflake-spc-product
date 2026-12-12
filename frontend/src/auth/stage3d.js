// The moving 3D control charts behind the front page (design: home-3d.html). Decoration only: the readings are random numbers made here, and the machine
// names are examples. Nothing is read from or sent to the backend. Loaded on its own, only in a browser with WebGL.
import {
  AdditiveBlending, BufferAttribute, BufferGeometry, CanvasTexture, Color, ColorManagement, DoubleSide, Fog, GridHelper, InstancedMesh, Line,
  LineBasicMaterial, LineDashedMaterial, LinearSRGBColorSpace, Mesh, MeshBasicMaterial, Object3D, PerspectiveCamera, PlaneGeometry, RingGeometry, Scene,
  SphereGeometry, Sprite, SpriteMaterial, Vector3, WebGLRenderer,
} from 'three';

const N = 44, W = 15, DX = W / (N - 1), S = 0.5, ZS = 3.1, YS = 1.3, RATE = 1.5;
const ALERT_LANE = 1, ALERT_V = 3.45;

function gauss() {
  let u = 0;
  let v = 0;
  while (!u) u = Math.random();
  while (!v) v = Math.random();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}
const nextVal = (prev) => Math.max(-2.5, Math.min(2.5, 0.3 * prev + gauss() * 0.82));
const smooth = (x) => { const c = Math.max(0, Math.min(1, x)); return c * c * (3 - 2 * c); };

/** Starts the scene on `canvas`. `labels` are the lane name elements and `callout` the "shift detected" box; both are only moved. Returns a stop function. */
export function startStage({ stage, canvas, labels, callout }) {
  ColorManagement.enabled = false;                       // the design's colours are written as they should appear on screen
  const reduce = !!window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
  const renderer = new WebGLRenderer({ canvas, antialias: true, alpha: true });
  renderer.outputColorSpace = LinearSRGBColorSpace;
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));

  const scene = new Scene();
  const BG = new Color(0x242726), RED = new Color(0xe0382f), WHITE = new Color(0xeef2f4);
  scene.fog = new Fog(0x242726, 22, 46);
  const camera = new PerspectiveCamera(38, 1, 0.1, 90);
  const line = (pts, material) => { const l = new Line(new BufferGeometry().setFromPoints(pts), material); l.frustumCulled = false; return l; };

  const floor = new GridHelper(36, 36, 0x3d4447, 0x2f3537);
  floor.position.set(0, -1.9, -4.6);
  floor.material.transparent = true;
  floor.material.opacity = 0.3;
  scene.add(floor);

  const dummy = new Object3D();
  const sphere = new SphereGeometry(0.085, 14, 10);
  const lanes = labels.map((_, k) => {
    const z = -k * ZS, y0 = k * YS, bright = 1 - k * 0.07;
    const band = new Mesh(new PlaneGeometry(W + 0.3, 6 * S), new MeshBasicMaterial({ color: 0xf58220, transparent: true, opacity: 0.11, side: DoubleSide, depthWrite: false }));
    band.position.set(0, y0, z);
    scene.add(band);
    const dashed = new LineDashedMaterial({ color: 0xf58220, dashSize: 0.4, gapSize: 0.2, transparent: true, opacity: 1 });
    for (const limit of [3 * S, -3 * S]) {
      for (const d of [0, 0.018]) {
        const l = line([new Vector3(-W / 2 - 0.15, y0 + limit + d, z), new Vector3(W / 2 + 0.15, y0 + limit + d, z)], dashed);
        l.computeLineDistances();
        scene.add(l);
      }
    }
    scene.add(line([new Vector3(-W / 2 - 0.15, y0, z), new Vector3(W / 2 + 0.15, y0, z)], new LineBasicMaterial({ color: 0x8b969d, transparent: true, opacity: 0.55 * bright })));
    const bell = [];
    for (let yy = -3; yy <= 3.001; yy += 0.1) bell.push(new Vector3(W / 2 + 0.5 + Math.exp((-yy * yy) / 2) * 1.1, yy * S + y0, z));
    scene.add(line(bell, new LineBasicMaterial({ color: 0xf58220, transparent: true, opacity: 0.8 * bright })));

    const pos = new Float32Array(N * 2 * 3), col = new Float32Array(N * 2 * 3), index = [];
    for (let i = 0; i < N - 1; i += 1) { const a = 2 * i; index.push(a, a + 1, a + 2, a + 1, a + 3, a + 2); }
    const ribbonShape = new BufferGeometry();
    ribbonShape.setAttribute('position', new BufferAttribute(pos, 3));
    ribbonShape.setAttribute('color', new BufferAttribute(col, 3));
    ribbonShape.setIndex(index);
    const ribbon = new Mesh(ribbonShape, new MeshBasicMaterial({ vertexColors: true, side: DoubleSide }));
    ribbon.frustumCulled = false;
    scene.add(ribbon);
    const dots = new InstancedMesh(sphere, new MeshBasicMaterial({ color: 0xffffff }), N);
    dots.frustumCulled = false;
    dots.setColorAt(0, WHITE);
    scene.add(dots);

    const vals = [], flag = [];
    for (let j = 0, p = 0; j < N; j += 1) { p = nextVal(p); vals.push(p); flag.push(false); }
    return { z, y0, bright, vals, flag, pos, col, ribbonShape, dots };
  });
  lanes[ALERT_LANE].vals[N - 22] = ALERT_V;
  lanes[ALERT_LANE].flag[N - 22] = true;

  const rings = [0, 1, 2].map(() => {
    const m = new Mesh(new RingGeometry(0.12, 0.18, 48), new MeshBasicMaterial({ color: 0xe0382f, transparent: true, opacity: 0, side: DoubleSide, depthWrite: false }));
    m.visible = false;
    m.frustumCulled = false;
    scene.add(m);
    return m;
  });
  const spot = document.createElement('canvas');
  spot.width = spot.height = 128;
  const ctx = spot.getContext('2d');
  const gradient = ctx.createRadialGradient(64, 64, 0, 64, 64, 64);
  gradient.addColorStop(0, 'rgba(255,90,70,.95)');
  gradient.addColorStop(0.35, 'rgba(224,56,47,.45)');
  gradient.addColorStop(1, 'rgba(224,56,47,0)');
  ctx.fillStyle = gradient;
  ctx.fillRect(0, 0, 128, 128);
  const glowTexture = new CanvasTexture(spot);
  const glow = new Sprite(new SpriteMaterial({ map: glowTexture, transparent: true, blending: AdditiveBlending, depthWrite: false, fog: false }));
  glow.visible = false;
  glow.frustumCulled = false;
  scene.add(glow);

  let alertIdx = -1, alertAt = -99, nextAlert = reduce ? 1e9 : 3.2, steps = 0, tx = 0, ty = 0, w = 1, h = 1;
  const colour = new Color();

  function size() {
    w = stage.clientWidth || 1;
    h = stage.clientHeight || 1;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.setViewOffset(w, h, 0, Math.round(h * (w / h < 1 ? 0.15 : 0.085)), w, h);
    camera.updateProjectionMatrix();
  }
  function push(t) {
    lanes.forEach((lane, k) => {
      let v = nextVal(lane.vals[N - 1]);
      let flagged = false;
      if (k === ALERT_LANE && t >= nextAlert) { v = ALERT_V; flagged = true; alertIdx = N; alertAt = t; nextAlert = t + 10 + Math.random() * 4; }
      lane.vals.shift(); lane.flag.shift(); lane.vals.push(v); lane.flag.push(flagged);
    });
    if (alertIdx > 0) alertIdx -= 1;
  }
  const alertPoint = (phase) => new Vector3(-W / 2 + (alertIdx - phase) * DX, ALERT_V * S + lanes[ALERT_LANE].y0, lanes[ALERT_LANE].z);
  const project = (v) => { const p = v.clone().project(camera); return { x: (p.x * 0.5 + 0.5) * w, y: (-p.y * 0.5 + 0.5) * h }; };
  function place(p) {
    const box = callout.firstElementChild;
    const width = box.offsetWidth || 236;
    const flip = p.x > w - width - 60;
    const left = p.x + (flip ? -(width + 20) : 20);
    const kept = Math.max(8, Math.min(w - width - 8, left));
    callout.classList.toggle('flip', flip);
    callout.classList.toggle('moved', Math.abs(kept - left) > 2);
    box.style.transform = `translateX(${Math.round(kept - left)}px)`;
    callout.style.transform = `translate(${Math.round(p.x)}px,${Math.round(p.y)}px)`;
  }

  function frame(t) {
    const phase = reduce ? 0 : (t * RATE) % 1;
    const want = reduce ? 0 : Math.floor(t * RATE);
    while (steps < want) { steps += 1; push(t); }
    const dist = w / h < 1 ? 1.3 : 1;
    camera.position.set((-1.6 + Math.sin(t * 0.13) * 1.2 + tx * 1.3) * dist, (7.9 + Math.sin(t * 0.09) * 0.3 - ty * 0.6) * dist, 14.6 * dist);
    camera.lookAt(0.9, 1.3, -4.6);
    camera.updateMatrixWorld();

    for (const lane of lanes) {
      for (let i = 0; i < N; i += 1) {
        const x = -W / 2 + (i - phase) * DX, y = lane.vals[i] * S + lane.y0, fade = smooth((W / 2 - Math.abs(x) + 0.2) / 2.4), flagged = lane.flag[i];
        const a = i * 6, half = 0.05;
        lane.pos.set([x, y + half, lane.z, x, y - half, lane.z], a);
        colour.copy(WHITE).multiplyScalar(lane.bright).lerp(BG, 1 - fade);
        lane.col.set([colour.r, colour.g, colour.b, colour.r, colour.g, colour.b], a);
        dummy.position.set(x, y, lane.z);
        dummy.scale.setScalar(Math.max(0.0001, fade) * (flagged ? 2.6 : 1.15));
        dummy.updateMatrix();
        lane.dots.setMatrixAt(i, dummy.matrix);
        if (flagged) colour.copy(RED); else colour.copy(WHITE).multiplyScalar(lane.bright);
        lane.dots.setColorAt(i, colour);
      }
      lane.ribbonShape.attributes.position.needsUpdate = true;
      lane.ribbonShape.attributes.color.needsUpdate = true;
      lane.dots.instanceMatrix.needsUpdate = true;
      lane.dots.instanceColor.needsUpdate = true;
    }

    const age = t - alertAt;
    rings.forEach((ring, i) => {
      const a = age - i * 0.42;
      ring.visible = !(reduce || alertIdx < 0 || a < 0 || a > 1.5);
      if (!ring.visible) return;
      ring.position.copy(alertPoint(phase));
      ring.quaternion.copy(camera.quaternion);
      ring.scale.setScalar(0.7 + a * 5.2);
      ring.material.opacity = (1 - a / 1.5) * 0.9;
    });
    labels.forEach((label, k) => {
      const p = project(new Vector3(-W / 2 + 0.1, 3.4 * S + lanes[k].y0, lanes[k].z));
      label.style.transform = `translate(${Math.round(p.x)}px,${Math.round(p.y - 14)}px)`;
      label.style.opacity = p.y - 14 < 104 ? 0 : Math.max(0.4, lanes[k].bright);
    });
    if (reduce) alertIdx = N - 22;
    glow.visible = alertIdx >= 0 && (reduce || age < 9);
    if (glow.visible) {
      glow.position.copy(alertPoint(phase));
      const gs = reduce ? 2.4 : (1.9 + Math.sin(t * 5) * 0.35) * (1 - smooth((age - 6.5) / 2.5));
      glow.scale.set(gs, gs, 1);
    }
    if (reduce) { place(project(alertPoint(0))); callout.style.opacity = 1; }
    else if (alertIdx >= 0 && age >= 0 && age < 5.2) {
      place(project(alertPoint(phase)));
      callout.style.opacity = (smooth(age / 0.5) * (1 - smooth((age - 4.4) / 0.8))).toFixed(3);
    } else callout.style.opacity = 0;
    renderer.render(scene, camera);
  }

  const onResize = () => { size(); if (reduce) frame(0); };
  const onPointer = (e) => {
    const r = stage.getBoundingClientRect();
    tx = ((e.clientX - r.left) / r.width - 0.5) * 2;
    ty = ((e.clientY - r.top) / r.height - 0.5) * 2;
  };
  size();
  window.addEventListener('resize', onResize);
  stage.addEventListener('pointermove', onPointer);

  let request = 0;
  if (reduce) frame(0);
  else {
    let last = performance.now(), time = 0;
    const loop = (now) => {
      time += Math.max(0, Math.min((now - last) / 1000, 0.1));
      last = now;
      frame(time);
      request = requestAnimationFrame(loop);
    };
    request = requestAnimationFrame(loop);
  }

  return () => {
    cancelAnimationFrame(request);
    window.removeEventListener('resize', onResize);
    stage.removeEventListener('pointermove', onPointer);
    scene.traverse((thing) => { thing.geometry?.dispose?.(); thing.material?.dispose?.(); });
    glowTexture.dispose();
    renderer.dispose();
  };
}
