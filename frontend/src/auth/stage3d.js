// The moving 3D control charts behind the front page (design: home-3d.html). Decoration only: the readings are random numbers made here, and the machine
// names are examples. Nothing is read from or sent to the backend. Loaded on its own, only in a browser with WebGL.
// Start importing the building blocks of the 3D scene from the "three" library.
import {
  // First group of names: blending, geometry, colours, grid, instanced meshes and lines.
  AdditiveBlending, BufferAttribute, BufferGeometry, CanvasTexture, Color, ColorManagement, DoubleSide, Fog, GridHelper, InstancedMesh, Line,
  // Second group of names: materials, camera, planes, rings and the scene itself.
  LineBasicMaterial, LineDashedMaterial, LinearSRGBColorSpace, Mesh, MeshBasicMaterial, Object3D, PerspectiveCamera, PlaneGeometry, RingGeometry, Scene,
  // Third group of names: spheres, sprites, vectors and the renderer that draws on the page.
  SphereGeometry, Sprite, SpriteMaterial, Vector3, WebGLRenderer,
// End the import and say that the names come from the "three" library.
} from 'three';

// Set the sizes: number of points per line, width, gap between points, height scale, depth step, height step and speed.
const N = 44, W = 15, DX = W / (N - 1), S = 0.5, ZS = 3.1, YS = 1.3, RATE = 1.5;
// Choose which chart line gets the red alert point and how high it goes.
const ALERT_LANE = 1, ALERT_V = 3.45;

// Start a function that makes a random number that follows a bell curve (a normal random number).
function gauss() {
  // Make the first random number holder.
  let u = 0;
  // Make the second random number holder.
  let v = 0;
  // Keep picking a random number until it is not zero.
  while (!u) u = Math.random();
  // Do the same for the second number.
  while (!v) v = Math.random();
  // Turn the two random numbers into one bell-curve number and return it.
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}
// Make the next reading from the previous one, keeping it between -2.5 and 2.5.
const nextVal = (prev) => Math.max(-2.5, Math.min(2.5, 0.3 * prev + gauss() * 0.82));
// Make a helper that eases a number between 0 and 1 smoothly.
const smooth = (x) => { const c = Math.max(0, Math.min(1, x)); return c * c * (3 - 2 * c); };

/** Starts the scene on `canvas`. `labels` are the lane name elements and `callout` the "shift detected" box; both are only moved. Returns a stop function. */
// Export startStage, which sets up and starts the 3D animation on the front page.
export function startStage({ stage, canvas, labels, callout }) {
  // Switch off colour conversion so the colours look as written.
  ColorManagement.enabled = false;                       // the design's colours are written as they should appear on screen
  // Check whether the person asked their device to reduce motion.
  const reduce = !!window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
  // Create the renderer that draws the scene on the canvas.
  const renderer = new WebGLRenderer({ canvas, antialias: true, alpha: true });
  // Set the colour space of the drawing.
  renderer.outputColorSpace = LinearSRGBColorSpace;
  // Set the sharpness of the drawing, with a limit of 2.
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));

  // Create the scene that holds all drawn things.
  const scene = new Scene();
  // Create the colours used: background, red and white.
  const BG = new Color(0x242726), RED = new Color(0xe0382f), WHITE = new Color(0xeef2f4);
  // Add fog so far parts of the scene fade into the background.
  scene.fog = new Fog(0x242726, 22, 46);
  // Create the camera that looks at the scene.
  const camera = new PerspectiveCamera(38, 1, 0.1, 90);
  // Helper that makes a line from points and a material.
  const line = (pts, material) => { const l = new Line(new BufferGeometry().setFromPoints(pts), material); l.frustumCulled = false; return l; };

  // Create the floor grid.
  const floor = new GridHelper(36, 36, 0x3d4447, 0x2f3537);
  // Place the floor under and behind the charts.
  floor.position.set(0, -1.9, -4.6);
  // Allow the floor to be see-through.
  floor.material.transparent = true;
  // Make the floor faint.
  floor.material.opacity = 0.3;
  // Add the floor to the scene.
  scene.add(floor);

  // Make a helper object used to place the dots.
  const dummy = new Object3D();
  // Make the small ball shape used for each dot.
  const sphere = new SphereGeometry(0.085, 14, 10);
  // Make one chart line (lane) for each label.
  const lanes = labels.map((_, k) => {
    // Work out the depth, height and brightness of this lane.
    const z = -k * ZS, y0 = k * YS, bright = 1 - k * 0.07;
    // Make the faint orange band between the control limits.
    const band = new Mesh(new PlaneGeometry(W + 0.3, 6 * S), new MeshBasicMaterial({ color: 0xf58220, transparent: true, opacity: 0.11, side: DoubleSide, depthWrite: false }));
    // Place the band at the lane position.
    band.position.set(0, y0, z);
    // Add the band to the scene.
    scene.add(band);
    // Make the dashed orange material for the limit lines.
    const dashed = new LineDashedMaterial({ color: 0xf58220, dashSize: 0.4, gapSize: 0.2, transparent: true, opacity: 1 });
    // Go through the upper and lower limit heights.
    for (const limit of [3 * S, -3 * S]) {
      // Draw each limit line twice, slightly apart, to make it thicker.
      for (const d of [0, 0.018]) {
        // Make the limit line across the lane.
        const l = line([new Vector3(-W / 2 - 0.15, y0 + limit + d, z), new Vector3(W / 2 + 0.15, y0 + limit + d, z)], dashed);
        // Work out the dash pattern of the line.
        l.computeLineDistances();
        // Add the limit line to the scene.
        scene.add(l);
      }
    }
    // Draw the centre line of the lane.
    scene.add(line([new Vector3(-W / 2 - 0.15, y0, z), new Vector3(W / 2 + 0.15, y0, z)], new LineBasicMaterial({ color: 0x8b969d, transparent: true, opacity: 0.55 * bright })));
    // Start a list for the points of the bell curve.
    const bell = [];
    // Build the bell curve at the right side of the lane.
    for (let yy = -3; yy <= 3.001; yy += 0.1) bell.push(new Vector3(W / 2 + 0.5 + Math.exp((-yy * yy) / 2) * 1.1, yy * S + y0, z));
    // Draw the bell curve in orange.
    scene.add(line(bell, new LineBasicMaterial({ color: 0xf58220, transparent: true, opacity: 0.8 * bright })));

    // Make the arrays that hold the positions and colours of the ribbon, and a list of triangles.
    const pos = new Float32Array(N * 2 * 3), col = new Float32Array(N * 2 * 3), index = [];
    // Build the triangles that join each pair of neighbouring points into a ribbon.
    for (let i = 0; i < N - 1; i += 1) { const a = 2 * i; index.push(a, a + 1, a + 2, a + 1, a + 3, a + 2); }
    // Make the shape of the ribbon.
    const ribbonShape = new BufferGeometry();
    // Give the shape its positions.
    ribbonShape.setAttribute('position', new BufferAttribute(pos, 3));
    // Give the shape its colours.
    ribbonShape.setAttribute('color', new BufferAttribute(col, 3));
    // Give the shape its triangles.
    ribbonShape.setIndex(index);
    // Make the ribbon from the shape, using the colour of each point.
    const ribbon = new Mesh(ribbonShape, new MeshBasicMaterial({ vertexColors: true, side: DoubleSide }));
    // Always draw the ribbon, even if the camera thinks it is outside the view.
    ribbon.frustumCulled = false;
    // Add the ribbon to the scene.
    scene.add(ribbon);
    // Make the group of dots, one dot for each point.
    const dots = new InstancedMesh(sphere, new MeshBasicMaterial({ color: 0xffffff }), N);
    // Always draw the dots.
    dots.frustumCulled = false;
    // Give the dots a starting colour.
    dots.setColorAt(0, WHITE);
    // Add the dots to the scene.
    scene.add(dots);

    // Make the lists of readings and of red flags.
    const vals = [], flag = [];
    // Fill the list with random readings, none flagged.
    for (let j = 0, p = 0; j < N; j += 1) { p = nextVal(p); vals.push(p); flag.push(false); }
    // Return everything this lane needs later.
    return { z, y0, bright, vals, flag, pos, col, ribbonShape, dots };
  });
  // Put a high reading in the alert lane.
  lanes[ALERT_LANE].vals[N - 22] = ALERT_V;
  // Mark that reading as flagged (red).
  lanes[ALERT_LANE].flag[N - 22] = true;

  // Make three rings that will pulse around the alert point.
  const rings = [0, 1, 2].map(() => {
    // Make one ring in red, invisible at first.
    const m = new Mesh(new RingGeometry(0.12, 0.18, 48), new MeshBasicMaterial({ color: 0xe0382f, transparent: true, opacity: 0, side: DoubleSide, depthWrite: false }));
    // Hide the ring for now.
    m.visible = false;
    // Always draw the ring when visible.
    m.frustumCulled = false;
    // Add the ring to the scene.
    scene.add(m);
    // Return the ring.
    return m;
  });
  // Make a small drawing area for the red glow.
  const spot = document.createElement('canvas');
  // Make it 128 pixels wide and high.
  spot.width = spot.height = 128;
  // Get the pen used to draw on it.
  const ctx = spot.getContext('2d');
  // Make a round colour fade, from the centre to the edge.
  const gradient = ctx.createRadialGradient(64, 64, 0, 64, 64, 64);
  // Start with a bright red-orange in the centre.
  gradient.addColorStop(0, 'rgba(255,90,70,.95)');
  // Make it a softer red part of the way out.
  gradient.addColorStop(0.35, 'rgba(224,56,47,.45)');
  // Fade to nothing at the edge.
  gradient.addColorStop(1, 'rgba(224,56,47,0)');
  // Use the fade as the colour to fill with.
  ctx.fillStyle = gradient;
  // Fill the whole drawing area with it.
  ctx.fillRect(0, 0, 128, 128);
  // Turn the drawing into a picture the 3D scene can use.
  const glowTexture = new CanvasTexture(spot);
  // Make the glow from that picture.
  const glow = new Sprite(new SpriteMaterial({ map: glowTexture, transparent: true, blending: AdditiveBlending, depthWrite: false, fog: false }));
  // Hide the glow for now.
  glow.visible = false;
  // Always draw the glow when visible.
  glow.frustumCulled = false;
  // Add the glow to the scene.
  scene.add(glow);

  // Set the starting values of the alert position, alert time, next alert time, step count, pointer position and size.
  let alertIdx = -1, alertAt = -99, nextAlert = reduce ? 1e9 : 3.2, steps = 0, tx = 0, ty = 0, w = 1, h = 1;
  // Make a reusable colour object.
  const colour = new Color();

  // Start the function that fits the drawing to the size of its box.
  function size() {
    // Take the width of the box.
    w = stage.clientWidth || 1;
    // Take the height of the box.
    h = stage.clientHeight || 1;
    // Resize the renderer.
    renderer.setSize(w, h, false);
    // Set the camera shape.
    camera.aspect = w / h;
    // Move the picture a little so the chart sits in a good place on the screen.
    camera.setViewOffset(w, h, 0, Math.round(h * (w / h < 1 ? 0.15 : 0.085)), w, h);
    // Update the camera with these values.
    camera.updateProjectionMatrix();
  }
  // Start the function that adds a new reading to every lane.
  function push(t) {
    // Go through every lane.
    lanes.forEach((lane, k) => {
      // Make the next reading from the last one.
      let v = nextVal(lane.vals[N - 1]);
      // Start with no alert.
      let flagged = false;
      // If it is time for an alert, use the high value and plan the next one.
      if (k === ALERT_LANE && t >= nextAlert) { v = ALERT_V; flagged = true; alertIdx = N; alertAt = t; nextAlert = t + 10 + Math.random() * 4; }
      // Remove the oldest reading and add the new one.
      lane.vals.shift(); lane.flag.shift(); lane.vals.push(v); lane.flag.push(flagged);
    });
    // Move the alert point one step along.
    if (alertIdx > 0) alertIdx -= 1;
  }
  // Helper that works out where the alert point is in the 3D scene.
  const alertPoint = (phase) => new Vector3(-W / 2 + (alertIdx - phase) * DX, ALERT_V * S + lanes[ALERT_LANE].y0, lanes[ALERT_LANE].z);
  // Helper that turns a 3D position into a position on the screen.
  const project = (v) => { const p = v.clone().project(camera); return { x: (p.x * 0.5 + 0.5) * w, y: (-p.y * 0.5 + 0.5) * h }; };
  // Start the function that puts the callout box next to a point.
  function place(p) {
    // Take the box inside the callout.
    const box = callout.firstElementChild;
    // Take its width.
    const width = box.offsetWidth || 236;
    // Decide whether it should flip to the left side to stay on screen.
    const flip = p.x > w - width - 60;
    // Work out where it should start.
    const left = p.x + (flip ? -(width + 20) : 20);
    // Keep it inside the screen.
    const kept = Math.max(8, Math.min(w - width - 8, left));
    // Add or remove the flip style.
    callout.classList.toggle('flip', flip);
    // Add or remove the moved style.
    callout.classList.toggle('moved', Math.abs(kept - left) > 2);
    // Shift the box so it stays on screen.
    box.style.transform = `translateX(${Math.round(kept - left)}px)`;
    // Move the callout to the point.
    callout.style.transform = `translate(${Math.round(p.x)}px,${Math.round(p.y)}px)`;
  }

  // Start the function that draws one frame of the animation.
  function frame(t) {
    // Work out how far the line has slid between steps.
    const phase = reduce ? 0 : (t * RATE) % 1;
    // Work out how many steps should have happened by now.
    const want = reduce ? 0 : Math.floor(t * RATE);
    // Add the missing steps.
    while (steps < want) { steps += 1; push(t); }
    // Set the camera distance, further on narrow screens.
    const dist = w / h < 1 ? 1.3 : 1;
    // Move the camera slowly with time and the pointer.
    camera.position.set((-1.6 + Math.sin(t * 0.13) * 1.2 + tx * 1.3) * dist, (7.9 + Math.sin(t * 0.09) * 0.3 - ty * 0.6) * dist, 14.6 * dist);
    // Point the camera at the middle of the charts.
    camera.lookAt(0.9, 1.3, -4.6);
    // Update the camera position.
    camera.updateMatrixWorld();

    // Go through each lane.
    for (const lane of lanes) {
      // Go through each point in the lane.
      for (let i = 0; i < N; i += 1) {
        // Work out the position, fade and flag of the point.
        const x = -W / 2 + (i - phase) * DX, y = lane.vals[i] * S + lane.y0, fade = smooth((W / 2 - Math.abs(x) + 0.2) / 2.4), flagged = lane.flag[i];
        // Work out where this point sits in the arrays.
        const a = i * 6, half = 0.05;
        // Update the ribbon position.
        lane.pos.set([x, y + half, lane.z, x, y - half, lane.z], a);
        // Work out the colour of the ribbon, faded near the edges.
        colour.copy(WHITE).multiplyScalar(lane.bright).lerp(BG, 1 - fade);
        // Update the ribbon colour.
        lane.col.set([colour.r, colour.g, colour.b, colour.r, colour.g, colour.b], a);
        // Move the dot to the point position.
        dummy.position.set(x, y, lane.z);
        // Set the dot size, bigger for flagged points.
        dummy.scale.setScalar(Math.max(0.0001, fade) * (flagged ? 2.6 : 1.15));
        // Save the dot position.
        dummy.updateMatrix();
        // Give the dot its position.
        lane.dots.setMatrixAt(i, dummy.matrix);
        // Choose red for flagged points, otherwise white.
        if (flagged) colour.copy(RED); else colour.copy(WHITE).multiplyScalar(lane.bright);
        // Give the dot its colour.
        lane.dots.setColorAt(i, colour);
      }
      // Tell the renderer the ribbon positions changed.
      lane.ribbonShape.attributes.position.needsUpdate = true;
      // Tell the renderer the ribbon colours changed.
      lane.ribbonShape.attributes.color.needsUpdate = true;
      // Tell the renderer the dot positions changed.
      lane.dots.instanceMatrix.needsUpdate = true;
      // Tell the renderer the dot colours changed.
      lane.dots.instanceColor.needsUpdate = true;
    }

    // Work out how long ago the alert started.
    const age = t - alertAt;
    // Go through the three rings.
    rings.forEach((ring, i) => {
      // Work out how far this ring is in its life.
      const a = age - i * 0.42;
      // Show the ring only while it is in its life time.
      ring.visible = !(reduce || alertIdx < 0 || a < 0 || a > 1.5);
      // If the ring is hidden, do nothing more.
      if (!ring.visible) return;
      // Put the ring on the alert point.
      ring.position.copy(alertPoint(phase));
      // Turn the ring to face the camera.
      ring.quaternion.copy(camera.quaternion);
      // Make the ring grow.
      ring.scale.setScalar(0.7 + a * 5.2);
      // Make the ring fade as it grows.
      ring.material.opacity = (1 - a / 1.5) * 0.9;
    });
    // Go through the lane labels.
    labels.forEach((label, k) => {
      // Work out where the label should be on the screen.
      const p = project(new Vector3(-W / 2 + 0.1, 3.4 * S + lanes[k].y0, lanes[k].z));
      // Move the label there.
      label.style.transform = `translate(${Math.round(p.x)}px,${Math.round(p.y - 14)}px)`;
      // Hide labels that would go behind the page header and fade the others.
      label.style.opacity = p.y - 14 < 104 ? 0 : Math.max(0.4, lanes[k].bright);
    });
    // When motion is reduced, keep the alert point fixed.
    if (reduce) alertIdx = N - 22;
    // Show the glow while the alert is new.
    glow.visible = alertIdx >= 0 && (reduce || age < 9);
    // If the glow is shown, update it.
    if (glow.visible) {
      // Put the glow on the alert point.
      glow.position.copy(alertPoint(phase));
      // Work out its size, pulsing and shrinking with time.
      const gs = reduce ? 2.4 : (1.9 + Math.sin(t * 5) * 0.35) * (1 - smooth((age - 6.5) / 2.5));
      // Set the glow size.
      glow.scale.set(gs, gs, 1);
    }
    // With reduced motion, show the callout still.
    if (reduce) { place(project(alertPoint(0))); callout.style.opacity = 1; }
    // Otherwise, show the callout only in the first 5.2 seconds of an alert.
    else if (alertIdx >= 0 && age >= 0 && age < 5.2) {
      // Place the callout next to the alert point.
      place(project(alertPoint(phase)));
      // Fade the callout in and out.
      callout.style.opacity = (smooth(age / 0.5) * (1 - smooth((age - 4.4) / 0.8))).toFixed(3);
    // Otherwise hide the callout.
    } else callout.style.opacity = 0;
    // Draw the scene.
    renderer.render(scene, camera);
  }

  // Helper that fits the drawing again when the window changes size.
  const onResize = () => { size(); if (reduce) frame(0); };
  // Helper that remembers where the pointer is.
  const onPointer = (e) => {
    // Get the box of the stage on the screen.
    const r = stage.getBoundingClientRect();
    // Work out the horizontal pointer position from -1 to 1.
    tx = ((e.clientX - r.left) / r.width - 0.5) * 2;
    // Work out the vertical pointer position from -1 to 1.
    ty = ((e.clientY - r.top) / r.height - 0.5) * 2;
  };
  // Fit the drawing to the box now.
  size();
  // Listen for the window being resized.
  window.addEventListener('resize', onResize);
  // Listen for the pointer moving over the stage.
  stage.addEventListener('pointermove', onPointer);

  // Keep the number of the next frame request.
  let request = 0;
  // With reduced motion, draw one still frame.
  if (reduce) frame(0);
  // Otherwise start the animation.
  else {
    // Remember the last time and the animation time.
    let last = performance.now(), time = 0;
    // Start the function that runs for every frame.
    const loop = (now) => {
      // Add the time passed, up to a limit.
      time += Math.max(0, Math.min((now - last) / 1000, 0.1));
      // Remember the time of this frame.
      last = now;
      // Draw the frame.
      frame(time);
      // Ask the browser to run the function again for the next frame.
      request = requestAnimationFrame(loop);
    };
    // Start the animation.
    request = requestAnimationFrame(loop);
  }

  // Return a function that stops the animation.
  return () => {
    // Stop asking for new frames.
    cancelAnimationFrame(request);
    // Stop listening to resize.
    window.removeEventListener('resize', onResize);
    // Stop listening to the pointer.
    stage.removeEventListener('pointermove', onPointer);
    // Free the memory of every shape and material.
    scene.traverse((thing) => { thing.geometry?.dispose?.(); thing.material?.dispose?.(); });
    // Free the glow picture.
    glowTexture.dispose();
    // Free the renderer.
    renderer.dispose();
  };
}
