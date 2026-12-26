// The 3D view: the arms where their joint angles put them, every rigid body where OptiTrack
// sees it. Lengths in mm, in the robot's base_link: x forward, y left, z up.
// Drawn on a 2D canvas, far things first; there is little enough to draw for that.

const V = {
  add: (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]],
  sub: (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]],
  mul: (a, k) => [a[0] * k, a[1] * k, a[2] * k],
  dot: (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2],
  cross: (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]],
  unit: (a) => V.mul(a, 1 / (Math.hypot(...a) || 1)),
};
// A pose is {p, x, y, z}: a place and three axes.
const pose = {
  of: ([px, py, pz, w, x, y, z]) => ({
    p: [px, py, pz],
    x: [1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)],
    y: [2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)],
    z: [2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)],
  }),
  turn: (T, v) => V.add(V.add(V.mul(T.x, v[0]), V.mul(T.y, v[1])), V.mul(T.z, v[2])),
  at: (T, v) => V.add(T.p, pose.turn(T, v)),
  then: (A, B) => ({ p: pose.at(A, B.p), x: pose.turn(A, B.x), y: pose.turn(A, B.y), z: pose.turn(A, B.z) }),
};
const ORIGIN = { p: [0, 0, 0], x: [1, 0, 0], y: [0, 1, 0], z: [0, 0, 1] };

function about([ax, ay, az], angle) {
  const [c, s] = [Math.cos(angle), Math.sin(angle)];
  const turned = (v) => {
    const axis = [ax, ay, az];
    const along = V.mul(axis, V.dot(axis, v) * (1 - c));
    return V.add(V.add(V.mul(v, c), V.mul(V.cross(axis, v), s)), along);
  };
  return { p: [0, 0, 0], x: turned([1, 0, 0]), y: turned([0, 1, 0]), z: turned([0, 0, 1]) };
}

// The joints of one arm, and its TCP: z out of the hand, the fingers open along x.
function arm(side, q, feed) {
  let T = ORIGIN;
  const points = [];
  feed.chain[side].forEach(([step, axis], j) => {
    const k = side === "left" ? j : j + 7;
    T = pose.then({ ...T, p: pose.at(T, step) }, about(axis, ((q[k] + feed.offsets[k]) * Math.PI) / 180));
    points.push(T.p);
  });
  const tcp = { p: pose.at(T, feed.tcp[side]), x: V.mul(T.y, -1), y: V.mul(T.x, -1), z: V.mul(T.z, -1) };
  return { points, tcp };
}

const shades = new Map();
function shade(name, light) {
  const key = `${color(name)} ${light.toFixed(2)}`;
  if (!shades.has(key)) {
    const [r, g, b] = color(name).match(/[\d.]+/g).map(Number);
    shades.set(key, `rgb(${[r, g, b].map((v) => Math.round(v * light)).join(" ")})`);
  }
  return shades.get(key);
}

// A solid with flat ends: an outline in x and y, from z = a to z = b.
function prism(out, T, outline, a, b, name) {
  const ring = (z) => outline.map(([x, y]) => pose.at(T, [x, y, z]));
  const [low, high] = [ring(a), ring(b)];
  const faces = [low.slice().reverse(), high];
  outline.forEach((_, i) => {
    const k = (i + 1) % outline.length;
    faces.push([low[i], low[k], high[k], high[i]]);
  });
  for (const pts of faces) out.push({ pts, name });
}
const box = (x, y) => [[x[0], y[0]], [x[1], y[0]], [x[1], y[1]], [x[0], y[1]]];
const HALF = 11; // mm, of the cube that stands for an object: its real shape is not known here
const TRAIL_S = 5;

function solids(run, index) {
  const { feed, hello } = run;
  const out = [];
  const places = {};
  const known = hello.feed;
  const seen = (body) => {
    // The last place it was seen, for up to a second.
    for (let i = index; i >= Math.max(0, index - known.hz); i--)
      if (feed.pose[body]?.[i]) return { T: pose.of(feed.pose[body][i]), old: i < index - 2 };
    return null;
  };
  for (let x = 0; x <= 700; x += 100)
    out.push({ line: [[x, -400, 380], [x, 400, 380]], name: "grid", width: 0, back: true });
  for (let y = -400; y <= 400; y += 100)
    out.push({ line: [[0, y, 380], [700, y, 380]], name: "grid", width: 0, back: true });
  prism(out, ORIGIN, box([-60, 60], [-45, 45]), 380, 800, "none");
  prism(out, ORIGIN, box([-45, 45], [-85, 85]), 780, 865, "none");

  const q = feed.q[index];
  const grip = feed.grip[index];
  const hands = {};
  for (const side of ["left", "right"]) {
    const body = seen(side);
    if (q) {
      const { points, tcp } = arm(side, q, known);
      hands[side] = tcp;
      const wrist = pose.at(tcp, [0, 0, -120]);
      out.push({ line: [...points.slice(0, 6), wrist], name: side, width: 58, soft: true });
      const open = clamp(grip?.[side === "left" ? 0 : 1] ?? 0.5, 0, 1) * 45;
      prism(out, tcp, box([-62, 62], [-24, 24]), -150, -75, side);
      for (const s of [-1, 1])
        prism(out, tcp, box([s * open, s * (open + 13)].sort((a, b) => a - b), [-11, 11]), -75, 12, side);
    }
    if (body && known.frames[side]) {
      const T = pose.then(body.T, pose.of(known.frames[side]));
      const mark = [T.x, T.y, T.z].flatMap((axis) => [
        { line: [V.add(T.p, V.mul(axis, -22)), V.add(T.p, V.mul(axis, 22))], name: "ink", width: 0, thick: 2, over: true },
      ]);
      out.push(...mark);
      if (hands[side]) out.push({ line: [hands[side].p, T.p], name: "critical", width: 0, thick: 2.5, over: true });
    }
  }

  for (const body of Object.keys(feed.pose)) {
    const one = seen(body);
    if (!one) continue;
    places[body] = one.T.p;
    if (hands[body]) continue; // the arm is drawn already
    const name = one.old ? "none" : bodyColor(body);
    prism(out, one.T, box([-HALF, HALF], [-HALF, HALF]), -HALF, HALF, name);
    for (const axis of [one.T.x, one.T.y, one.T.z])
      out.push({ line: [V.add(one.T.p, V.mul(axis, HALF)), V.add(one.T.p, V.mul(axis, 2.4 * HALF))], name, width: 0, thick: 2 });
    const trail = [];
    for (let i = Math.max(0, index - TRAIL_S * known.hz); i <= index; i += 2)
      if (feed.pose[body][i]) trail.push(feed.pose[body][i].slice(0, 3));
    if (trail.length > 1) out.push({ line: trail, name, width: 0, thick: 1.5, over: true });
  }
  return { out, hands, places };
}

// `eye` looks at `target`; `zoom` is the focal length as a share of the picture's size.
function render(g, W, H, solid, { eye, target, zoom }, up = [0, 0, 1]) {
  const ahead = V.unit(V.sub(target, eye));
  const side = V.unit(V.cross(ahead, up));
  const top = V.cross(side, ahead);
  const f = zoom * Math.min(W, H);
  const see = (v) => {
    const d = V.sub(v, eye);
    const depth = V.dot(d, ahead);
    return [W / 2 + (f * V.dot(d, side)) / depth, H / 2 - (f * V.dot(d, top)) / depth, depth];
  };
  const sun = V.unit([0.4, 0.5, 1]);
  const jobs = [];
  for (const s of solid) {
    const pts = (s.pts ?? s.line).map(see);
    if (pts.some((p) => p[2] < 25)) continue;
    const depth = pts.reduce((sum, p) => sum + p[2], 0) / pts.length;
    let light = 1;
    if (s.pts) {
      const [a, b, c] = s.pts;
      const normal = V.unit(V.cross(V.sub(b, a), V.sub(c, b)));
      if (V.dot(normal, V.sub(a, eye)) > 0) continue; // its back is to us
      light = 0.74 + 0.26 * V.dot(normal, sun);
    }
    jobs.push({ s, pts, light, order: s.back ? 1e9 : s.over ? -1 : depth, depth });
  }
  jobs.sort((a, b) => b.order - a.order);
  g.lineJoin = g.lineCap = "round";
  for (const { s, pts, light, depth } of jobs) {
    g.beginPath();
    pts.forEach(([x, y], i) => (i ? g.lineTo(x, y) : g.moveTo(x, y)));
    if (s.pts) {
      g.closePath();
      g.fillStyle = shade(s.name, light);
      g.fill();
      g.strokeStyle = shade(s.name, light * 0.86);
      g.lineWidth = 0.7;
      g.stroke();
    } else {
      g.strokeStyle = color(s.name);
      g.globalAlpha = s.soft ? 0.42 : 1;
      g.lineWidth = s.width ? (f * s.width) / depth : (s.thick ?? 1);
      g.stroke();
      g.globalAlpha = 1;
    }
  }
  return see;
}

const VIEWS = {
  all: { target: [230, 0, 690], turn: 0.62, tilt: 0.42, far: 1500 },
  close: { target: null, turn: 0.9, tilt: 0.35, far: 520 },
};
const orbit = { view: "all", ...VIEWS.all };
const aim = () => ($("close").textContent = `跟著${names([app.body])}`);

function drawScene() {
  const [g, W, H] = canvas($("scene"));
  const { feed, hello } = S.run;
  if (!feed.t.length || !hello.feed) return;
  const { out, places } = solids(S.run, S.run.at(S.t, feed.t));
  if (orbit.view === "close" && places[app.body]) orbit.last = places[app.body];
  const target = orbit.target ?? orbit.last ?? VIEWS.all.target;
  const flat = Math.cos(orbit.tilt);
  const from = [flat * Math.cos(orbit.turn), flat * Math.sin(orbit.turn), Math.sin(orbit.tilt)];
  const see = render(g, W, H, out, { eye: V.add(target, V.mul(from, orbit.far)), target, zoom: 1.75 });
  g.font = g.font.replace("12.5px", "13px");
  const written = [];
  for (const [body, place] of Object.entries(places)) {
    if (STREAMS[body] && body !== app.body) continue;
    const [x, y0, depth] = see(V.add(place, [0, 0, 1.6 * HALF]));
    if (depth < 25) continue;
    // Above the body and the names already there, or below them where the picture ends.
    const taken = (at) => written.some(([u, v]) => Math.abs(u - x) < 80 && Math.abs(v - at) < 15);
    const first = Math.max(y0 - 8, 14);
    let y = first;
    while (y >= 14 && taken(y)) y -= 15;
    if (y < 14) for (y = first; taken(y); ) y += 15;
    written.push([x, y]);
    g.textAlign = "center";
    g.lineWidth = 4;
    g.strokeStyle = color("surface");
    g.strokeText(bodyName(body), x, y);
    g.fillStyle = color("ink");
    g.fillText(bodyName(body), x, y);
  }
}

function setupScene() {
  aim();
  const el = $("scene");
  const held = new Map();
  let apart = 0;
  const gap = () => {
    const [a, b] = [...held.values()];
    return Math.hypot(a.x - b.x, a.y - b.y);
  };
  el.addEventListener("pointerdown", (e) => {
    el.setPointerCapture(e.pointerId);
    held.set(e.pointerId, { x: e.clientX, y: e.clientY });
    if (held.size === 2) apart = gap();
  });
  el.addEventListener("pointermove", (e) => {
    const was = held.get(e.pointerId);
    if (!was) return;
    held.set(e.pointerId, { x: e.clientX, y: e.clientY });
    if (held.size === 2) {
      orbit.far = clamp((orbit.far * apart) / gap(), 150, 4000);
      apart = gap();
    } else {
      orbit.turn -= (e.clientX - was.x) * 0.01;
      orbit.tilt = clamp(orbit.tilt + (e.clientY - was.y) * 0.01, -1.4, 1.5);
    }
    redraw();
  });
  for (const name of ["pointerup", "pointercancel"])
    el.addEventListener(name, (e) => held.delete(e.pointerId));
  el.addEventListener(
    "wheel",
    (e) => {
      e.preventDefault();
      orbit.far = clamp(orbit.far * Math.exp(e.deltaY * 0.001), 150, 4000);
      redraw();
    },
    { passive: false },
  );
  for (const button of document.querySelectorAll("[data-view]"))
    button.addEventListener("click", () => {
      Object.assign(orbit, { view: button.dataset.view, last: null }, VIEWS[button.dataset.view]);
      for (const other of document.querySelectorAll("[data-view]"))
        other.setAttribute("aria-pressed", other === button);
      redraw();
    });
}
