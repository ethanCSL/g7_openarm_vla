// The signals over time, all on one time axis: the curves that were picked, and whether every
// stream arrived. A click shows that moment in every panel.

const JOINTS = Array.from({ length: 14 }, (_, j) => j);
const jointLines = (key) => (run) => ({
  t: run.feed.t,
  lines: JOINTS.map((j) => ({
    name: joint(j),
    color: j < 7 ? "left" : "right",
    value: (i) => run.feed[key][i]?.[j],
  })),
});
const poseOf = (run, body, i) => run.feed.pose[body]?.[i];
// mm/s between two samples: a marker that jumps, or that Motive mixes up, stands out.
const speed = (run, body, i) => {
  const [a, b] = [poseOf(run, body, i - 1), poseOf(run, body, i)];
  const dt = run.feed.t[i] - run.feed.t[i - 1];
  return a && b && dt < 0.25 ? Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]) / dt : null;
};
const CURVES = {
  lag: {
    name: "關節誤差",
    unit: "°",
    least: 4,
    both: true,
    limit: (hello) => `${num(hello.held_back_deg, 1)}°`,
    at: (hello) => hello.held_back_deg,
    data: jointLines("lag"),
  },
  off: {
    name: "mocap 與關節角",
    unit: " mm",
    least: 10,
    limit: (hello) => `${num(hello.off_mm, 0)} mm`,
    at: (hello) => hello.off_mm,
    data: (run) => ({
      t: run.snaps.map((s) => s.t),
      lines: ["left", "right"].map((side) => ({
        name: side === "left" ? "左" : "右",
        color: side,
        value: (i) => run.snaps[i].feed?.off?.[side]?.[0],
      })),
    }),
  },
  place: {
    name: "剛體位置",
    title: () => `${bodyName(app.body)}${STREAMS[app.body] ? "" : " "}的位置`,
    note: "mm，以底座為原點",
    unit: "",
    digits: 0,
    least: 40,
    free: true,
    data: (run) => ({
      t: run.feed.t,
      lines: ["x", "y", "z"].map((name, k) => ({
        name,
        math: true,
        color: bodyColor(app.body),
        value: (i) => poseOf(run, app.body, i)?.[k],
      })),
    }),
  },
  speed: {
    name: "剛體速度",
    unit: " mm/s",
    digits: 0,
    least: 100,
    data: (run) => ({
      t: run.feed.t,
      lines: Object.keys(run.feed.pose).map((body) => ({
        name: bodyName(body),
        color: bodyColor(body),
        value: (i) => (i ? speed(run, body, i) : null),
      })),
    }),
  },
  tau: { name: "馬達力矩", unit: " Nm", least: 4, both: true, data: jointLines("tau") },
  q: { name: "關節角度", unit: "°", free: true, digits: 0, data: jointLines("q") },
  grip: {
    name: "夾爪開度",
    unit: "%",
    least: 100,
    digits: 0,
    data: (run) => ({
      t: run.feed.t,
      lines: [0, 1].map((k) => ({
        name: k ? "右" : "左",
        color: k ? "right" : "left",
        value: (i) => (run.feed.grip[i] ? run.feed.grip[i][k] * 100 : null),
      })),
    }),
  },
};
const ticks = (low, high, step) => {
  const out = [];
  for (let v = Math.ceil(low / step) * step; v <= high + 1e-9; v += step) out.push(v);
  return out;
};
const nice = (span, count) => {
  const raw = span / count;
  const base = 10 ** Math.floor(Math.log10(raw));
  return [1, 2, 5, 10].map((k) => k * base).find((v) => v >= raw);
};

const LOW = 24; // the least height of a curve
const HEAD = 26; // above every curve: its name and its value
const SPANS = [10, 30, 60, 120];
const curves = {
  span: lasting.get("span") ?? 30,
  shown: (lasting.get("curves") ?? ["lag", "off", "speed"]).filter((k) => CURVES[k]),
  hover: null,
  end: null, // where the window stands still, while a moment is looked at live
  L: 62,
  R: 62,
};

function curveWindow() {
  const { run } = S;
  if (app.review || run.hello.kind !== "live") {
    const span = Math.max(run.end - run.start, 5);
    return [run.start, run.start + span];
  }
  const end = app.cursor == null ? run.end : (curves.end ?? run.end);
  return [end - curves.span, end];
}

function drawCurves() {
  const [g, W, H] = canvas($("curves"));
  const { run, hello } = S;
  const { L, R } = curves;
  const [from, to] = curveWindow();
  const X = (t) => L + ((t - from) / (to - from)) * (W - L - R);
  const T = (x) => from + ((x - L) / (W - L - R)) * (to - from);
  const live = !app.review && hello.kind === "live";
  const text = (words, x, y, tone = "soft", align = "left") => {
    g.fillStyle = color(tone);
    g.textAlign = align;
    g.fillText(words, x, y);
  };
  const dt = hello.period;
  const [a, b] = [run.at(from), run.at(to)];
  const pointed = curves.hover && curves.hover.x >= L && curves.hover.x <= W - R ? curves.hover : null;
  const time = pointed ? T(pointed.x) : S.t;
  const now = run.snaps[run.at(time)];

  const band = (y, h, key, tone) => {
    let first = a;
    for (let i = a + 1; i <= b + 1; i++) {
      const same = i <= b && key(run.snaps[i]) === key(run.snaps[first]) && run.snaps[i].t - run.snaps[i - 1].t < 3 * dt;
      if (same) continue;
      const fill = tone(key(run.snaps[first]));
      const x0 = Math.max(X(run.snaps[first].t - dt), L);
      const x1 = X(run.snaps[i - 1].t);
      if (fill && x1 > L) {
        g.fillStyle = color(fill);
        g.fillRect(x0, y, Math.max(x1 - x0 - (i <= b ? 1 : 0), 1), h);
      }
      first = i;
    }
  };

  let y = 0;
  const all = Object.keys(S.snap.streams);
  // With many bodies in Motive, those that this task does without are left out.
  const lanes = all.length > 9 ? all.filter((name) => STREAMS[name] || needed(name)) : all;
  const row = 14;
  const foot = lanes.length * row + 24;
  const count = curves.shown.length;
  const h = Math.max((H - y - foot) / Math.max(count, 1) - HEAD - 9, LOW);
  // More curves than fit make the page longer.
  $("curves").parentElement.style.setProperty("--need", `${foot + count * (HEAD + LOW + 9)}px`);
  for (const key of curves.shown) {
    curve(CURVES[key], y + HEAD, h);
    y += HEAD + h + 9;
  }

  function curve(def, top, high) {
    const { t, lines } = def.data(run);
    if (!t.length) return;
    const [i0, i1] = [run.at(from, t), run.at(to, t)];
    let [low, up] = [Infinity, -Infinity];
    for (const line of lines)
      for (let i = i0; i <= i1; i++) {
        const v = line.value(i);
        if (v == null) continue;
        if (v < low) low = v;
        if (v > up) up = v;
      }
    if (low > up) [low, up] = [0, 0];
    const least = def.least ?? 10;
    if (def.both) {
      up = Math.max(Math.abs(low), Math.abs(up), least) * 1.08;
      low = -up;
    } else if (def.free) {
      const more = Math.max(least - (up - low), (up - low) * 0.12) / 2;
      [low, up] = [low - more, up + more];
    } else [low, up] = [0, Math.max(up * 1.08, least)];
    const Y = (v) => top + high - ((v - low) / (up - low)) * high;

    g.lineWidth = 1;
    let below = Infinity;
    for (const v of ticks(low, up, nice(up - low, Math.max(high / 26, def.both ? 1 : 2.5)))) {
      g.strokeStyle = color(Math.abs(v) < 1e-9 ? "axis" : "grid");
      g.beginPath();
      g.moveTo(L, Math.round(Y(v)) + 0.5);
      g.lineTo(W - R, Math.round(Y(v)) + 0.5);
      g.stroke();
      if (below - Y(v) < 12) continue;
      text(num(v, 0), L - 6, Y(v) + 4, "soft", "right");
      below = Y(v);
    }
    const title = def.title?.() ?? def.name;
    text(title, 0, top - 11, "ink");
    const after = g.measureText(title).width + 14;
    if (def.limit) {
      const limit = def.at(hello);
      g.strokeStyle = color("soft");
      g.setLineDash([6, 4]);
      for (const v of [limit, -limit]) {
        if (v < low || v > up) continue;
        g.beginPath();
        g.moveTo(L, Y(v));
        g.lineTo(W - R, Y(v));
        g.stroke();
      }
      g.setLineDash([]);
    }

    // The line that is told: the one under the pointer, else the largest.
    const at = run.at(time, t);
    const values = lines.map((line) => line.value(at));
    const here = pointed && pointed.y >= top - 4 && pointed.y <= top + high + 4;
    let main = -1;
    values.forEach((v, k) => {
      if (v == null) return;
      const score = here ? -Math.abs(Y(v) - pointed.y) : Math.abs(v);
      if (main < 0 || score > main.score) main = { k, score };
    });
    main = main === -1 ? -1 : main.k;

    g.save();
    g.beginPath();
    g.rect(L, top - 1, W - L - R, high + 2);
    g.clip();
    g.lineJoin = "round";
    const hole = 3 * (t.length > 1 ? Math.max(t[1] - t[0], 1 / hello.feed.hz) : 1);
    const trace = (line) => {
      g.beginPath();
      let pen = false;
      for (let i = i0; i <= i1; i++) {
        const v = line.value(i);
        if (v == null || (i > i0 && t[i] - t[i - 1] > hole)) pen = false;
        if (v == null) continue;
        if (pen) g.lineTo(X(t[i]), Y(v));
        else g.moveTo(X(t[i]), Y(v));
        pen = true;
      }
      g.stroke();
    };
    const many = lines.length > 6;
    lines.forEach((line, k) => {
      if (k === main) return;
      g.strokeStyle = color(line.color);
      g.globalAlpha = many ? 0.4 : 1;
      g.lineWidth = many ? 1 : 2;
      trace(line);
    });
    g.globalAlpha = 1;
    if (main >= 0) {
      g.strokeStyle = color(lines[main].color);
      g.lineWidth = 2;
      trace(lines[main]);
      g.beginPath();
      g.arc(X(t[at]), Y(values[main]), 4, 0, 7);
      g.fillStyle = color(lines[main].color);
      g.fill();
    }
    g.restore();
    const aside = (used) => {
      const note = def.limit ? `超過 ${def.limit(hello)} 會警告` : def.note;
      if (note && after + g.measureText(note).width + 12 < W - used) text(note, after, top - 11);
    };
    if (lines[0]?.math) {
      aside(0);
      // x, y and z have one colour: each is named where it ends.
      const ends = lines
        .map((line, k) => ({ line, v: values[k] }))
        .filter((e) => e.v != null)
        .sort((a, b) => b.v - a.v);
      let above = -Infinity;
      ends.forEach((e, k) => {
        const room = top + high + 4 - (ends.length - 1 - k) * 15;
        above = Math.min(Math.max(Y(e.v) + 4, above + 15), room);
        formula(g, e.line.name, W - R + 10, above, "soft");
        text(num(e.v, 0), W, above, "ink", "right");
      });
      return;
    }
    const told = (k) => `${num(values[k], def.digits ?? 1)}${def.unit}`;
    const words = lines.length === 2 ? [0, 1] : main < 0 ? [] : [main];
    const last = words.map((k) => `${lines[k].name} ${told(k)}`).join("　") || "–";
    text(last, W, top - 11, "ink", "right");
    aside(g.measureText(last).width);
  }

  // the streams: quiet while they arrive, loud where they do not
  y = H - foot + 4;
  g.font = g.font.replace("12.5px", "11.5px");
  lanes.forEach((name) => {
    const { level, hz } = now.streams[name] ?? { level: 2 };
    text(short(g, bodyName(name), L - 6), 0, y + 10);
    text(level === 2 ? "中斷" : `${hz} Hz`, W, y + 10, level ? "ink" : "soft", "right");
    band(y + 2, 8, (s) => s.streams[name]?.level, (v) => ["none", "warning", "critical"][v]);
    y += row;
  });

  g.font = g.font.replace("11.5px", "12.5px");

  // the time axis
  const step = nice(to - from, Math.max((W - L - R) / 80, 2));
  if (live)
    for (const back of ticks(0, to - from - step * 0.3, step))
      text(back ? `−${num(back, 0)} 秒` : app.cursor == null ? "現在" : clockText(clockAt(to)), X(to - back), H - 2, "soft", "center");
  else
    for (const at of ticks(0, to - from, step)) text(`${num(at, 0)} 秒`, X(from + at), H - 2, "soft", "center");
  if (pointed || app.cursor != null) {
    g.fillStyle = color("ink");
    g.fillRect(Math.round(X(pointed ? time : S.t)), 0, 1.5, H - 16);
  }
  const words = pointed && live ? `${num(time - to, 1)} 秒` : pointed ? `${num(time - from, 1)} 秒` : "";
  $("hover").textContent = words;
}

// A name of Motive's may be longer than its place.
function short(g, words, width) {
  if (g.measureText(words).width <= width) return words;
  let n = words.length;
  while (n > 1 && g.measureText(`${words.slice(0, n)}…`).width > width) n--;
  return `${words.slice(0, n)}…`;
}

// A letter as LaTeX sets it, from the symbols in index.html, on a canvas.
const outlines = new Map();
function formula(g, name, x, y, tone) {
  if (!outlines.has(name)) {
    const d = [...$(`m-${name}`).querySelectorAll("path")].map((p) => p.getAttribute("d")).join("");
    outlines.set(name, new Path2D(d));
  }
  g.save();
  g.translate(x, y);
  g.scale(0.0155, -0.0155);
  g.fillStyle = color(tone);
  g.fill(outlines.get(name));
  g.restore();
}

const clockAt = (t) => {
  const last = S.run.snaps.at(-1);
  return last.clock == null ? t : last.clock - last.t + t;
};

function setupCurves() {
  const el = $("curves");
  const pick = $("pick");
  pick.innerHTML = Object.entries(CURVES)
    .map(([key, { name }]) => `<button type="button" class="chip" data-curve="${key}">${name}</button>`)
    .join("");
  const mark = () => {
    for (const chip of pick.children) chip.setAttribute("aria-pressed", curves.shown.includes(chip.dataset.curve));
  };
  mark();
  pick.addEventListener("click", (e) => {
    const key = e.target.dataset.curve;
    if (!key) return;
    const on = new Set(curves.shown);
    if (!on.delete(key)) on.add(key);
    curves.shown = Object.keys(CURVES).filter((k) => on.has(k));
    lasting.set("curves", curves.shown);
    mark();
    redraw();
  });
  const span = $("span");
  span.innerHTML = SPANS.map((s) => `<option value="${s}">最近 ${s} 秒</option>`).join("");
  span.value = curves.span;
  span.addEventListener("change", () => {
    curves.span = Number(span.value);
    lasting.set("span", curves.span);
    redraw();
  });
  const point = (e) => {
    curves.hover = { x: e.offsetX, y: e.offsetY };
    if (e.buttons && e.offsetX > curves.L && S.run) {
      const [from, to] = curveWindow();
      const t = from + ((e.offsetX - curves.L) / (el.clientWidth - curves.L - curves.R)) * (to - from);
      stopAt(clamp(t, from, to), to);
    }
    redraw();
  };
  el.addEventListener("pointerdown", (e) => {
    el.setPointerCapture(e.pointerId);
    point(e);
  });
  el.addEventListener("pointermove", point);
  el.addEventListener("pointerleave", () => {
    curves.hover = null;
    redraw();
  });
}
