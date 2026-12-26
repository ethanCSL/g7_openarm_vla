// Where the panels are. They tile the window as in a docking desktop: a panel is dragged by
// its first line onto another one, beside it or in its place, and the gaps between panels are
// dragged to change their sizes. What is next to it gives way, so nothing overlaps and no hole
// is left. The layout is a tree of rows and columns, with sizes as shares, so it fits a window
// of any size. A narrow window shows the panels below one another instead.

// The least width and height at which a panel is still of use, in px.
const PANELS = {
  collect: [230, 150],
  programs: [220, 110],
  status: [170, 112],
  scene: [170, 140],
  mocap: [240, 110],
  signals: [300, 200],
  cameras: [130, 110],
  lists: [190, 90],
};
const GAP = 10;
const EDGE = 16; // px at the rim of the window where a panel becomes a whole row or column

const split = (dir, ...parts) => ({ dir, sizes: parts.map((p) => p[0]), parts: parts.map((p) => p[1]) });
const USUAL = split(
  "row",
  [0.213, split("column", [0.468, "collect"], [0.532, "programs"])],
  [
    0.547,
    split("column", [0.14, "status"], [0.35, split("row", [0.46, "scene"], [0.54, "mocap"])], [0.51, "signals"]),
  ],
  [0.24, split("column", [0.44, "cameras"], [0.56, "lists"])],
);

const isPanel = (node) => typeof node === "string";
const panelsOf = (node) => (isPanel(node) ? [node] : node.parts.flatMap(panelsOf));
const sum = (list) => list.reduce((a, b) => a + b, 0);

// A stored layout may be from another version of this page, or damaged.
function sound(node) {
  const good = (n) =>
    isPanel(n) ||
    (["row", "column"].includes(n?.dir) &&
      [n.parts, n.sizes].every(Array.isArray) &&
      n.parts.length > 1 &&
      n.sizes.length === n.parts.length &&
      n.sizes.every((s) => s > 0) &&
      n.parts.every(good));
  return good(node) && panelsOf(node).sort().join() === Object.keys(PANELS).sort().join();
}

// ------------------------------------------------------------ changing the tree

// A row in a row is one row; one part alone needs no split.
function tidy({ dir, sizes, parts }) {
  if (parts.length === 1) return parts[0];
  const out = { dir, sizes: [], parts: [] };
  const all = sum(sizes);
  parts.forEach((part, i) => {
    const same = part.dir === dir;
    out.parts.push(...(same ? part.parts : [part]));
    out.sizes.push(...(same ? part.sizes : [1]).map((s) => (s * sizes[i]) / all));
  });
  return out;
}

function without(node, id) {
  if (isPanel(node)) return node === id ? null : node;
  const left = node.parts.map((part, i) => [node.sizes[i], without(part, id)]).filter(([, part]) => part);
  return left.length ? tidy(split(node.dir, ...left)) : null;
}

const replaced = (node, change) =>
  isPanel(node) ? change(node) : tidy({ ...node, parts: node.parts.map((part) => replaced(part, change)) });

function pair(side, id, other, share) {
  const parts = [
    [share, id],
    [1 - share, other],
  ];
  if (side === "right" || side === "bottom") parts.reverse();
  return tidy(split(side === "left" || side === "right" ? "row" : "column", ...parts));
}

// The layout after a panel is dropped: {on: a panel or null for the rim, side: null to swap}.
function moved(tree, id, { on, side }) {
  if (on && !side) return replaced(tree, (p) => (p === id ? on : p === on ? id : p));
  const rest = without(tree, id);
  return on ? replaced(rest, (p) => (p === on ? pair(side, id, on, 0.5) : p)) : pair(side, id, rest, 0.25);
}

// -------------------------------------------------------------- from shares to px

const layout = { tree: structuredClone(USUAL), hidden: new Set(), rects: {}, dividers: [], drag: null };
const shown = (node) => panelsOf(node).some((id) => !layout.hidden.has(id));

function least(node, axis) {
  if (isPanel(node)) return PANELS[node][axis];
  const each = node.parts.filter(shown).map((part) => least(part, axis));
  return (node.dir === "row") === (axis === 0) ? sum(each) + GAP * (each.length - 1) : Math.max(...each);
}

// Splits a length by shares, but gives each part its least while there is room for that.
function lengths(shares, leasts, total) {
  if (sum(leasts) >= total) return leasts.map((l) => (l * total) / sum(leasts));
  const small = new Set();
  for (;;) {
    const rest = total - sum(leasts.filter((_, i) => small.has(i)));
    const each = rest / sum(shares.filter((_, i) => !small.has(i)));
    const next = shares.findIndex((s, i) => !small.has(i) && s * each < leasts[i]);
    if (next < 0) return shares.map((s, i) => (small.has(i) ? leasts[i] : s * each));
    small.add(next);
  }
}

function place(node, rect, out) {
  if (isPanel(node)) {
    out.rects[node] = rect;
    return out;
  }
  const [at, size] = node.dir === "row" ? ["x", "w"] : ["y", "h"];
  const seen = node.parts.map((_, i) => i).filter((i) => shown(node.parts[i]));
  const long = lengths(
    seen.map((i) => node.sizes[i]),
    seen.map((i) => least(node.parts[i], node.dir === "row" ? 0 : 1)),
    rect[size] - GAP * (seen.length - 1),
  );
  let from = rect[at];
  seen.forEach((i, k) => {
    place(node.parts[i], { ...rect, [at]: from, [size]: long[k] }, out);
    from += long[k];
    if (k < seen.length - 1) out.dividers.push({ node, seen, long, k, rect: { ...rect, [at]: from, [size]: GAP } });
    from += GAP;
  });
  return out;
}

const area = () => {
  const { width, height } = document.querySelector("main").getBoundingClientRect();
  return { x: 0, y: 0, w: width, h: height };
};
const panel = (id) => document.querySelector(`[data-panel="${id}"]`);
const wide = matchMedia("(min-width: 900px)");
const fit = (el, { x, y, w, h }) =>
  Object.assign(el.style, { left: `${x}px`, top: `${y}px`, width: `${w}px`, height: `${h}px` });

function arrange() {
  const main = document.querySelector("main");
  for (const id of Object.keys(PANELS)) panel(id).hidden = layout.hidden.has(id);
  main.classList.toggle("arranged", wide.matches);
  $("usual").hidden = !wide.matches || JSON.stringify(layout.tree) === JSON.stringify(USUAL);
  if (!wide.matches) {
    $("handles").replaceChildren();
    for (const id of Object.keys(PANELS)) panel(id).removeAttribute("style");
    return;
  }
  Object.assign(layout, place(layout.tree, area(), { rects: {}, dividers: [] }));
  for (const [id, rect] of Object.entries(layout.rects)) fit(panel(id), rect);

  // Where gaps meet, one drag changes both directions.
  const { dividers } = layout;
  const corners = [];
  for (const [i, v] of dividers.entries())
    for (const [j, h] of dividers.entries()) {
      if (v.node.dir !== "row" || h.node.dir !== "column") continue;
      const [x, y] = [v.rect.x, h.rect.y];
      const near = Math.min(Math.abs(h.rect.x - x - GAP), Math.abs(h.rect.x + h.rect.w - x)) < 2;
      if (!near || y < v.rect.y - GAP - 2 || y > v.rect.y + v.rect.h + 2) continue;
      const same = corners.find((c) => Math.hypot(c.x - x, c.y - y) < 4);
      if (same) same.of = [...new Set([...same.of, i, j])];
      else corners.push({ x, y, of: [i, j] });
    }
  $("handles").replaceChildren(
    ...dividers.map(({ node, rect }, i) => handle(rect, node.dir, [i])),
    ...corners.map(({ x, y, of }) => handle({ x: x - 4, y: y - 4, w: GAP + 8, h: GAP + 8 }, "corner", of)),
  );
}

function handle(rect, kind, of) {
  const el = document.createElement("i");
  el.className = kind;
  el.dataset.of = of.join();
  fit(el, rect);
  return el;
}

function use(tree) {
  layout.tree = tree;
  lasting.set("layout", tree);
  arrange();
  redraw();
}

// ------------------------------------------------------------------- dragging

// Where a panel would go if it was dropped here.
function goal(id, x, y) {
  const { w: W, h: H } = area();
  const nearest = (d) => Object.keys(d).reduce((a, b) => (d[b] < d[a] ? b : a));
  const rim = { left: x, right: W - x, top: y, bottom: H - y };
  const side = nearest(rim);
  if (rim[side] < EDGE) return { on: null, side };
  const hit = Object.entries(layout.rects).find(
    ([, r]) => x >= r.x && x <= r.x + r.w && y >= r.y && y <= r.y + r.h,
  );
  if (!hit || hit[0] === id) return null;
  const [on, r] = hit;
  const inside = { left: (x - r.x) / r.w, top: (y - r.y) / r.h };
  inside.right = 1 - inside.left;
  inside.bottom = 1 - inside.top;
  const close = nearest(inside);
  return { on, side: inside[close] < 0.3 ? close : null };
}

const SIDES = { left: "左邊", right: "右邊", top: "上面", bottom: "下面" };
function preview(id, to) {
  const ghost = $("ghost");
  ghost.hidden = !to;
  if (!to) return;
  fit(ghost, place(moved(layout.tree, id, to), area(), { rects: {}, dividers: [] }).rects[id]);
  const name = to.on && panel(to.on).getAttribute("aria-label");
  ghost.textContent = !to.on ? `整個視窗的${SIDES[to.side]}` : to.side ? `${name}的${SIDES[to.side]}` : `和${name}交換`;
}

function setupLayout() {
  const main = document.querySelector("main");
  const saved = lasting.get("layout");
  if (saved && sound(saved)) layout.tree = saved;
  const at = (e) => {
    const box = main.getBoundingClientRect();
    return [e.clientX - box.x, e.clientY - box.y];
  };
  const stop = () => {
    const { drag } = layout;
    layout.drag = null;
    delete document.body.dataset.drag;
    $("ghost").hidden = true;
    if (drag?.id) panel(drag.id).classList.remove("lifted");
    return drag;
  };

  main.addEventListener("pointerdown", (e) => {
    if (!wide.matches || e.button) return;
    const [x, y] = at(e);
    const gap = e.target.closest("#handles i");
    const bar = !gap && !e.target.closest("button, select, input, label, a") && e.target.closest(".bar");
    if (!gap && !bar) return;
    e.preventDefault(); // no text is selected meanwhile
    document.activeElement?.blur(); // the keys are for recording again
    main.setPointerCapture(e.pointerId);
    if (bar) {
      layout.drag = { id: bar.closest("[data-panel]").dataset.panel, x, y };
      return;
    }
    const before = structuredClone(layout.tree);
    const moving = gap.dataset.of.split(",").map((i) => {
      const { node, seen, long, k } = layout.dividers[i];
      const axis = node.dir === "row" ? 0 : 1;
      const [a, b] = [seen[k], seen[k + 1]];
      const low = Math.min(least(node.parts[a], axis) - long[k], 0);
      const high = Math.max(long[k + 1] - least(node.parts[b], axis), 0);
      const share = sum(seen.map((n) => node.sizes[n])) / sum(long);
      seen.forEach((n, m) => (node.sizes[n] = long[m] * share)); // as they are on the screen
      return { node, a, b, share, axis, p: node.sizes[a], q: node.sizes[b], low, high };
    });
    layout.drag = { moving, before, x, y };
    document.body.dataset.drag = gap.className;
  });

  main.addEventListener("pointermove", (e) => {
    const { drag } = layout;
    if (!drag) return;
    const [x, y] = at(e);
    if (drag.moving) {
      drag.on = true;
      for (const { node, a, b, share, axis, p, q, low, high } of drag.moving) {
        const by = clamp(axis ? y - drag.y : x - drag.x, low, high) * share;
        node.sizes[a] = p + by;
        node.sizes[b] = q - by;
      }
      arrange();
      return;
    }
    if (!drag.on && Math.hypot(x - drag.x, y - drag.y) < 6) return; // only a click so far
    if (!drag.on) {
      drag.on = true;
      document.body.dataset.drag = "panel";
      panel(drag.id).classList.add("lifted");
    }
    drag.to = goal(drag.id, x, y);
    preview(drag.id, drag.to);
  });

  main.addEventListener("pointerup", () => {
    const drag = stop();
    if (drag?.moving) use(drag.on ? layout.tree : drag.before);
    else if (drag?.to) use(moved(layout.tree, drag.id, drag.to));
  });
  const cancel = () => {
    const drag = stop();
    if (drag?.moving) use(drag.before);
  };
  main.addEventListener("pointercancel", cancel);
  // Before every other key handler: Esc also ends a session.
  addEventListener(
    "keydown",
    (e) => {
      if (e.key !== "Escape" || !layout.drag) return;
      e.stopPropagation();
      e.preventDefault();
      cancel();
    },
    true,
  );
  $("usual").addEventListener("click", () => use(structuredClone(USUAL)));
  wide.addEventListener("change", arrange);
  new ResizeObserver(arrange).observe(main);
}

// Without the console there is nothing to collect with, no program and no camera.
function show(ids) {
  layout.hidden = new Set(Object.keys(PANELS).filter((id) => !ids.includes(id)));
  arrange();
}
