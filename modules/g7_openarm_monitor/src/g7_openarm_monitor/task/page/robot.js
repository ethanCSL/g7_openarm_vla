// What OptiTrack and the arms say at the moment that is shown: the figures at the top, the
// table of rigid bodies, and the joints of both arms.

const LAG_RANGE = 6; // degrees at the ends of the error track
const rows = [];

function buildArms() {
  rows.length = 0;
  const bound = 50 + (S.hello.held_back_deg / LAG_RANGE) * 50;
  for (const [side, first] of [
    ["left", 0],
    ["right", 7],
  ]) {
    const box = $(side).querySelector(".joints");
    box.innerHTML = Array.from(
      { length: 7 },
      (_, j) => `<div class="joint"><b>J${j + 1}</b>
        <div class="angle"><output></output><div class="track"><i class="at"></i></div></div>
        <div class="lag"><output></output><div class="track"><i class="bound" style="left:${100 - bound}%"></i><i class="bound" style="left:${bound}%"></i><i class="bar"></i><i class="zero"></i></div></div></div>`,
    ).join("");
    [...box.children].forEach((el, j) => {
      const [low, high] = S.hello.limits[first + j];
      el.title = `範圍 ${num(low, 0)}° 到 ${num(high, 0)}°`;
      const [angle, lag] = el.querySelectorAll("output");
      rows.push({ el, angle, lag, at: el.querySelector(".at"), bar: el.querySelector(".bar"), low, high });
    });
  }
}

function drawArms(snap) {
  const arms = snap.arms;
  rows.forEach((row, i) => {
    const q = arms?.q[i];
    const lag = arms?.lag?.[i];
    row.angle.textContent = q == null ? "–" : `${num(q, 1)}°`;
    row.lag.textContent = lag == null ? "–" : `${num(lag, 1)}°`;
    row.at.hidden = q == null;
    if (q != null) row.at.style.left = `${clamp(((q - row.low) / (row.high - row.low)) * 100, 0, 100)}%`;
    const size = (clamp(Math.abs(lag ?? 0), 0, LAG_RANGE) / LAG_RANGE) * 50;
    row.bar.style.width = `${size}%`;
    row.bar.style.left = `${lag < 0 ? 50 - size : 50}%`;
    row.el.classList.toggle("bad", Math.abs(lag ?? 0) > S.hello.held_back_deg);
    row.el.classList.toggle("out", q != null && (q < row.low || q > row.high));
  });
  for (const [k, side] of ["left", "right"].entries()) {
    const text = arms
      ? `開度 ${num(arms.grip[k] * 100, 0)}%${arms.grip_cmd ? `，命令 ${num(arms.grip_cmd[k] * 100, 0)}%` : ""}`
      : "–";
    $(side).querySelector(".grip").innerHTML = `<span>夾爪</span><span>${text}</span>`;
  }
}

// ----------------------------------------------------------- the figures at the top

// The largest of 14 joint values: [joint, value], null without any.
function largest(values) {
  if (!values) return null;
  let k = 0;
  values.forEach((v, i) => Math.abs(v) > Math.abs(values[k]) && (k = i));
  return [k, values[k]];
}

function drawFigures(snap) {
  const { arms, streams } = snap;
  const tile = (name, big, note) => {
    put($(name), big);
    put($(`${name}-note`), note);
  };
  const figure = (text, bad = false) => `<b${bad ? ' class="bad"' : ""}>${text}</b>`;

  const bodies = bodiesOf(snap);
  const lost = bodies.filter((b) => streams[b].level === 2);
  const wanted = lost.filter(needed);
  tile(
    "tracked",
    `${figure(bodies.length - lost.length, wanted.length > 0)} / ${bodies.length}`,
    lost.length === bodies.length
      ? "OptiTrack 沒有訊號"
      : lost.length
        ? `看不到${esc(names(lost))}${wanted.length ? "" : "，不是必要的"}`
        : `都追蹤到，${streams.base.hz} Hz`,
  );

  const off = snap.feed?.off ?? {};
  const { off_mm: limit, calibrated } = S.hello;
  const far = (side) => figure(num(off[side]?.[0], 0), off[side]?.[0] > limit);
  tile(
    "apart",
    calibrated ? `左 ${far("left")} 右 ${far("right")} mm` : figure("–"),
    calibrated ? `超過 ${num(limit, 0)} mm 會警告` : "還沒有夾爪標記校正",
  );

  const lag = largest(arms?.lag);
  tile(
    "behind",
    lag ? `${figure(num(Math.abs(lag[1]), 1), Math.abs(lag[1]) > S.hello.held_back_deg)}° ${joint(lag[0])}` : figure("–"),
    !arms ? "沒有手臂狀態" : lag ? `超過 ${num(S.hello.held_back_deg, 1)}° 代表手臂被擋住` : "沒有命令",
  );

  const tau = largest(arms?.tau);
  const room = arms?.q.map((q, i) => Math.min(q - S.hello.limits[i][0], S.hello.limits[i][1] - q));
  const near = room && room.indexOf(Math.min(...room));
  tile(
    "torque",
    tau ? `${figure(num(Math.abs(tau[1]), 1))} Nm ${joint(tau[0])}` : figure("–"),
    room ? `最靠近極限的是${joint(near)}，還有 ${num(room[near], 0)}°` : "沒有手臂狀態",
  );
}

// ------------------------------------------------------------ the rigid bodies

let shape = "";
function drawBodies(snap) {
  const { feed } = S.run;
  const bodies = bodiesOf(snap);
  const at = S.run.at(S.t, feed.t);
  const box = $("bodies");
  if (!bodies.includes(app.body)) {
    app.body = "left"; // the one that was picked is not sent any more
    aim();
  }
  // The rows stay while the bodies do, so that a click is never lost.
  const now = JSON.stringify([bodies, Boolean(app.console)]);
  if (now !== shape) {
    shape = now;
    box.innerHTML = bodies
      .map(
        (b) => `<tr data-body="${esc(b)}"><td><i class="lamp"></i></td>
          <th scope="row"><button type="button"><i class="swatch"></i>${esc(bodyName(b))}</button></th>
          <td class="hz"></td><td class="share"></td><td></td><td></td><td></td>
          <td class="need"><input type="checkbox" aria-label="${esc(bodyName(b))}是必要的" /></td></tr>`,
      )
      .join("");
  }
  $("body-table").classList.toggle("watching", !app.console);
  [...box.children].forEach((tr, i) => {
    const b = bodies[i];
    const { level, hz, tracked } = snap.streams[b];
    const seen = level < 2;
    const place = feed.pose[b]?.[at];
    const cells = tr.children;
    tr.classList.toggle("front", b === app.body);
    tr.classList.toggle("excused", !needed(b));
    tr.querySelector(".swatch").style.background = css(bodyColor(b));
    cells[0].firstChild.dataset.level = seen ? (level ? "wait" : "good") : needed(b) ? "bad" : "off";
    cells[2].textContent = hz ? `${hz} Hz` : "–";
    cells[3].textContent = tracked == null ? "–" : `${num(Math.floor(tracked * 100), 0)}%`;
    for (const k of [0, 1, 2])
      cells[4 + k].textContent = b === "base" ? (seen ? "0" : "–") : place ? num(place[k], 0) : "–";
    const need = cells[7].firstChild;
    need.checked = needed(b);
    need.disabled = !app.console || !mayAct();
  });
}

function setupBodies() {
  $("bodies").addEventListener("click", (e) => {
    const { body } = e.target.closest("tr").dataset;
    if (e.target.closest("input")) act({ action: "need", body, on: e.target.checked });
    else choose(body);
  });
}

// The body that the curve of the place, and the close view, are about.
function choose(body) {
  app.body = body;
  aim();
  redraw();
}
