// Driving the base with held keys. The page only says which keys are held, ten times a second
// and at once when that changes; drive.py passes it on. Whatever ends this page or the way to
// it also ends the driving, because what is not said again counts as let go.

const PAGE_ID = Math.random().toString(36).slice(2);
const BEAT_MS = 100;
const ANSWER_MS = 400; // an answer that takes longer is given up, and the next request asks anew
// By the place of the key, so that an input method for Chinese does not matter.
const DRIVE_CODES = { KeyW: "w", KeyA: "a", KeyS: "s", KeyD: "d", KeyQ: "q", KeyE: "e" };
const held = new Set();
const pace = { speed: "slow", wake: () => {} };

const drive = () => app.console?.drive;
const driverBusy = () => !["idle", undefined].includes(drive()?.phase);
const drivesHere = () => drive()?.phase === "driving" && drive().page === PAGE_ID && mayAct() && !document.hidden;

function letGo(key) {
  const before = held.size;
  if (key) held.delete(key);
  else held.clear();
  if (held.size !== before) changedKeys();
}
function changedKeys() {
  pace.wake();
  drawPad();
}

async function sayKeys() {
  let beat = null;
  for (;;) {
    const here = drivesHere();
    if (here) {
      const said = [...held].join("");
      const answer = await backend.keys({ page: PAGE_ID, keys: said, speed: pace.speed, beat });
      beat = answer?.beat ?? null;
      if (said !== [...held].join("")) continue; // a key went up or down meanwhile
    } else {
      beat = null;
      if (held.size) letGo();
    }
    await new Promise((done) => {
      pace.wake = done;
      setTimeout(done, BEAT_MS);
    });
  }
}

// ------------------------------------------------------------------ the words

const STOPS = {
  "WBC command timeout": "控制器慢了一拍",
  "feedback lost": "Thor 的訊號中斷過",
  "WBC exited": "控制器結束了，請看「手臂控制」的輸出",
  "operator hold": "有人從別處按了停住",
};
const DROVE = {
  ended: (m) => `底盤的程式結束了：${m.text}`,
  not_ready: () => "底盤的程式一直沒有就緒，請到「程式」看手臂控制的輸出",
  stopped: (m) => `底盤自己停住了：${STOPS[m.text] ?? m.text}`,
  alone: () => "超過 10 秒沒有頁面在控制，底盤停住了",
  error: (m) => m.text,
};

const command = (text) => {
  const words = text.split(" ").map((word) => `<span>${esc(word)}</span>`); // breaks only between them
  return `<div class="copied"><code>${words.join(" ")}</code>${COPY}</div>`;
};

function stepsToBase() {
  const { terminal, programs: running } = app.console;
  const { state, startable } = running.robot;
  const elsewhere = state !== "running" && app.live.snaps.at(-1).streams.state.level < 2;
  const start = startable
    ? `${elsewhere ? "在 Thor 的終端機按 Ctrl+C 停掉 <code>real_robot.py</code>，再到「程式」的手臂硬體" : "在「程式」停止手臂硬體，"}選「只開底盤」並啟動。手臂會維持原本的姿勢。`
    : `在 Thor 停掉 <code>real_robot.py</code>（手臂會維持原本的姿勢），改執行：${command(terminal.robot_base)}`;
  return `<ol>
    <li>Xsens IMU 的 USB 要接在 Thor 上，沒有它底盤不會啟動。</li>
    <li>${start}</li>
    <li>這裡顯示「可以開始」後，就能用鍵盤控制。</li></ol>`;
}

function beforeDriving(alone) {
  const { terminal, programs: running } = app.console;
  const back = running.robot.startable
    ? '<p class="note">要回去收資料時，在「程式」停止手臂硬體，選「照設定檔」再啟動。</p>'
    : `<p class="note">要回去收資料時，Thor 改回原本的指令：</p>${command(terminal.robot)}`;
  return `<ul>
    <li>輪子周圍清空，E-stop 拿在手上。第一次先用慢速。</li>
    <li>${alone ? "手臂的馬達不會收到任何命令。" : "手臂會維持現在的姿勢，跟著底盤走。"}</li>
    <li>按住才會動，放開、切到別的視窗或斷線都會停。</li></ul>
    ${alone ? back : ""}`;
}

// A direction in words instead of a sign.
function toward(value, [plus, minus, still], unit) {
  const size = num(value == null ? null : Math.abs(value), 0);
  const way = !Number(size) ? still : value > 0 ? plus : minus;
  return `${way} ${size}<small>${unit}</small>`;
}
const WAYS = [["前", "後", "前後"], ["左", "右", "左右"], ["左轉", "右轉", "轉向"]];
function driveTable({ velocity, moved }) {
  const row = (name, values, units) =>
    `<tr><th scope="row">${name}</th>${WAYS.map((way, i) => `<td>${toward(values && values[i] * (i < 2 ? 100 : 1), way, units[i < 2 ? 0 : 1])}</td>`).join("")}</tr>`;
  return `<table>${row("速度", velocity, ["cm/s", "°/s"])}${row("移動", moved, ["cm", "°"])}</table>`;
}

// ------------------------------------------------------------------- the tab

// [words, what, what it asks before]
function driveButtons(d, ready) {
  if (d.phase === "idle") return [["開始控制底盤", "begin", ready ? "底盤會動，再按一次" : null]];
  if (d.phase === "held") return [["繼續", "go", "底盤會動，再按一次"], ["結束", "end"]];
  if (d.phase === "ending") return [];
  return [[`停住<kbd>${KEYS.hold}</kbd>`, "hold"], ["結束", "end"]];
}

function drawPad() {
  const here = drivesHere();
  $("pad").classList.toggle("ready", here);
  for (const button of $("pad").children) {
    button.disabled = !here;
    button.classList.toggle("down", here && held.has(button.dataset.key));
  }
}

function drawDrive(snap) {
  const d = drive();
  const tab = document.querySelector('[data-tab="drive"]');
  tab.hidden = !d;
  if (!d) return;
  if ($("drive").hidden && held.size) letGo();
  $("drive").dataset.phase = d.phase;
  const ready = Boolean(d.drives?.includes("base"));
  const alone = ready && d.drives.length === 1;
  const mine = d.page === PAGE_ID;
  const TITLES = {
    idle: ready ? "可以開始" : d.drives ? "Thor 沒有開底盤" : "Thor 沒有訊號",
    starting: "準備中",
    driving: mine ? "按住按鍵移動" : "另一個視窗在控制",
    held: "停住了",
    ending: "結束中",
  };
  put($("drive-title"), TITLES[d.phase]);

  const now = d.message ? [note([DROVE[d.message.code](d.message), "warn"])] : [];
  if (d.phase === "starting") now.push(note([d.loading ? "控制器載入中，手先離開鍵盤" : "啟動底盤的程式，大約十幾秒", ""]));
  if (d.phase === "driving" && mine && !document.hasFocus()) now.push(note(["點一下這個頁面，鍵盤才有作用", "warn"]));
  put($("drive-now"), now.join(""));
  put($("drive-far"), ["driving", "held"].includes(d.phase) ? driveTable(d) : "");

  const moving = d.phase === "driving";
  $("pad").hidden = $("drive-speed").hidden = !(moving || d.phase === "held");
  for (const button of $("drive-speed").children) {
    const [straight, turn] = d.speeds[button.dataset.speed];
    put(button, `${{ slow: "慢", fast: "快" }[button.dataset.speed]}<small>${num(100 * straight, 0)} cm/s</small>`);
    button.title = `轉向每秒 ${num((180 / Math.PI) * turn, 0)}°`;
    button.setAttribute("aria-checked", (mine ? pace.speed : d.speed) === button.dataset.speed);
    button.disabled = !mine || !mayAct();
  }
  drawPad();

  const buttons = driveButtons(d, ready);
  ["drive-main", "drive-second"].forEach((id, i) => {
    const el = $(id);
    const button = buttons[i];
    el.hidden = !button;
    if (!button) return el.classList.remove("asking");
    const [words, what, asks] = button;
    if (el.classList.contains("asking") && el.dataset.what === what) return;
    el.classList.remove("asking");
    el.dataset.what = what;
    if (asks == null) delete el.dataset.sure;
    else el.dataset.sure = asks;
    put(el, words);
    const taken = calibrating() || app.console.session.phase !== "idle";
    el.disabled = !mayAct() || (what === "begin" && (!ready || taken));
  });
  put($("drive-more"), d.phase !== "idle" ? "" : ready ? beforeDriving(alone) : stepsToBase());
}

function setupDrive() {
  for (const id of ["drive-main", "drive-second"])
    $(id).addEventListener("click", (e) => {
      const button = e.currentTarget;
      if (!sure(button)) return;
      button.blur(); // or the space bar would press it again
      act({ action: "drive", what: button.dataset.what, page: PAGE_ID });
    });
  for (const button of $("pad").children) {
    const { key } = button.dataset;
    button.addEventListener("pointerdown", (e) => {
      if (!drivesHere() || e.button) return;
      button.setPointerCapture(e.pointerId);
      held.add(key);
      changedKeys();
    });
    for (const end of ["pointerup", "pointercancel", "lostpointercapture"]) button.addEventListener(end, () => letGo(key));
    button.addEventListener("contextmenu", (e) => e.preventDefault());
  }
  $("drive-speed").addEventListener("click", (e) => {
    const chosen = e.target.closest("[data-speed]");
    if (!chosen) return;
    pace.speed = chosen.dataset.speed;
    chosen.blur();
    redraw();
  });
  copyButtons($("drive-more"));
  document.addEventListener("keyup", (e) => DRIVE_CODES[e.code] && letGo(DRIVE_CODES[e.code]));
  window.addEventListener("blur", () => letGo());
  window.addEventListener("focus", redraw);
  document.addEventListener("visibilitychange", () => letGo());
  if (driverBusy()) document.querySelector('[data-tab="drive"]').click();
  sayKeys();
}

// Before every other key: Q and E also mean something to a session of trials.
function driveKey(e) {
  if (!drivesHere() || $("drive").hidden || $("output").open) return false;
  if (e.ctrlKey || e.metaKey || e.altKey) {
    letGo(); // a system's own shortcut, after which no key may come up here
    return false;
  }
  if (e.target.closest?.("input, select, textarea")) return false;
  if (e.code === "Space") {
    letGo(); // what is still held has to be pressed again
    return true;
  }
  const key = DRIVE_CODES[e.code];
  if (!key) return false;
  if (!e.repeat) {
    held.add(key);
    changedKeys();
  }
  return true;
}
