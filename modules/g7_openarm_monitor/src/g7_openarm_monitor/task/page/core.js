// What every part of the page uses: the data, the words, small helpers.
// The scripts are plain ones that share one scope, in the order of server.py's SCRIPTS, so
// that export.py can put them into one file.
"use strict";

const $ = (id) => document.getElementById(id);
// Leaves an element alone when nothing changed: a button that is replaced between
// pressing and releasing the mouse loses the click.
const put = (el, html) => {
  if (el.put === html) return;
  el.put = html;
  el.innerHTML = html;
};
const esc = (x) =>
  String(x).replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
const clamp = (x, a, b) => Math.min(Math.max(x, a), b);
const num = (x, digits) =>
  x == null ? "–" : x.toFixed(digits).replace(/^-(0\.?0*)$/, "$1").replace("-", "−");
const css = (name) => `var(--${name})`;

// What a browser keeps: `store` for this window, `lasting` also for the next time.
const kept = (where) => ({
  get: (key) => {
    try {
      return JSON.parse(window[where].getItem(key));
    } catch {
      return null; // it may be off, as in a file opened from disk
    }
  },
  set: (key, value) => {
    try {
      window[where].setItem(key, JSON.stringify(value));
    } catch {
      /* only a preference is lost */
    }
  },
});
const store = kept("sessionStorage");
const lasting = kept("localStorage");

const KEEP_S = 120; // history kept while live
const HOLD_S = 1.5; // an alert stays this long, so a short one can be read
const STALE_MS = 2000; // no report for this long: say so, never show old numbers as new

const STREAMS = {
  state: "手臂狀態",
  cmd: "手臂命令",
  base: "底座",
  left: "左夾爪",
  right: "右夾爪",
};
// Every other rigid body goes by its name in Motive.
const bodyName = (body) => STREAMS[body] ?? body;
const bodiesOf = (snap) => Object.keys(snap.streams).filter((name) => name !== "state" && name !== "cmd");
// A trial can be recorded without the others (console.py).
const needed = (body) => !app.console?.ignored?.includes(body);
// The first three objects get a colour of their own and keep it; the others share one.
const colored = new Map();
function bodyColor(body) {
  if (body === "left" || body === "right") return body;
  if (body === "base") return "axis";
  if (!colored.has(body)) colored.set(body, colored.size < 3 ? `object-${colored.size + 1}` : "soft");
  return colored.get(body);
}
// The made-up trials of demo.py
const DEMOS = {
  together: "雙手一起動",
  hidden: "物件被遮住 3 秒",
  knocked: "右夾爪的標記被撞歪",
  blocked: "手臂被擋住",
  free: "雙手自由運動",
};
const trialName = (h) => h.task || (h.synthetic && DEMOS[h.trial]) || h.trial;
const joint = (i) => `${i < 7 ? "左" : "右"} J${(i % 7) + 1}`;
const names = (list) =>
  list
    .map((name, i) => {
      const words = bodyName(name);
      // Latin letters stand apart from Chinese ones.
      return i === 0 && /^\w/.test(words) ? ` ${words}` : words;
    })
    .join("、");
const every = (list) => S.snap != null && Object.keys(S.snap.streams).every((name) => list.includes(name));
const listed = (list) => (every(list) ? "所有訊號" : names(list));
const beside = (list) => listed(list).trim().replace(/\w$/, "$& ");
const armName = (arm) => (arm === "left" ? "左" : "右");
const ALERTS = {
  stream: (a) =>
    every(a.what)
      ? "沒有收到任何訊號"
      : `${a.why === "untracked" ? "OptiTrack 追蹤不到" : "沒有收到"}${listed(a.what)}`,
  motor_lost: () => "有馬達沒有回報",
  hold: () => "硬體沒有採用命令，手臂停在原位",
  held_back: (a) => `${joint(a.joint)} 落後命令 ${num(Math.abs(a.value), 1)}°，可能被擋住`,
  limit: (a) =>
    a.value < 0
      ? `${joint(a.joint)} 超出極限 ${num(-a.value, 1)}°`
      : `${joint(a.joint)} 離極限只剩 ${num(a.value, 1)}°`,
  off: (a) => `${armName(a.arm)}夾爪的 mocap 與關節角相差 ${num(a.value, 0)}\u00a0mm，標記可能動過${app.console?.calibration ? "，可到「校正」重做" : ""}`,
  no_arms: () => "沒有夾爪標記的校正檔，不能比對 mocap 與關節角",
};
// [text, level]
const EVENTS = {
  alert: (e) => [ALERTS[e.alert.code](e.alert), e.alert.level],
  stream_lost: (e) => [`${beside(e.what)}中斷`, "warning"],
  stream_back: (e) => [`${beside(e.what)}恢復`, ""],
  rec_start: () => ["開始錄檔", ""],
  rec_saved: (e) =>
    !e.what
      ? ["沒有存檔", "warning"]
      : e.problems.length
        ? [`已存檔 ${e.what}，有警告`, "warning", e.problems]
        : [`已存檔 ${e.what}`, "good"],
  rec_gone: () => ["錄檔程式中斷", "warning"],
};

const ICONS = {
  critical:
    '<svg viewBox="0 0 20 20"><path fill="var(--critical)" d="M6 1h8l5 5v8l-5 5H6l-5-5V6z"/><path stroke="#fff" stroke-width="2.4" stroke-linecap="round" d="M10 5v6m0 3.6v.1"/></svg>',
  warning:
    '<svg viewBox="0 0 20 20"><path fill="var(--warning)" d="M10 1 19.5 18.5H.5z"/><path stroke="#191919" stroke-width="2.2" stroke-linecap="round" d="M10 7.5v5m0 3v.1"/></svg>',
  info: '<svg viewBox="0 0 20 20"><circle cx="10" cy="10" r="8.5" fill="none" stroke="currentColor" stroke-width="1.8"/><path stroke="currentColor" stroke-width="2.2" stroke-linecap="round" d="M10 9.5v5M10 6v.1"/></svg>',
  done: '<svg viewBox="0 0 20 20"><circle cx="10" cy="10" r="9.5" fill="var(--good)"/><path d="m5.5 10.3 3 3 6-6.4" fill="none" stroke="#fff" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/></svg>',
};

// The recorder's checks, as they are written into its terminal (recorder.py, cli.py).
const CHECKS = [
  [/^(\w+): no frames$/, (m) => `${bodyName(m[1])}：沒有收到任何一格`],
  [/^(\w+): only (\d+) frames per second$/, (m) => `${bodyName(m[1])}：每秒只有 ${m[2]} 格`],
  [
    /^(\w+): tracked (\d+)%, longest dropout ([\d.]+) s$/,
    (m) => `${bodyName(m[1])}：只追蹤到 ${m[2]}%，最長中斷 ${m[3]} 秒`,
  ],
  [/^rt\/lowstate: no messages$/, () => "沒有手臂狀態"],
  [/^rt\/lowcmd: no messages$/, () => "沒有手臂命令"],
  [
    /^rt\/(lowstate|lowcmd): (\d+) Hz, longest gap (\d+) ms$/,
    (m) => `${m[1] === "lowstate" ? "手臂狀態" : "手臂命令"}：${m[2]} Hz，最長中斷 ${m[3]} ms`,
  ],
  [/^OptiTrack delay ([+-][\d.]+)/, (m) => `OptiTrack 延遲 ${num(Number(m[1]), 1)} ms`],
  [/^the hardware ignored rt\/lowcmd.* for ([\d.]+)%/, (m) => `硬體有 ${m[1]}% 的時間沒有採用命令`],
  [/^a motor missed its feedback for ([\d.]+)%/, (m) => `馬達有 ${m[1]}% 的時間沒有回報`],
  [/^(\w+) camera: (\d+) frames dropped$/, (m) => `${CAMERAS[m[1]] ?? m[1]}相機漏存 ${m[2]} 格`],
  [/^(\w+) camera: no picture for ([\d.]+) s$/, (m) => `${CAMERAS[m[1]] ?? m[1]}相機有 ${m[2]} 秒沒有畫面`],
  [/^(\w+) camera: not recorded, (.*)$/, (m) => `${CAMERAS[m[1]] ?? m[1]}相機沒有錄到：${cameraWords(m[2])}`],
  [/^(\w+) sent nothing at (\d+) s$/, (m) => `${m[1] === "vr" ? "Quest" : m[1]} 在第 ${m[2]} 秒沒有送資料，兩手停在原地`],
  [/^the arms stopped following at (\d+) s \((.*)\)$/, (m) => `手臂在第 ${m[1]} 秒停止跟隨（${m[2]}）`],
  [/^the arms never followed \((.*)\)$/, (m) => `整筆錄製手臂都沒有跟隨（${m[1]}），要先等「回初始姿勢」到位，再按「開始跟隨」`],
];
const CAMERAS = { head: "頭部", left_wrist: "左腕", right_wrist: "右腕" };
function checked(text) {
  return inWords(CHECKS, text);
}

// What is wrong with a camera, as remote_cameras.py and config/cameras.py say it.
const CAMERA_START = "uv run scripts/task_monitor.py cameras";
const plugged = (list) => (list === "none" ? "現在沒有接任何相機" : `現在接著 ${list}`);
const CAMERA_PROBLEMS = [
  [/^cannot reach the camera program at /, () => `Thor 的相機程式沒有開，請在 Thor 執行 ${CAMERA_START}`],
  [/^starting the camera program$/, () => "正在 Thor 上啟動相機程式"],
  [/^cannot start it there: (.*)$/, (m) => `沒辦法在 Thor 上啟動相機程式：${m[1]}`],
  [/^another console uses the cameras$/, () => "另一個操作台正在用這些相機"],
  [/^it is another version/, () => "Thor 的相機程式是別的版本，兩台都更新後重開它"],
  [/^no camera in cameras\.yaml$/, () => "還沒有選相機，按「設定」選"],
  [/^the choice did not reach the other computer$/, () => "沒有送到 Thor，請再試一次"],
  [/^camera (\S+) is not plugged in \(cameras here: (.*)\)$/, (m) => `找不到序號 ${m[1]} 的相機，${plugged(m[2])}`],
  [/^no \S+ in USB port (\S+) \(cameras here: (.*)\)$/, (m) => `USB 孔 ${m[1]} 沒有相機，${plugged(m[2])}`],
  [/^it is in port (\S+), cameras\.yaml says (\S+)$/, (m) => `插在 ${m[1]}，不是 ${m[2]}`],
  [/^port (\S+) runs at USB ([\d.]+)/, (m) => `孔 ${m[1]} 只跑 USB ${m[2]}，請換 USB 3 的孔和線`],
];
const cameraWords = (text) => inWords(CAMERA_PROBLEMS, text);
const cameraBriefly = (text) => cameraWords(text).split("，")[0];

function inWords(table, text) {
  for (const [pattern, words] of table) {
    const m = pattern.exec(text);
    if (m) return words(m);
  }
  return text;
}

// ------------------------------------------------------------------ the data

// One run of reports: what comes in live, or a trial that is looked at again.
class Run {
  constructor(hello) {
    this.hello = hello;
    this.snaps = [];
    this.events = [];
    this.feed = { t: [], q: [], lag: [], tau: [], grip: [], pose: {} };
    this.heard = 0;
  }

  take(snap) {
    this.snaps.push(snap);
    for (const e of snap.events) {
      const last = this.events.at(-1);
      if (!e.event.startsWith("stream_")) this.events.push(e);
      else if (last?.event === e.event && e.t - last.t < 0.5) last.what.push(e.what);
      else this.events.push({ ...e, what: [e.what] });
    }
    const { feed } = this;
    if (!snap.feed) return;
    const before = feed.t.length;
    for (const key of ["t", "q", "lag", "tau", "grip"]) feed[key].push(...snap.feed[key]);
    // A body may appear later than the others, or be silent for a while.
    for (const body of Object.keys(snap.feed.pose)) feed.pose[body] ??= Array(before).fill(null);
    for (const [body, poses] of Object.entries(feed.pose))
      poses.push(...(snap.feed.pose[body] ?? snap.feed.t.map(() => null)));
  }

  trim() {
    const from = this.end - KEEP_S;
    while (this.snaps[0].t < from) this.snaps.shift();
    const { feed } = this;
    const old = feed.t.findIndex((t) => t >= from);
    if (old > 200) {
      for (const key of ["t", "q", "lag", "tau", "grip"]) feed[key].splice(0, old);
      for (const poses of Object.values(feed.pose)) poses.splice(0, old);
    }
    if (this.events.length > 300) this.events.splice(0, this.events.length - 300);
  }

  get start() {
    return this.snaps[0]?.t ?? 0;
  }
  get end() {
    return this.snaps.at(-1)?.t ?? 0;
  }

  // The index of the last report, or of the last sample of the feed, at a time.
  at(t, times = null) {
    let low = 0;
    let high = (times ?? this.snaps).length - 1;
    while (low < high) {
      const mid = (low + high + 1) >> 1;
      if ((times ? times[mid] : this.snaps[mid].t) <= t + 1e-6) low = mid;
      else high = mid - 1;
    }
    return low;
  }

  // What needed attention at a time. A short alert stays a little, so that it can be read.
  alerts(index) {
    const now = this.snaps[index];
    const found = new Map();
    for (let i = index; i >= 0 && now.t - this.snaps[i].t <= HOLD_S; i--)
      for (const a of this.snaps[i].alerts) {
        const key = `${a.code} ${a.what ?? a.arm ?? ""}`;
        if (!found.has(key)) found.set(key, a);
      }
    return [...found.values()];
  }
}

// `live` keeps growing behind a trial that is looked at. `cursor` is the time that every
// panel shows, null for the newest. `body` is the rigid body that was picked.
const app = { live: null, review: null, cursor: null, body: "left", console: null, key: null, stale: false };
const front = () => app.review ?? app.live;

// The run in front, up to the time that is shown. Set before every drawing.
let S = { hello: null, snaps: [], snap: null, run: null, t: 0 };

function look() {
  const run = front();
  if (!run?.snaps.length) return false;
  const t = app.cursor == null ? run.end : clamp(app.cursor, run.start, run.end);
  const index = run.at(t);
  const snaps = index === run.snaps.length - 1 ? run.snaps : run.snaps.slice(0, index + 1);
  S = { hello: run.hello, snaps, snap: run.snaps[index], index, run, t };
  return true;
}

const clockText = (seconds) =>
  new Date(seconds * 1000).toLocaleTimeString("zh-TW", { hour12: false });

// A colour of the page as a canvas needs it.
const colors = new Map();
function color(name) {
  if (!colors.has(name)) {
    const probe = document.createElement("i");
    probe.style.color = css(name);
    document.body.append(probe);
    colors.set(name, getComputedStyle(probe).color);
    probe.remove();
  }
  return colors.get(name);
}

// A canvas as sharp as the screen, cleared, in CSS pixels.
function canvas(el) {
  const [W, H] = [el.clientWidth, el.clientHeight];
  const scale = window.devicePixelRatio || 1;
  if (el.width !== Math.round(W * scale) || el.height !== Math.round(H * scale)) {
    el.width = Math.round(W * scale);
    el.height = Math.round(H * scale);
  }
  const g = el.getContext("2d");
  g.setTransform(scale, 0, 0, scale, 0, 0);
  g.clearRect(0, 0, W, H);
  g.font = `12.5px ${getComputedStyle(document.body).fontFamily}`;
  return [g, W, H];
}

let wanted = false;
function redraw() {
  if (wanted) return;
  wanted = true;
  requestAnimationFrame(() => {
    wanted = false;
    draw();
  });
}
