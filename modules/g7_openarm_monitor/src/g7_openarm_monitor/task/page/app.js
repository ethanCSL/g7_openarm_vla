// Where the data come from, and which moment every panel shows. Live, reports arrive from
// the server as server-sent events; a page written by export.py carries them.

function drawAlerts() {
  if (app.stale) {
    const at = app.live?.snaps.at(-1)?.clock;
    put($("alerts"), `<p class="critical">${ICONS.critical}監控程式沒有回應${at ? `，畫面停在 ${clockText(at)}` : ""}</p>`);
    return;
  }
  const rank = { critical: 0, warning: 1, info: 2 };
  const grouped = (alerts) => {
    const list = [];
    for (const a of alerts.sort((a, b) => rank[a.level] - rank[b.level])) {
      // Streams that fail the same way make one alert.
      const same = a.code === "stream" && list.find((b) => b.code === "stream" && b.why === a.why);
      if (same) same.what.push(a.what);
      else list.push(a.code === "stream" ? { ...a, what: [a.what] } : a);
    }
    return list;
  };
  const list = grouped(S.run.alerts(S.index));
  // Looking at an old trial must not hide what goes wrong meanwhile.
  const now = app.review && app.live ? grouped(app.live.alerts(app.live.snaps.length - 1)).filter((a) => a.level !== "info") : [];
  put(
    $("alerts"),
    [...now.map((a) => [a, "現在的手臂："]), ...list.map((a) => [a, ""])]
      .map(([a, where]) => `<p class="${a.level}">${ICONS[a.level]}${where}${esc(ALERTS[a.code](a))}</p>`)
      .join("") ||
      `<p class="fine">${ICONS.done}沒有需要注意的事</p>`,
  );
}

const stamp = (t) => (S.hello.kind === "live" && !app.review ? clockText(clockAt(t)) : num(t - S.run.start, 1));

let logged = "";
function drawLog() {
  const list = S.run.events.filter((e) => EVENTS[e.event] && (app.review || e.t <= S.t + 1e-6 || app.cursor != null));
  const past = list.filter((e) => e.t <= S.t + 1e-6).length;
  const now = `${app.review?.name}${S.run.start} ${past} ${list.map((e) => (Array.isArray(e.what) ? e.what.length : 1)).join()}`;
  if (now === logged) return;
  logged = now;
  $("events").innerHTML = list.length
    ? list
        .slice(-80)
        .reverse()
        .map((e) => {
          const [text, level, more = []] = EVENTS[e.event](e);
          const notes = more.map((m) => `<small>${esc(checked(m))}</small>`).join("");
          return `<li class="${level}${e.t > S.t + 1e-6 ? " ahead" : ""}"><button type="button" data-time="${e.t}"><time>${stamp(e.t)}</time><i></i><span>${esc(text)}${notes}</span></button></li>`;
        })
        .join("")
    : "<li class='none'>還沒有事件</li>";
}

function drawTop() {
  const { hello, snap, run } = S;
  const live = hello.kind === "live" && !app.review;
  let text = "";
  if (live) text = `即時 ${clockText(run.snaps.at(-1).clock)}`;
  else if (app.review?.trial) text = `回放 ${app.review.name}`;
  else text = `${hello.synthetic ? "合成資料，不是實機" : "重播"}：${trialName(hello)}`;
  if (app.demo) text = `試用版，合成資料，不會連到機器人${app.review ? `　${text}` : ""}`;
  $("source").textContent = text;
  const stopped = app.cursor != null && !app.review && live;
  $("stopped").hidden = !stopped;
  if (stopped) $("stopped-at").textContent = `停在 ${num(run.end - S.t, 1)} 秒前`;
  $("back").hidden = !app.review || !app.live;
  $("span").hidden = !live || tabs.shown !== "curves-tab";
  $("role").textContent = !app.console ? "只監看，不送命令" : mayAct() ? "可以操作" : "只能看";

  // The terminal's recorder, where there is no console.
  const el = $("recorder");
  const r = snap.recorder;
  el.hidden = !live || Boolean(app.console);
  if (!el.hidden) {
    const state = r?.state ?? "off";
    el.dataset.state = state;
    const words = { off: "錄檔程式沒有開啟", recording: `錄檔中 <b>${num(r?.seconds, 0)}</b> 秒`, saving: "存檔與檢查中" };
    el.innerHTML = `<i></i>${words[state] ?? `錄檔待命，已錄 ${r.count} 份`}`;
  }
}

function draw() {
  if (!look()) return;
  const { snap } = S;
  document.body.classList.toggle("stopped", app.cursor != null && !app.review);
  drawTop();
  drawAlerts();
  drawFigures(snap);
  drawBodies(snap);
  drawChoice();
  if (tabs.shown === "curves-tab") drawCurves();
  else drawArms(snap);
  drawScene();
  drawLog();
  if (app.console) {
    drawConsole(app.live.snaps.at(-1));
    drawCameras();
  }
  drawPlaces();
  if (!$("player").hidden) player.show();
}

function begin(run) {
  logged = "";
  S = { ...S, hello: run.hello };
  buildArms();
}

// Show one moment. Live, the window of the curves stands still meanwhile.
function stopAt(t, end = null) {
  if (app.cursor == null && !app.review) curves.end = end ?? app.live.end;
  app.cursor = t;
  if (app.review) player.seek(t);
  redraw();
}
function goLive() {
  app.review = null;
  app.cursor = null;
  player.close();
  if (app.live) begin(app.live);
  redraw();
}

// ------------------------------------------------------------------ playback

const player = {
  running: false,
  speed: 1,
  before: 0,
  open(run) {
    $("player").hidden = false;
    this.run = run;
    $("seek").max = Math.round((run.end - run.start) * 100);
  },
  close() {
    this.running = false;
    $("player").hidden = !window.TASK_REPLAY;
  },
  play(on) {
    if (on && app.cursor >= this.run.end - 0.05) app.cursor = this.run.start;
    this.running = on;
    this.before = performance.now();
    if (on) requestAnimationFrame((now) => this.step(now));
    redraw();
  },
  step(now) {
    if (!this.running) return;
    app.cursor += (clamp(now - this.before, 0, 500) / 1000) * this.speed;
    this.before = now;
    if (app.cursor >= this.run.end) {
      app.cursor = this.run.end;
      this.running = false;
    } else requestAnimationFrame((then) => this.step(then));
    redraw();
  },
  seek(t) {
    app.cursor = clamp(t, this.run.start, this.run.end);
    redraw();
  },
  show() {
    $("play").textContent = this.running ? "暫停播放" : "播放";
    $("seek").value = Math.round((S.t - this.run.start) * 100);
    $("clock").textContent = `${num(S.t - this.run.start, 1)} / ${num(this.run.end - this.run.start, 1)} 秒`;
  },
};

function runOf(data) {
  const run = new Run(data.hello);
  for (const snap of data.snaps) run.take(snap);
  return run;
}

function review(data, trial = null, at = null) {
  const run = runOf(data);
  run.name = data.name;
  run.trial = trial;
  app.review = run;
  begin(run);
  player.open(run);
  app.cursor = at == null ? run.start : run.start + at;
}

function playback(trials) {
  $("trial").innerHTML = trials.map((t) => trialName(t.hello)).map((name, i) => `<option value="${i}">${esc(name)}</option>`).join("");
  $("trial").hidden = trials.length < 2;
  $("trial").addEventListener("change", (e) => {
    review(trials[Number(e.target.value)]);
    player.play(true);
  });
  // Open on a moment with something to see; #12.5 opens 12.5 s into the first trial.
  const asked = parseFloat(location.hash.slice(1));
  const last = trials[0].snaps.at(-1).t;
  review(trials[0], null, asked >= 0 ? asked : last * 0.55);
  if (!(asked >= 0) && !matchMedia("(prefers-reduced-motion: reduce)").matches) player.play(true);
  redraw();
}

// -------------------------------------------------------------- live reports

function hear(name, data) {
  if (name === "hello") {
    app.live = new Run(data);
    if (!app.review) begin(app.live);
  } else if (name === "console") {
    const before = app.console;
    app.console = data;
    // A trial that starts is what to look at, not an old one.
    const going = (one) => ["starting", "recording"].includes(one?.session.phase);
    if (app.review && going(data) && !going(before)) goLive();
    if (!before) {
      show(Object.keys(PANELS));
      const tab = document.querySelector('[data-tab="trials"]');
      tab.hidden = false;
      tab.click();
      setupConsole();
    }
    redraw();
  } else {
    for (const snap of data) app.live.take(snap);
    app.live.trim();
    app.live.heard = performance.now();
    app.stale = false;
    document.querySelector("main").classList.remove("stale");
    redraw();
  }
}

function listen() {
  const source = new EventSource("events");
  for (const name of ["hello", "console", "snaps"])
    source.addEventListener(name, (e) => hear(name, JSON.parse(e.data)));
  setInterval(() => {
    if (app.stale || (app.live && performance.now() - app.live.heard < STALE_MS)) return;
    app.stale = true;
    if (!app.review) document.querySelector("main").classList.add("stale");
    if (app.live?.snaps.length) redraw();
    else put($("alerts"), `<p class="critical">${ICONS.critical}監控程式沒有回應</p>`);
  }, 500);
}

const server = {
  mayAct: () => Boolean(app.key),
  async act(asked) {
    try {
      const response = await fetch("do", {
        method: "POST",
        headers: { "X-Console-Key": app.key ?? "" },
        body: JSON.stringify(asked),
      });
      return (await response.json()).problem;
    } catch {
      return "監控程式沒有回應";
    }
  },
  async keys(asked) {
    try {
      const response = await fetch("keys", {
        method: "POST",
        headers: { "X-Console-Key": app.key ?? "" },
        body: JSON.stringify(asked),
        signal: AbortSignal.timeout(ANSWER_MS),
      });
      return response.ok ? response.json() : null;
    } catch {
      return null; // the base stops by itself when nothing is said
    }
  },
  async output(name) {
    const response = await fetch(`output/${name}`).catch(() => null);
    return response?.ok ? response.json() : ["讀不到輸出"];
  },
  async review(name) {
    const response = await fetch(`trial/${encodeURIComponent(name)}`).catch(() => null);
    return response?.ok ? response.json() : null;
  },
  async film(name, camera) {
    // Whole, so that it can be scrubbed: the server sends no parts of files.
    const response = await fetch(`video/${encodeURIComponent(name)}/${camera}`).catch(() => null);
    return response?.ok ? URL.createObjectURL(await response.blob()) : null;
  },
  async show(name, figure) {
    const response = await fetch(`camera/${name}`).catch(() => null);
    if (!response?.ok) return;
    const img = figure.querySelector("img");
    await showPicture(img, await response.blob());
    img.hidden = false;
  },
  // One picture after the other, so a slow connection shows fewer and not later ones.
  async watch(name, figure) {
    const img = figure.querySelector("img");
    for (;;) {
      const on = app.console?.cameras?.[name]?.state === "ok" && showsPictures() && !app.review && !placing.open && !document.hidden;
      if (on) {
        const response = await fetch(`camera/${name}`).catch(() => null);
        if (response?.ok) await showPicture(img, await response.blob());
      }
      await new Promise((done) => setTimeout(done, on ? 80 : 400));
    }
  },
};

async function showPicture(img, blob) {
  const old = img.src;
  img.src = URL.createObjectURL(blob);
  await img.decode().catch(() => {});
  if (old) URL.revokeObjectURL(old);
}

// --------------------------------------------------------------------- setup

const tabs = { shown: "curves-tab" };
function setupTabs() {
  for (const button of document.querySelectorAll("[data-tab]"))
    button.addEventListener("click", () => {
      const { tab, group } = button.dataset;
      for (const other of document.querySelectorAll(`[data-group="${group}"]`)) {
        other.setAttribute("aria-selected", other === button);
        $(other.dataset.tab).hidden = other !== button;
      }
      if (group === "signals") tabs.shown = tab;
      redraw();
    });
}

for (const el of document.querySelectorAll("x-math")) {
  const symbol = $(`m-${el.getAttribute("name")}`);
  const [w, h, shift] = symbol.dataset.size.split(" ");
  el.innerHTML = `<svg role="img" aria-label="${esc(symbol.dataset.tex)}" style="width:${w}ex;height:${h}ex;vertical-align:${shift}ex"><use href="#${symbol.id}"/></svg>`;
}
setupTabs();
setupCurves();
setupScene();
setupBodies();
setupLayout();
$("live").addEventListener("click", goLive);
$("back").addEventListener("click", goLive);
$("play").addEventListener("click", () => player.play(!player.running));
$("seek").addEventListener("input", (e) => {
  player.running = false;
  player.seek(player.run.start + Number(e.target.value) / 100);
});
$("speed").addEventListener("change", (e) => (player.speed = Number(e.target.value)));
$("events").addEventListener("click", (e) => {
  const at = e.target.closest("[data-time]");
  if (at) stopAt(Number(at.dataset.time));
});
document.addEventListener("keydown", (e) => {
  if (driveKey(e)) return e.preventDefault();
  if (e.target.closest("select, input, textarea, dialog") || e.ctrlKey || e.metaKey || e.altKey) return;
  if (e.target.closest("button") && (e.key === " " || e.key === "Enter")) return;
  if (consoleKey(e)) e.preventDefault();
  else if (app.review && ["Escape", " ", "ArrowRight", "ArrowLeft"].includes(e.key)) {
    e.preventDefault();
    if (e.key === " ") player.play(!player.running);
    else if (e.key === "Escape" && app.live) goLive();
    else if (e.key.startsWith("Arrow")) {
      player.running = false;
      player.seek(app.cursor + (e.key === "ArrowRight" ? 1 : -1));
    }
  } else if (e.key === "Escape" && app.cursor != null) goLive();
});
const resized = new ResizeObserver(redraw);
for (const id of ["curves", "scene"]) resized.observe($(id));

if (!window.TASK_DEMO) {
  show(["status", "scene", "mocap", "signals", "lists"]);
  // Without a console there are no trials to list; the first `console` report brings them.
  $("trials").hidden = document.querySelector('[data-tab="trials"]').hidden = true;
  document.querySelector('[data-tab="events"]').click();
}
if (window.TASK_REPLAY) playback(window.TASK_REPLAY);
else if (window.TASK_DEMO) demo(window.TASK_DEMO);
else {
  // The key comes once, after the #, and is taken out of the address.
  const key = new URLSearchParams(location.hash.slice(1)).get("key");
  if (key) {
    store.set("key", key);
    history.replaceState(null, "", location.pathname);
  }
  app.key = store.get("key");
  backend = server;
  listen();
}
