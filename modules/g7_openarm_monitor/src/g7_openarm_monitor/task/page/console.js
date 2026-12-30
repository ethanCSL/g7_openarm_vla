// What the person does: collect trials, start and stop programs, look at a trial again.
// `backend` carries the requests out: the server (app.js), or pretended ones (demo.js).

let backend = null;

const KEYS = { next: "→", redo: "←", pause: "P", finish: "Esc", hold: "H" };

async function act(asked) {
  const problem = await backend.act(asked);
  say(problem);
  return !problem;
}

let saying = 0;
function say(text) {
  $("problem").textContent = text;
  $("problem").hidden = !text;
  clearTimeout(saying);
  if (text) saying = setTimeout(() => ($("problem").hidden = true), 8000);
}

// ---------------------------------------------------------------- collecting

const mayAct = () => backend?.mayAct() && !app.stale;
const problemsOf = (trial) => trial.problems.map(checked);
const titleOf = (trial) => trial.task || "試驗";

const MESSAGES = {
  refused: (m) => {
    const { streams } = app.live.snaps.at(-1);
    if (Object.keys(m.missing).every((name) => streams[name]?.level < 2 || !needed(name))) return "訊號都回來了，可以開始";
    const lost = Object.entries(m.missing);
    const why = lost.every(([, w]) => w === "not tracked in Motive") ? "OptiTrack 追蹤不到" : "沒有收到";
    return `還不能錄：${why}${listed(lost.map(([name]) => name))}`;
  },
  silent: () => "錄檔程式沒有回應，請看它的輸出",
  not_saved: () => "這一次沒有存檔，請看錄檔程式的輸出",
  empty: () => "這一次沒有存檔：沒有手臂的資料",
  redo: () => "已丟掉剛才那筆，會再錄一次",
  done: (m) => `收完了，這輪留下 ${m.count} 筆`,
  error: (m) => m.text,
};

// Why no camera films what is collected now; "" when one does.
function unfilmed({ phase, seconds }) {
  if (phase === "saving") return "";
  const { cameras, far } = app.console;
  const all = Object.values(cameras ?? {});
  // It begins a moment after the arms' signals.
  if (all.some((c) => (phase === "recording" && seconds > 2 ? c.recording != null : c.state === "ok"))) return "";
  const why = !cameras ? "相機沒有開" : far?.problem ? cameraBriefly(far.problem) : all.length ? "相機沒有在錄影" : "沒有指定相機";
  return `${why}，${phase === "recording" ? "這次" : "錄的資料"}不會有影像`;
}

function drawCollect() {
  const { session, trials } = app.console;
  const { phase, paused, settings, message } = session;
  const idle = phase === "idle";
  const busy = phase === "starting" || phase === "saving";
  const box = $("collect");
  box.dataset.phase = phase === "reset" && paused ? "paused" : phase;
  const number = Math.min(session.done + (phase === "recording" || !idle ? 1 : 0), settings.trials);
  $("count").textContent = idle ? "" : `第 ${number} / ${settings.trials} 次`;

  const PHASES = {
    idle: "待命",
    starting: "準備錄製",
    recording: `錄製中 <b>${num(session.seconds, 0)}</b> 秒`,
    saving: "存檔與檢查中",
    reset: paused ? "暫停中" : `<b>${num(Math.ceil(session.left), 0)}</b> 秒後開始`,
  };
  put($("phase"), PHASES[phase]);
  const share =
    phase === "recording"
      ? session.seconds / settings.trial_s
      : phase === "reset"
        ? 1 - session.left / Math.max(settings.reset_s, 1)
        : 0;
  $("phase-bar").style.width = `${clamp(share, 0, 1) * 100}%`;

  const last = trials.find((t) => t.trial === session.last);
  const lines = [];
  if (phase === "recording") lines.push(`${settings.task ? `${esc(settings.task)}，` : ""}最長 ${num(settings.trial_s, 0)} 秒`);
  else if (message) lines.push(esc(MESSAGES[message.code](message)));
  if (last && phase !== "recording") {
    const bad = problemsOf(last);
    lines.push(`剛才這筆：${num(last.seconds, 0)} 秒`);
    if (bad.length) lines.push(`<span class="warn">${ICONS.warning}建議重錄。${esc(bad.join("；"))}</span>`);
    else lines.push(`<span class="fine">${ICONS.done}檢查沒有問題</span>`);
  }
  if (phase === "reset" && !message) lines.push(paused ? "" : "把場景擺回起點");
  if (idle && !message && !last) lines.push("每次存一個檔，按鍵同 LeRobot");
  const dark = unfilmed(session);
  if (dark) lines.push(`<span class="warn">${ICONS.warning}${esc(dark)}</span>`);
  put($("hint"), lines.filter(Boolean).map((l) => `<span>${l}</span>`).join(""));

  const main = $("main");
  const MAIN = { idle: "開始收資料", recording: `結束這次<kbd>${KEYS.next}</kbd>`, reset: `現在開始<kbd>${KEYS.next}</kbd>` };
  put(main, MAIN[phase] ?? "請稍候");
  const can = mayAct();
  main.disabled = !can || busy || (idle && driverBusy());
  $("redo").disabled = !can || phase === "starting" || !(phase === "recording" || phase === "saving" || session.last);
  put($("redo"), `${phase === "recording" ? "重錄這次" : "重錄上次"}<kbd>${KEYS.redo}</kbd>`);
  $("pause").disabled = !can || idle;
  put($("pause"), `${paused ? "繼續" : phase === "reset" ? "暫停" : "錄完暫停"}<kbd>${KEYS.pause}</kbd>`);
  $("finish").disabled = !can || idle;
  $("settings").hidden = !idle;
  for (const id of ["redo", "pause", "finish"]) $(id).hidden = idle && !(id === "redo" && session.last);
}

function sessionSettings() {
  const form = new FormData($("settings"));
  return {
    trials: Number(form.get("trials")),
    trial_s: Number(form.get("trial_s")),
    reset_s: Number(form.get("reset_s")),
    task: form.get("task"),
    note: form.get("note"),
  };
}

function press(what) {
  const session = app.console?.session;
  if (!session) return;
  if (what === "main") act(session.phase === "idle" ? { action: "begin", settings: sessionSettings() } : { action: "next" });
  else if (what === "pause") act({ action: "pause", on: !session.paused });
  else act({ action: what });
}

// ------------------------------------------------------------------ programs

const ARM_MODES = { HOLD: "停住", HOME: "回初始姿勢", POSE: "移到指定姿勢", WAITING: "等待跟隨", TRACKING: "跟隨中", ACTIVE: "跟隨中" };
const PROGRAMS = {
  robot: { name: "手臂硬體", where: "Thor", asks: "馬達會上力", option: ["mode", { "": "照設定檔", "base-only": "只開底盤" }] },
  arms: { name: "手臂控制", asks: "手臂會動", option: ["script", { "real_vr.py": "VR 遙操作", "real.py": "滑鼠拖曳" }] },
  mocap: { name: "OptiTrack", asks: "會結束別處開的驅動" },
  cameras: { name: "相機" },
  recorder: { name: "錄檔" },
  link: { name: "網路檢查" },
};

// [text, level]: what the data say comes before what the program says of itself.
function programNote(name, one, snap) {
  const { streams, recorder } = snap;
  const ended = one.state === "failed" ? `已結束（代碼 ${one.code}）：${one.line}` : "";
  if (name === "robot")
    return streams.state.level < 2 ? [`${streams.state.hz} Hz${snap.drives?.join() === "base" ? "，只開底盤" : ""}`, "good"] : [ended || "沒有訊號", one.state === "off" ? "off" : "bad"];
  if (name === "arms") {
    if (one.state === "outside") return [`${one.what}，在別的終端機`, "good"];
    if (one.state === "running") {
      const s = one.status;
      if (!s) return [one.line || "啟動中", "wait"];
      const ready = s.ready === "ready" ? "" : "，裝置還沒就緒";
      if (one.options.script === "control_base.py") return [`底盤，${{ TRACKING: "跟著按鍵", HOLD: "停住" }[s.mode] ?? "準備中"}`, "good"];
      return [`${ARM_MODES[s.mode] ?? s.mode}，${s.source === "vr" ? "VR" : s.source}${ready}`, ready ? "wait" : "good"];
    }
    return [ended || "沒有開啟", ended ? "bad" : "off"];
  }
  if (name === "mocap") {
    const bodies = bodiesOf(snap);
    const gone = bodies.filter((b) => streams[b].level === 2);
    const lost = gone.filter(needed);
    const { hz } = streams[bodies.find((b) => !gone.includes(b))] ?? {};
    if (!lost.length && hz) return [`${bodies.length - gone.length} 個剛體，${hz} Hz`, "good"];
    if (gone.length < bodies.length) return [`看不到${names(lost)}`, "bad"];
    return one.state === "running" ? ["開著，還沒有資料", "wait"] : [ended || "沒有訊號", "off"];
  }
  if (name === "cameras") {
    const all = Object.values(app.console.cameras ?? {});
    const good = all.filter((c) => c.state === "ok");
    const { problem, copying } = app.console.far ?? {};
    if (problem) return [cameraBriefly(problem), problem.startsWith("starting") ? "wait" : "bad"];
    if (!all.length) return [ended || (one.state === "running" ? "啟動中" : "沒有開啟"), ended ? "bad" : one.state === "running" ? "wait" : "off"];
    const bad = Object.entries(app.console.cameras).find(([, c]) => c.state === "error");
    const way = copying ? `，${copying.trials.length} 筆影片${copying.on ? "複製中" : "錄完再複製"}（${copying.mb} MB）` : "";
    return [`${good.length} / ${all.length} 台${bad ? `，${CAMERAS[bad[0]]}：${cameraBriefly(bad[1].error)}` : way}`, good.length === all.length ? "good" : "bad"];
  }
  if (name === "recorder") {
    if (one.state === "outside") return ["在別的終端機", "good"];
    if (!recorder) return [ended || (one.state === "running" ? "啟動中" : "沒有開啟，開始時會自動開"), ended ? "bad" : "off"];
    const lost = Object.keys(recorder.missing ?? {}).filter(needed).length;
    return recorder.state === "recording" ? ["錄製中", "good"] : lost ? [`待命，缺 ${lost} 個訊號`, "wait"] : ["待命", "good"];
  }
  if (one.state === "running") return [one.line || "檢查中", "wait"];
  if (one.code != null) return one.code === 0 ? ["通過，沒有超過 50 ms 的中斷", "good"] : ["沒有通過，請看輸出", "bad"];
  return ["量一分鐘的手臂訊號", "off"];
}

const programs = {};
function buildPrograms() {
  $("program-list").innerHTML = Object.entries(PROGRAMS)
    .map(
      ([name, p]) => `<li data-program="${name}">
        <i class="lamp"></i>
        <button type="button" class="name" data-output="${name}">${p.name}${p.where ? `<small>${p.where}</small>` : ""}</button>
        <span class="state"></span>
        ${p.option ? `<select aria-label="${p.name}的選項">${Object.entries(p.option[1]).map(([v, t]) => `<option value="${v}">${t}</option>`).join("")}</select>` : ""}
        <button type="button" class="go"></button>
        ${
          name === "arms"
            ? `<div class="commands"><button type="button" data-arms="hold">停住<kbd>${KEYS.hold}</kbd></button><button type="button" data-arms="wbc start" data-sure>開始跟隨</button><button type="button" data-arms="home" data-sure>回初始姿勢</button></div>`
            : ""
        }</li>`,
    )
    .join("");
  for (const li of $("program-list").children) {
    const name = li.dataset.program;
    const select = li.querySelector("select");
    programs[name] = { li, select, lamp: li.querySelector(".lamp"), state: li.querySelector(".state"), go: li.querySelector(".go") };
    if (select) select.addEventListener("change", () => (select.dataset.chosen = "1"));
    programs[name].go.addEventListener("click", (e) => runProgram(name, e.currentTarget));
  }
  $("program-list").addEventListener("click", (e) => {
    const command = e.target.closest("[data-arms]");
    const output = e.target.closest("[data-output]");
    if (output) showOutput(output.dataset.output);
    if (command && sure(command)) act({ action: "arms", command: command.dataset.arms });
  });
}

// Buttons that make the arms move, or end what somebody else started, ask once more, in place.
function sure(button) {
  if (!("sure" in button.dataset) || button.classList.contains("asking")) {
    button.classList.remove("asking");
    button.put = null; // its words are drawn again
    return true;
  }
  const words = button.innerHTML;
  button.classList.add("asking");
  button.textContent = button.dataset.sure || "手臂會動，再按一次";
  if (button.classList.contains("go")) redraw();
  setTimeout(() => {
    button.classList.remove("asking");
    button.put = null;
    if (button.classList.contains("go")) redraw();
    else button.innerHTML = words;
  }, 3000);
  return false;
}

function runProgram(name, button) {
  const one = app.console.programs[name];
  if (one.state === "running") return act({ action: "stop", program: name });
  if (one.state === "outside") return sure(button) && act({ action: "stop", program: name });
  if (name === "robot" && !one.startable) return showOutput(name);
  if (!sure(button)) return;
  const { select } = programs[name];
  const options = select ? { [PROGRAMS[name].option[0]]: select.value } : {};
  act({ action: "start", program: name, options });
}

function drawPrograms(snap) {
  for (const [name, el] of Object.entries(programs)) {
    const one = app.console.programs[name];
    const [text, level] = programNote(name, one, snap);
    el.lamp.dataset.level = level;
    // The narrow row has no room for the reason in the button that asks for a second press.
    const asking = el.go.classList.contains("asking");
    el.state.textContent = asking ? PROGRAMS[name].asks : text;
    el.state.title = text;
    const on = one.state === "running" || one.state === "stopping";
    if (el.select) {
      el.select.hidden = on || one.state === "outside" || (name === "robot" && !one.startable);
    }
    const { go } = el;
    // Only the OptiTrack driver of another terminal can be ended here: it moves nothing.
    const theirs = name === "mocap" && one.state === "outside";
    if (!go.classList.contains("asking")) {
      const manual = name === "robot" && !one.startable;
      go.textContent = one.state === "stopping" ? "停止中" : on || theirs ? "停止" : manual ? "怎麼開" : name === "link" ? "檢查" : "啟動";
      if (theirs || (["robot", "arms"].includes(name) && !on && !manual)) go.dataset.sure = "再按一次";
      else delete go.dataset.sure;
    }
    // Data that arrive although nothing was started here come from another terminal or computer.
    const elsewhere = ["robot", "mocap"].includes(name) && one.state !== "running" && one.state !== "stopping" && level === "good";
    go.hidden = !theirs && (one.state === "outside" || elsewhere);
    go.disabled = (theirs && one.other?.state === "ending") || (!mayAct() && !(name === "robot" && !one.startable)) || one.state === "stopping";
    if (name === "arms") {
      el.li.querySelector(".commands").hidden = one.state !== "running" || !one.status;
      for (const b of el.li.querySelectorAll("[data-arms]"))
        b.disabled = !mayAct() || ((calibrating() || driverBusy()) && b.dataset.arms !== "hold");
    }
  }
}

let shownOutput = null;
async function showOutput(name) {
  const box = $("output");
  shownOutput = name;
  $("output-name").textContent = `${PROGRAMS[name].name}的輸出`;
  const command = app.console.terminal[name];
  const byPage = app.console.programs.robot.startable;
  $("terminal").hidden = !command;
  if (command) {
    $("terminal-where").textContent =
      name === "robot"
        ? byPage
          ? "按啟動就會在 Thor 上執行，不必開終端機。也可以自己在 Thor 的終端機執行："
          : "在 Thor 的終端機執行，會要求 sudo 密碼："
        : name === "cameras" && app.console.far?.address
          ? byPage
            ? "相機接在 Thor，按啟動就會在 Thor 上執行。也可以自己在 Thor 的終端機執行："
            : "相機接在 Thor，在 Thor 的終端機執行，開著就好："
          : "也可以改在控制電腦的終端機執行：";
    $("terminal-command").textContent = command;
  }
  if (!box.open) box.showModal();
  while (box.open && shownOutput === name) {
    const lines = await backend.output(name);
    const pre = $("output-text");
    const low = pre.scrollHeight - pre.scrollTop - pre.clientHeight < 30;
    pre.textContent = lines.length ? lines.join("\n") : "還沒有輸出";
    if (low) pre.scrollTop = pre.scrollHeight;
    await new Promise((done) => setTimeout(done, 1000));
  }
}

// ------------------------------------------------------------------- cameras

// Without them the browser has less to do and nothing comes over the cable; the videos are made
// where the cameras are plugged in.
let livePictures = lasting.get("pictures") !== false;
const showsPictures = () => livePictures;

function buildCameras() {
  $("pictures").innerHTML = Object.entries(CAMERAS)
    .map(
      ([name, words]) => `<figure data-camera="${name}">
        <img alt="${words}相機" hidden /><video muted playsinline hidden></video><canvas hidden></canvas>
        <p></p><figcaption>${words}<span></span></figcaption></figure>`,
    )
    .join("");
  for (const figure of $("pictures").children) backend.watch?.(figure.dataset.camera, figure);
  $("live-pictures").addEventListener("click", () => {
    livePictures = !livePictures;
    lasting.set("pictures", livePictures);
    redraw();
  });
}

function drawCameras() {
  const seen = app.console?.cameras;
  const { problem, copying } = app.console?.far ?? {};
  const button = $("live-pictures");
  button.hidden = !app.console || Boolean(app.review) || placing.open;
  button.setAttribute("aria-pressed", showsPictures());
  button.title = showsPictures() ? "關掉可以減輕這台電腦的負擔，照樣錄影" : "現在不顯示畫面，照樣錄影";
  for (const figure of $("pictures").children) {
    const name = figure.dataset.camera;
    const one = seen?.[name];
    const [img, video, note, side] = ["img", "video", "p", "figcaption span"].map((s) => figure.querySelector(s));
    const again = Boolean(app.review);
    const film = again && app.review.films?.[name];
    video.hidden = !film;
    img.hidden = again || !one || one.state !== "ok" || !img.src || !showsPictures();
    figure.classList.toggle("live", !again && one?.state === "ok");
    note.textContent = again
      ? film || figure.classList.contains("drawn")
        ? ""
        : copying?.trials.includes(app.review.name)
          ? "影片還在 Thor，複製過來就能看"
          : "這一筆沒有影像"
      : !seen
        ? "相機沒有開"
        : !one
          ? problem
            ? figure.previousElementSibling
              ? "" // once is enough
              : cameraWords(problem)
            : "沒有指定相機，按「設定」選"
          : one.state === "error"
            ? cameraWords(one.error)
            : one.state !== "ok"
              ? "開啟中"
              : showsPictures()
                ? ""
                : "沒有顯示畫面，照樣錄影";
    const live = !again && one?.state === "ok";
    side.textContent = live ? `${one.recording != null ? "錄影 " : ""}${one.note ? cameraWords(one.note) : `${one.fps} fps`}` : "";
    const where = live && one.port ? `USB 孔 ${one.port}，序號 ${one.serial || "不明"}` : "";
    figure.title = where && one.note ? `${where}。${cameraWords(one.note)}` : where;
    side.classList.toggle("on", !again && one?.recording != null);
    if (film) follow(video, S.t - film);
  }
  backend.drawPictures?.();
}

// The video follows the time that the other panels show.
function follow(video, t) {
  if (!video.duration) return;
  const goal = clamp(t, 0, video.duration - 0.01);
  if (player.running && Math.abs(video.currentTime - goal) < 0.3) {
    video.playbackRate = player.speed;
    if (video.paused) video.play().catch(() => {});
    return;
  }
  if (!player.running && !video.paused) video.pause();
  if (Math.abs(video.currentTime - goal) > 0.04 && !video.seeking) video.currentTime = goal;
}

// -------------------------------------------------------------- the trials

let listed_ = "";
function drawTrials() {
  const { trials } = app.console;
  const kept = trials.filter((t) => t.kept).length;
  $("kept").textContent = trials.length ? `留下 ${kept} 筆，丟掉 ${trials.length - kept} 筆` : "";
  const now = JSON.stringify([trials, app.console.tasks, app.review?.name, mayAct()]);
  if (now === listed_) return;
  listed_ = now;
  $("trials").innerHTML = trials.length
    ? trials
        .slice()
        .reverse()
        .map((t) => {
          const bad = problemsOf(t);
          const level = !t.kept ? "gone" : bad.length ? "warning" : "good";
          return `<li class="${level}${app.review?.name === t.trial ? " front" : ""}">
            <button type="button" class="open" data-open="${esc(t.trial)}" title="${esc(bad.join("\n") || t.trial)}">
              <i></i><time>${new Date(t.at * 1000).toLocaleTimeString("zh-TW", { hour12: false, hour: "2-digit", minute: "2-digit" })}</time>
              <span>${esc(titleOf(t))}<small>${num(t.seconds, 0)} 秒${bad.length ? `，${bad.length} 個警告` : ""}${Object.keys(t.videos ?? {}).length ? "" : "，沒有影像"}${t.note ? `，${esc(t.note)}` : ""}</small></span></button>
            <button type="button" class="quiet" data-keep="${esc(t.trial)}" data-kept="${!t.kept}" ${mayAct() ? "" : "disabled"}>${t.kept ? "丟掉" : "救回"}</button></li>`;
        })
        .join("")
    : "<li class='none'>還沒有收資料</li>";
  $("tasks").innerHTML = [...new Set([...app.console.tasks, ...trials.map((t) => t.task).filter(Boolean)])]
    .map((task) => `<option value="${esc(task)}"></option>`)
    .join("");
}

async function openTrial(name) {
  const trial = app.console.trials.find((t) => t.trial === name);
  const data = await backend.review(name);
  if (!data) return say("這一筆沒有留下可以回放的紀錄");
  review(data, trial);
  app.review.films = {};
  const zero = data.snaps[0];
  for (const [camera, start] of Object.entries(trial?.videos ?? {})) {
    const url = await backend.film?.(name, camera);
    if (!url || app.review?.name !== name) continue;
    document.querySelector(`[data-camera="${camera}"] video`).src = url;
    app.review.films[camera] = zero.t + (start - zero.clock);
  }
  redraw();
}

// --------------------------------------------------------------------- setup

function setupConsole() {
  buildPrograms();
  buildCameras();
  // The defaults of console.toml, or what this window asked for last.
  const settings = { ...app.console.session.settings, ...store.get("session"), task: app.console.task };
  for (const [key, value] of Object.entries(settings)) {
    const field = $("settings").elements[key];
    if (field) field.value = value ?? "";
  }
  setupChoice();
  setupPlaces();
  setupCalibrate();
  setupDrive();
  $("settings").addEventListener("change", () => store.set("session", sessionSettings()));
  // Each task has its own list of bodies that it needs.
  $("settings").elements.task.addEventListener("change", (e) => mayAct() && act({ action: "task", task: e.target.value }));
  $("settings").addEventListener("submit", (e) => e.preventDefault());
  for (const id of ["main", "redo", "pause", "finish"]) $(id).addEventListener("click", () => press(id));
  $("trials").addEventListener("click", (e) => {
    const open = e.target.closest("[data-open]");
    const keep = e.target.closest("[data-keep]");
    if (open) openTrial(open.dataset.open);
    if (keep) act({ action: "keep", trial: keep.dataset.keep, kept: keep.dataset.kept === "true" });
  });
  $("copy").addEventListener("click", async () => {
    await navigator.clipboard?.writeText($("terminal-command").textContent).catch(() => {});
    $("copy").textContent = "已複製";
    setTimeout(() => ($("copy").textContent = "複製"), 1500);
  });
  $("close-output").addEventListener("click", () => $("output").close());
}

// LeRobot's keys. They act on the session also while a trial is looked at.
function consoleKey(e) {
  const session = app.console?.session;
  if (!session || !mayAct() || e.repeat || $("output").open) return false;
  const key = e.key.toLowerCase();
  if (key === "h" || e.code === "KeyH" || (key === "escape" && driverBusy())) {
    if (app.console.programs.arms.state === "running") act({ action: "arms", command: "hold" });
    return true;
  }
  if (calibrateKey(key)) return true;
  if (session.phase === "idle") return false;
  const what = { arrowright: "main", n: "main", arrowleft: "redo", r: "redo", p: "pause", escape: "finish", q: "finish" }[key];
  if (!what || $(what).disabled) return false;
  press(what);
  return true;
}

function drawConsole(snap) {
  drawCollect();
  drawCalibrate();
  drawDrive(snap);
  drawPrograms(snap);
  drawTrials();
}
