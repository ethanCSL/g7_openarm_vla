// The console without a robot, for a file that opens anywhere: made-up trials are played
// when recording is asked for, and the programs are pretended. Only export.py puts this
// into a page. The order of a session is session.py's.

function demo(trials) {
  const PERIOD = 0.2;
  const began = Date.now() / 1000;
  const on = (options = {}) => ({ state: "running", since: began, code: null, options, line: "" });
  const programs = {
    robot: { state: "off", startable: false },
    arms: { ...on({ script: "real_vr.py" }), status: { mode: "TRACKING", source: "vr", ready: "ready" } },
    mocap: on(),
    cameras: on({ head: "realsense" }),
    recorder: on(),
    link: { state: "off" },
  };
  const outputs = {
    arms: ["hardware found: driving [left arm, right arm]", "Selected vr. ready", "wbc start"],
    mocap: ["[mocap_optitrack_driver_node]: Configured!", "[mocap_optitrack_driver_node]: Activated!"],
    recorder: ["Enter: start or stop   q: quit"],
    cameras: ["pictures: head (realsense), left_wrist (realsense), right_wrist (realsense)"],
  };
  const session = {
    phase: "idle", paused: false, done: 0, last: null, message: null, seconds: 0, left: null,
    settings: { trials: 20, trial_s: 60, reset_s: 30, task: "插孔", note: "" },
  };
  const list = [];
  const kept = new Map();
  let since = 0;
  let throwAway = false;
  let finishing = false;
  let left = 0;
  let next = 0;
  let at = 0; // the report of the made-up trial that is shown
  let trial = null; // what is being recorded
  let now = 0;

  const to = (phase) => {
    session.phase = phase;
    since = now;
  };
  const reset = () => {
    to("reset");
    left = session.settings.reset_s;
  };
  // By task, as console.py keeps them.
  const without = { 插孔: [], 接頭: [], 鎖螺帽: [] };
  let task = "插孔";
  const ignored = { has: (b) => without[task].includes(b) };
  const bodies = bodiesOf(trials[0].snaps[0]);
  const lost = () => (programs.mocap.state === "running" ? [] : bodies);
  const missing = () => lost().filter((b) => !ignored.has(b));
  const start = () => {
    session.message = null;
    throwAway = false;
    if (missing().length) {
      session.message = { code: "refused", missing: Object.fromEntries(missing().map((b) => [b, "nothing arrives"])) };
      reset();
      session.paused = true;
      return;
    }
    at = 0;
    trial = { name: `${session.settings.task || "trial"}-${String(list.length + 1).padStart(3, "0")}`, snaps: [], source: next };
    to("recording");
  };
  const stop = () => to("saving");
  const keep = (name, wanted) => {
    const one = list.find((t) => t.trial === name);
    if (one) one.kept = wanted;
    if (session.last === name && !wanted) session.last = null;
  };
  const save = () => {
    const snaps = trial.snaps;
    const share = (body) => snaps.filter((s) => s.streams[body].level < 2).length / snaps.length;
    const longest = (body) => {
      let [most, run] = [0, 0];
      for (const s of snaps) most = Math.max(most, (run = s.streams[body].level === 2 ? run + 1 : 0));
      return num(most * PERIOD, 1);
    };
    const problems = bodies
      .filter((b) => !ignored.has(b) && share(b) < 0.97)
      .map((b) => `${b}: tracked ${Math.round(share(b) * 100)}%, longest dropout ${longest(b)} s`);
    list.push({
      trial: trial.name, at: Date.now() / 1000, seconds: snaps.length * PERIOD,
      task: session.settings.task, note: session.settings.note,
      problems, notes: [], videos: {}, kept: !throwAway,
    });
    kept.set(trial.name, { name: trial.name, hello: { ...trials[trial.source].hello, kind: "replay" }, snaps });
    next = (trial.source + 1) % trials.length;
    choose.value = next;
    if (throwAway) session.message = { code: "redo" };
    else {
      session.last = trial.name;
      session.done += 1;
    }
    if (finishing || session.done >= session.settings.trials) {
      session.message = { code: "done", count: session.done };
      to("idle");
    } else reset();
  };

  const actions = {
    begin({ settings }) {
      actions.task(settings);
      Object.assign(session, { settings, done: 0, paused: false, last: null });
      finishing = false;
      programs.recorder = on();
      start();
    },
    next() {
      if (session.phase === "recording") stop();
      else if (session.phase === "reset") {
        session.paused = false;
        start();
      }
    },
    redo() {
      if (session.phase === "recording") {
        throwAway = true;
        stop();
      } else if (session.last) {
        keep(session.last, false);
        session.done = Math.max(session.done - 1, 0);
        session.message = { code: "redo" };
        if (session.phase === "idle") reset();
      }
    },
    pause({ on: wanted }) {
      if (session.phase === "reset") {
        if (wanted) left = session.left;
        else since = now - (session.settings.reset_s - left);
      }
      session.paused = wanted;
    },
    finish() {
      if (session.phase === "recording") {
        finishing = true;
        stop();
      } else {
        session.message = { code: "done", count: session.done };
        to("idle");
      }
    },
    keep: ({ trial: name, kept: wanted }) => keep(name, wanted),
    need({ body, on: wanted }) {
      without[task] = without[task].filter((b) => b !== body).concat(wanted ? [] : [body]);
    },
    task({ task: name }) {
      without[name] ??= without[task];
      task = name;
    },
    start({ program, options }) {
      programs[program] = on(options);
      if (program === "arms") programs.arms.status = { mode: "HOLD", source: options.script === "real.py" ? "mujoco" : "vr", ready: "ready" };
      if (program === "link") setTimeout(() => (programs.link = { state: "off", code: 0 }), 4000);
    },
    stop({ program }) {
      programs[program] = { ...programs[program], state: "stopping" };
      setTimeout(() => (programs[program] = { state: "off", code: 0 }), 900);
    },
    arms({ command }) {
      (outputs.arms ??= []).push(command);
      programs.arms.status.mode = { hold: "HOLD", home: "HOME", "wbc start": "TRACKING" }[command];
    },
  };

  // The report that a robot standing at the start would give, or the trial's next one.
  const report = () => {
    const source = trials[session.phase === "idle" || session.phase === "reset" ? next : (trial?.source ?? next)];
    const running = session.phase === "recording" || session.phase === "saving";
    const base = source.snaps[running ? Math.min(at, source.snaps.length - 1) : 0];
    const full = source.snaps[Math.min(at + 40, source.snaps.length - 1)].streams; // rates that have settled
    const still = !running || at >= source.snaps.length;
    if (running) at += 1;
    const snap = { ...base, t: now, clock: Date.now() / 1000, events: [], recorder: { state: { recording: "recording", saving: "saving" }[session.phase] ?? "ready", missing: {} } };
    if (still) snap.streams = Object.fromEntries(Object.entries(full).map(([b, one]) => [b, { ...one, level: 0 }]));
    const steps = [3, 2, 1, 0].map((k) => Math.round((now - 0.1 - k * 0.05) * 100) / 100);
    const { feed } = base;
    const four = (rows) => (still ? steps.map(() => rows.at(-1)) : [...rows, ...steps].slice(0, rows.length).slice(-4));
    snap.feed = {
      t: steps.slice(-Math.min(feed.t.length, 4)),
      ...Object.fromEntries(["q", "lag", "tau", "grip"].map((k) => [k, four(feed[k]).slice(-Math.min(feed.t.length, 4))])),
      pose: Object.fromEntries(Object.entries(feed.pose).map(([b, rows]) => [b, four(rows).slice(-Math.min(feed.t.length, 4))])),
      off: feed.off,
    };
    if (!still) snap.events = base.events.map((e) => ({ ...e, t: now + e.t - base.t }));
    if (lost().length) {
      snap.streams = { ...snap.streams, ...Object.fromEntries(lost().map((b) => [b, { level: 2, hz: 0, why: "silent" }])) };
      snap.feed.pose = Object.fromEntries(Object.entries(snap.feed.pose).map(([b, rows]) => [b, rows.map(() => null)]));
      snap.feed.off = { left: null, right: null };
      snap.alerts = missing().map((what) => ({ level: "warning", code: "stream", what, why: "silent" }));
    } else if (!running) snap.alerts = snap.alerts.filter((a) => a.level === "info");
    else snap.alerts = snap.alerts.filter((a) => a.code !== "stream" || !ignored.has(a.what));
    return snap;
  };

  const state = () => {
    const camera = { kind: "realsense", state: "ok", error: "", fps: 30, size: [640, 480], recording: session.phase === "recording" ? 1 : null };
    session.seconds = now - since;
    session.left = session.phase === "reset" ? (session.paused ? left : Math.max(session.settings.reset_s - (now - since), 0)) : null;
    return structuredClone({
      programs, session, trials: list, head: programs.cameras.options?.head ?? "realsense", ignored: without[task],
      task, tasks: Object.keys(without).filter(Boolean),
      cameras: programs.cameras.state === "running" ? { head: camera, left_wrist: camera, right_wrist: camera } : null,
      terminal: {
        robot: "G7_DDS_INTERFACE=enP3p6s0 uv run scripts/real_robot.py",
        arms: "G7_DDS_INTERFACE=enx7cc2c65314b0 uv run scripts/real_vr.py --remote-hardware",
      },
    });
  };

  const tick = () => {
    now = Math.round((now + PERIOD) * 100) / 100;
    if (session.phase === "saving" && now - since > 0.7) save();
    else if (session.phase === "recording" && now - since >= session.settings.trial_s) stop();
    else if (session.phase === "reset" && !session.paused && now - since >= session.settings.reset_s) start();
    if (session.phase === "recording" && at === 0) to("recording");
    const snap = report();
    if (session.phase === "recording") trial.snaps.push(snap);
    hear("console", state());
    hear("snaps", [snap]);
  };

  backend = {
    mayAct: () => true,
    async act(asked) {
      actions[asked.action](asked);
      hear("console", state());
      return "";
    },
    output: async (name) => ["（試用版，這是示意的輸出）", ...(outputs[name] ?? [])],
    review: async (name) => kept.get(name),
    drawPictures,
  };

  // Not a camera: the 3D scene, as the cameras would see it.
  function drawPictures() {
    const { out, hands } = solids(S.run, S.run.at(S.t, S.run.feed.t));
    const on = app.review || app.console.cameras;
    for (const figure of $("pictures").children) {
      const el = figure.querySelector("canvas");
      figure.classList.add("drawn");
      el.hidden = !on;
      if (!on) continue;
      const [g, W, H] = canvas(el);
      g.fillStyle = color("grid");
      g.fillRect(0, 0, W, H);
      const name = figure.dataset.camera;
      const hand = hands[name.split("_")[0]];
      if (name === "head") render(g, W, H, out, { eye: [120, 0, 1120], target: [350, -40, 700], zoom: 1.3 });
      else if (hand)
        render(g, W, H, out, { eye: pose.at(hand, [0, 75, -150]), target: pose.at(hand, [0, 0, 30]), zoom: 1.0 }, V.mul(hand.y, 1));
      figure.querySelector("p").textContent = "";
      g.fillStyle = color("soft");
      g.textAlign = "left";
      g.fillText("示意畫面", 8, 17);
    }
  }

  const pick = document.createElement("p");
  pick.innerHTML = `下一次示範 <select id="next">${trials.map((t, i) => `<option value="${i}">${esc(trialName(t.hello))}</option>`).join("")}</select>`;
  $("source").after(pick);
  const choose = $("next");
  choose.addEventListener("change", () => (next = Number(choose.value)));

  app.demo = true;
  hear("hello", { ...trials[0].hello, kind: "live" });
  hear("console", state());
  // Shorter than in the lab: nothing has to be put back here.
  Object.entries({ trial_s: 40, reset_s: 5 }).forEach(([key, value]) => ($("settings").elements[key].value = value));
  // #20 opens 20 s into the first trial, #20.3 with three trials collected before.
  const asked = /^#(\d+)(?:\.(\d+))?$/.exec(location.hash);
  if (asked) {
    actions.begin({ settings: { ...session.settings, reset_s: 1, trial_s: 34 } });
    while (list.length < Number(asked[2] ?? 0)) tick();
    while (session.phase !== "recording" || now - since < Number(asked[1])) tick();
  } else for (let i = 0; i < 10; i++) tick();
  setInterval(tick, 1000 * PERIOD);
}
