// The console without a robot, for a file that opens anywhere: made-up trials are played
// when recording is asked for, and the programs are pretended. Only export.py puts this
// into a page. The order of a session is session.py's.

function demo(trials) {
  const PERIOD = 0.2;
  const ROBOT = "uv run scripts/real_robot.py";
  const began = Date.now() / 1000;
  const on = (options = {}) => ({ state: "running", since: began, code: null, options, line: "" });
  const programs = {
    robot: { ...on({ mode: "" }), startable: true },
    arms: { ...on({ script: "real_vr.py" }), status: { mode: "TRACKING", source: "vr", ready: "ready" } },
    mocap: on(),
    cameras: on(),
    recorder: on(),
    link: { state: "off" },
  };
  const thorDrives = () =>
    programs.robot.state !== "running" ? null : programs.robot.options.mode ? ["base"] : ["left arm", "right arm"];
  const outputs = {
    robot: ["robot computer: hardware interface for [left arm, right arm]", "rt/lowcmd 100 Hz"],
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
  const lost = () => (programs.mocap.state === "running" ? [] : present());
  const missing = () => [...(thorDrives() ? [] : ["state", "cmd"]), ...lost().filter((b) => !ignored.has(b))];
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
    const problems = present()
      .filter((b) => !ignored.has(b) && share(b) < 0.97)
      .map((b) => `${b}: tracked ${Math.round(share(b) * 100)}%, longest dropout ${longest(b)} s`);
    list.push({
      trial: trial.name, at: Date.now() / 1000, seconds: snaps.length * PERIOD,
      task: session.settings.task, note: session.settings.note,
      problems, notes: [], videos: programs.cameras.state === "running" ? setting.places : {}, kept: !throwAway,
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

  // The driver's list, and three things more in Motive than were recorded.
  const FIXED = { base: "base_link", left: "openarm_left", right: "openarm_right" };
  const recorded = bodies.filter((b) => !FIXED[b]);
  const inMotive = [...Object.values(FIXED), ...recorded, "plug", "socket", "my-box"];
  const rigid = {
    listed: [...Object.values(FIXED), ...recorded], fixed: Object.values(FIXED), motive: null, why: "", looking: false,
    refused: { "my-box": "-" }, unknown: [], behind: false, busy: false, problem: "",
  };
  let sent = [...recorded];
  const again = () => {
    Object.assign(rigid, { busy: true, behind: false });
    programs.mocap = { ...programs.mocap, state: "stopping" };
    setTimeout(() => {
      programs.mocap = on();
      sent = rigid.listed.filter((b) => inMotive.includes(b) && !rigid.fixed.includes(b));
      Object.assign(rigid, { busy: false, unknown: rigid.listed.filter((b) => !inMotive.includes(b)) });
    }, 1800);
  };
  const choice = {
    look() {
      rigid.looking = true;
      setTimeout(() => Object.assign(rigid, { looking: false, motive: inMotive }), 700);
    },
    set({ names: wanted }) {
      rigid.listed = wanted;
      if (programs.mocap.state === "running") again();
    },
    restart: again,
  };
  // Three cameras, and whose view each one has.
  const VIEWS = { "4-1": "head", "2-1": "left_wrist", "2-3": "right_wrist" };
  const shared = { head: ["4-1", 180], left_wrist: ["2-1", 0], right_wrist: ["2-3", 0] };
  const serialOf = (port) => `3496221${port.replace("-", "")}`;
  const placed = (at) => Object.fromEntries(Object.entries(at).map(([name, [port, rotate]]) => [name, { name, kind: "realsense", port, serial: serialOf(port), rotate }]));
  const setting = { places: placed(shared), compression: 27, local: false, plugged: null, error: "" };
  let camerasSince = -9;
  const arrange = (places, compression, local) => {
    Object.assign(setting, { places, compression, local, plugged: null });
    camerasSince = now;
  };
  const places = {
    look() {
      if (programs.cameras.state !== "running") programs.cameras = on();
      const at = (port) => Object.values(setting.places).find((p) => p.port === port)?.name ?? null;
      setting.plugged = Object.keys(VIEWS).map((port) => ({ kind: "realsense", model: "D435I", port, serial: serialOf(port), usb: "3.2", place: at(port), picture: at(port) ?? `spare ${port}` }));
    },
    set({ choice: { cameras: wanted, compression } }) {
      const portOf = Object.fromEntries(Object.keys(VIEWS).map((port) => [serialOf(port), port]));
      const used = Object.entries(wanted).filter(([, c]) => c.serial);
      arrange(placed(Object.fromEntries(used.map(([name, c]) => [name, [portOf[c.serial], c.rotate]]))), compression, true);
    },
    reset: () => arrange(placed(shared), 27, false),
  };
  const seen = () => {
    if (programs.cameras.state !== "running") return null;
    const open = now - camerasSince > 1.5;
    const one = ({ port, serial }) => ({
      kind: "realsense", state: open ? "ok" : "opening", error: "", fps: 30, size: [640, 480],
      recording: session.phase === "recording" ? 1 : null, port, serial, note: "",
    });
    return Object.fromEntries(Object.entries(setting.places).map(([name, place]) => [name, one(place)]));
  };
  const standing = { plug: [380, 190, 640, 1, 0, 0, 0], socket: [420, -150, 640, 1, 0, 0, 0] };
  const present = () => bodies.filter((b) => FIXED[b] || sent.includes(b)).concat(sent.filter((b) => standing[b]));
  const asSent = (snap) => {
    const { base } = snap.streams;
    const only = (all, more) =>
      Object.fromEntries([
        ...Object.entries(all).filter(([b]) => !recorded.includes(b) || sent.includes(b)),
        ...sent.filter((b) => standing[b]).map((b) => [b, more(b)]),
      ]);
    snap.streams = only(snap.streams, () => ({ ...base }));
    snap.feed.pose = only(snap.feed.pose, (b) => snap.feed.t.map(() => standing[b]));
    snap.alerts = snap.alerts.filter((a) => a.code !== "stream" || a.what in snap.streams);
  };

  // Much faster than the arms are. The zeros are off the first time, as after new motors.
  const cal = {
    phase: "idle", choices: [28, 12], count: 0, pose: 0, taken: 0, skipped: [], waiting: [], left_s: null, message: null,
    in_use: { created: "2026-12-24T16:20:00", poses: 28, arms: { left: 4.1, right: 3.8 }, zeros_in_it: false },
    good_mm: 5, result: null, zeros_command: "",
  };
  let calSince = 0;
  let zerosOff = true;
  const calTo = (phase, message = null) => {
    Object.assign(cal, { phase, message });
    calSince = now;
  };
  const calStop = (message) => {
    if (cal.taken >= 8) calTo("solving");
    else calTo("idle", message);
  };
  const stepCal = () => {
    const passed = now - calSince;
    if (cal.phase === "preparing" && passed > 1.5) {
      cal.waiting = [];
      calTo("moving");
    } else if (cal.phase === "moving" && passed > 0.5) {
      if (cal.pose === 0 && cal.taken) calTo("solving");
      else if (cal.pose === 0) {
        cal.pose = 1;
        calTo("moving");
      } else calTo("still");
    } else if (cal.phase === "still" && passed > 0.3) {
      if (cal.pose === 7 && !cal.skipped.length) cal.skipped.push({ pose: 7, code: "hidden", bodies: ["left"] });
      else cal.taken += 1;
      cal.pose = cal.pose < cal.count ? cal.pose + 1 : 0;
      calTo("moving");
    } else if (cal.phase === "solving" && passed > 1.2) {
      const all = cal.taken > 20;
      const off = all && zerosOff;
      const zeros = off
        ? {
            verdict: "off", before: { left: 6.4, right: 5.2 }, after: { left: 1.3, right: 1.1 },
            joints: [[1, 1.32, 0.09], [3, 1.28, 0.05], [9, -1.4, 0.08]].map(([j, deg, std]) => ({ joint: j, deg, std })),
          }
        : { verdict: "fine", before: { left: 1.3, right: 1.1 }, after: { left: 1.3, right: 1.1 }, joints: [] };
      const [left, right] = zerosOff ? [6.4, 5.2] : [1.3, 1.1];
      cal.result = {
        poses: cal.taken, arms: { left: { mm: left, deg: left / 6 }, right: { mm: right, deg: right / 6 } }, good: !zerosOff,
        moved: { base: [0.4, 0.1], left: [0.6, 0.2], right: [15.2, 6.0] }, base_moved_mm: 0.3, zeros: all ? zeros : null,
      };
      calTo("review");
    }
    cal.left_s = ["moving", "still"].includes(cal.phase) ? (cal.count - cal.taken) * 8.5 : null;
  };
  const calibrate = {
    begin({ poses }) {
      Object.assign(cal, { count: poses, pose: 0, taken: 0, skipped: [], result: null, zeros_command: "", waiting: ["arms", "right"] });
      programs.arms = { ...on({ script: "real.py" }), status: { mode: "POSE", source: "mujoco", ready: "ready" } };
      calTo("preparing");
    },
    pause: () => calTo("paused"),
    go: () => calTo("moving"),
    stop: () => calStop({ code: "stopped" }),
    accept() {
      const { arms, poses } = cal.result;
      const errors = Object.fromEntries(Object.entries(arms).map(([arm, one]) => [arm, one.mm]));
      const local = new Date(Date.now() - 60000 * new Date().getTimezoneOffset());
      cal.in_use = { created: local.toISOString().slice(0, 19), poses, arms: errors, zeros_in_it: false };
      calTo("idle", { code: "accepted" });
    },
    discard: () => calTo("idle", { code: "discarded" }),
    zeros() {
      zerosOff = false;
      cal.zeros_command = "cd ~/g7_openarm_vla && sed -i.before … config.toml   （試用版，這是示意的指令）";
      calTo("idle", { code: "zeros_written" });
    },
  };

  // The base, with the ramp of the real one.
  const base = {
    phase: "idle", message: null, page: "", loading: false, keys: "",
    speed: "slow", speeds: { slow: [0.05, 0.2], fast: [0.1, 0.4] }, velocity: null, moved: null,
  };
  let baseSince = 0;
  let baseHeard = 0;
  const baseTo = (phase, more = {}) => {
    Object.assign(base, { phase, keys: "", ...more });
    baseSince = now;
  };
  const stepBase = () => {
    const passed = now - baseSince;
    if (base.phase === "starting" && !base.loading && passed > 1.5) baseTo("starting", { loading: true });
    else if (base.phase === "starting" && base.loading && passed > 1.5) baseTo("driving");
    else if (base.phase === "ending" && passed > 1) {
      baseTo("idle", { velocity: null, moved: null });
      programs.arms = { state: "off", code: 0 };
    }
    if (programs.arms.status && driverBusy()) programs.arms.status.mode = base.phase === "driving" ? "TRACKING" : "HOLD";
    if (!base.velocity) return;
    const has = (key) => (base.phase === "driving" && now - baseHeard < 0.5 && base.keys.includes(key) ? 1 : 0);
    const [straight, turn] = base.speeds[base.speed];
    const goal = [has("w") - has("s"), has("a") - has("d"), has("q") - has("e")];
    const way = Math.max(1, Math.hypot(goal[0], goal[1]));
    const wanted = [(goal[0] * straight) / way, (goal[1] * straight) / way, goal[2] * turn * (180 / Math.PI)];
    base.velocity = base.velocity.map((v, i) => v + clamp(wanted[i] - v, -[0.1, 0.1, 15][i], [0.1, 0.1, 15][i]));
    const [ahead, left, turning] = base.velocity.map((v) => v * PERIOD);
    const yaw = (base.moved[2] * Math.PI) / 180;
    base.moved = [
      base.moved[0] + ahead * Math.cos(yaw) - left * Math.sin(yaw),
      base.moved[1] + ahead * Math.sin(yaw) + left * Math.cos(yaw),
      base.moved[2] + turning,
    ];
  };
  const driveBase = {
    begin({ page }) {
      programs.arms = { ...on({ script: "control_base.py" }), status: { mode: "HOLD", source: "keyboard", ready: "ready" } };
      baseTo("starting", { page, loading: false, message: null, velocity: [0, 0, 0], moved: [0, 0, 0] });
    },
    go: ({ page }) => baseTo("starting", { page, loading: true, message: null }),
    hold: () => baseTo("held", { message: null }),
    end: () => baseTo("ending", { message: null }),
  };

  const actions = {
    drive: (asked) => driveBase[asked.what](asked),
    calibrate: (asked) => calibrate[asked.what](asked),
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
    bodies: (asked) => choice[asked.what](asked),
    cameras: (asked) => places[asked.what](asked),
    need({ body, on: wanted }) {
      without[task] = without[task].filter((b) => b !== body).concat(wanted ? [] : [body]);
    },
    task({ task: name }) {
      without[name] ??= without[task];
      task = name;
    },
    start({ program, options }) {
      programs[program] = { ...programs[program], ...on(options) };
      if (program === "robot" && options.mode) programs.arms = { state: "off", code: 0 };
      if (program === "arms") programs.arms.status = { mode: "HOLD", source: options.script === "real.py" ? "mujoco" : "vr", ready: "ready" };
      if (program === "link") setTimeout(() => (programs.link = { state: "off", code: 0 }), 4000);
    },
    stop({ program }) {
      if (program === "arms" && driverBusy()) return driveBase.end();
      programs[program] = { ...programs[program], state: "stopping" };
      const { startable } = programs[program];
      setTimeout(() => (programs[program] = { state: "off", code: 0, startable }), 900);
    },
    arms({ command }) {
      if (["moving", "still"].includes(cal.phase)) return calibrate.pause();
      if (["starting", "driving"].includes(base.phase)) return driveBase.hold();
      (outputs.arms ??= []).push(command);
      programs.arms.status.mode = { hold: "HOLD", home: "HOME", "wbc start": "TRACKING" }[command];
    },
  };

  // The report that a robot standing at the start would give, or the trial's next one.
  const report = () => {
    const source = trials[session.phase === "idle" || session.phase === "reset" ? next : (trial?.source ?? next)];
    const running = session.phase === "recording" || session.phase === "saving";
    const shown = source.snaps[running ? Math.min(at, source.snaps.length - 1) : 0];
    const full = source.snaps[Math.min(at + 40, source.snaps.length - 1)].streams; // rates that have settled
    const still = !running || at >= source.snaps.length;
    if (running) at += 1;
    const snap = { ...shown, t: now, clock: Date.now() / 1000, events: [], recorder: { state: { recording: "recording", saving: "saving" }[session.phase] ?? "ready", missing: {} } };
    if (still) snap.streams = Object.fromEntries(Object.entries(full).map(([b, one]) => [b, { ...one, level: 0 }]));
    const steps = [3, 2, 1, 0].map((k) => Math.round((now - 0.1 - k * 0.05) * 100) / 100);
    const { feed } = shown;
    const four = (rows) => (still ? steps.map(() => rows.at(-1)) : [...rows, ...steps].slice(0, rows.length).slice(-4));
    snap.feed = {
      t: steps.slice(-Math.min(feed.t.length, 4)),
      ...Object.fromEntries(["q", "lag", "tau", "grip"].map((k) => [k, four(feed[k]).slice(-Math.min(feed.t.length, 4))])),
      pose: Object.fromEntries(Object.entries(feed.pose).map(([b, rows]) => [b, four(rows).slice(-Math.min(feed.t.length, 4))])),
      off: feed.off,
    };
    if (!still) snap.events = shown.events.map((e) => ({ ...e, t: now + e.t - shown.t }));
    snap.drives = thorDrives();
    if (snap.drives?.length !== 2) {
      snap.arms = null; // as monitor.py: nobody reads their motors
      for (const k of ["q", "lag", "tau", "grip"]) snap.feed[k] = snap.feed[k].map((row) => row.map(() => null));
      snap.feed.off = { left: null, right: null };
    }
    if (!snap.drives) snap.streams = { ...snap.streams, state: { level: 2, hz: 0, why: "silent" }, cmd: { level: 2, hz: 0, why: "silent" } };
    asSent(snap);
    if (lost().length) {
      snap.streams = { ...snap.streams, ...Object.fromEntries(lost().map((b) => [b, { level: 2, hz: 0, why: "silent" }])) };
      snap.feed.pose = Object.fromEntries(Object.entries(snap.feed.pose).map(([b, rows]) => [b, rows.map(() => null)]));
      snap.feed.off = { left: null, right: null };
      snap.alerts = missing().map((what) => ({ level: "warning", code: "stream", what, why: "silent" }));
    } else if (!snap.drives) snap.alerts = ["state", "cmd"].map((what) => ({ level: "critical", code: "stream", what, why: "silent" }));
    else if (!running) snap.alerts = snap.alerts.filter((a) => a.level === "info");
    else snap.alerts = snap.alerts.filter((a) => a.code !== "stream" || !ignored.has(a.what));
    return snap;
  };

  const state = () => {
    session.seconds = now - since;
    session.left = session.phase === "reset" ? (session.paused ? left : Math.max(session.settings.reset_s - (now - since), 0)) : null;
    return structuredClone({
      programs, session, calibration: cal, drive: { ...base, drives: thorDrives() }, bodies: rigid, trials: list, far: null, ignored: without[task],
      task, tasks: Object.keys(without).filter(Boolean),
      cameras: seen(), places: programs.cameras.state === "running" ? setting : null,
      terminal: {
        robot: ROBOT,
        robot_base: `${ROBOT} --base-only`,
        arms: "uv run scripts/real_vr.py --remote-hardware",
        cameras: CAMERA_START,
      },
    });
  };

  const tick = () => {
    now = Math.round((now + PERIOD) * 100) / 100;
    if (session.phase === "saving" && now - since > 0.7) save();
    else if (session.phase === "recording" && now - since >= session.settings.trial_s) stop();
    else if (session.phase === "reset" && !session.paused && now - since >= session.settings.reset_s) start();
    if (session.phase === "recording" && at === 0) to("recording");
    stepCal();
    stepBase();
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
    async keys({ keys, speed }) {
      Object.assign(base, { keys, speed });
      baseHeard = now;
      return { beat: now };
    },
    output: async (name) => ["（試用版，這是示意的輸出）", ...(outputs[name] ?? [])],
    review: async (name) => kept.get(name),
    async show(name, figure) {
      const el = figure.querySelector("canvas");
      el.hidden = false;
      const place = setting.places[name] ?? { port: name.slice(6), rotate: 0 };
      if (VIEWS[place.port]) sketch(el, place.port, place.rotate);
    },
    drawPictures,
  };

  // Not a camera: the 3D scene, as the cameras would see it.
  function drawPictures() {
    for (const figure of $("pictures").children) {
      const place = setting.places[figure.dataset.camera];
      const on = app.review ? shared[figure.dataset.camera] : showsPictures() && app.console.cameras?.[figure.dataset.camera]?.state === "ok";
      figure.classList.add("drawn");
      figure.querySelector("canvas").hidden = !on;
      if (!on) continue;
      sketch(figure.querySelector("canvas"), app.review ? shared[figure.dataset.camera][0] : place.port, app.review ? null : place.rotate);
      figure.querySelector("p").textContent = "";
    }
  }
  // As a camera that is mounted as in ``shared`` sends it, and turned by ``rotate``.
  function sketch(el, port, rotate) {
    const view = VIEWS[port];
    const { out, hands } = solids(S.run, S.run.at(S.t, S.run.feed.t));
    const [g, W, H] = canvas(el);
    g.fillStyle = color("grid");
    g.fillRect(0, 0, W, H);
    const hand = hands[view.split("_")[0]];
    const turn = rotate == null ? 0 : rotate - shared[view][1];
    g.save();
    g.translate(W / 2, H / 2);
    g.rotate((turn * Math.PI) / 180);
    if (turn % 180) g.scale(H / W, H / W);
    g.translate(-W / 2, -H / 2);
    if (view === "head") render(g, W, H, out, { eye: [120, 0, 1120], target: [350, -40, 700], zoom: 1.3 });
    else if (hand)
      render(g, W, H, out, { eye: pose.at(hand, [0, 75, -150]), target: pose.at(hand, [0, 0, 30]), zoom: 1.0 }, V.mul(hand.y, 1));
    g.restore();
    g.fillStyle = color("soft");
    g.textAlign = "left";
    g.fillText("示意畫面", 8, 17);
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
