// The guided calibration: one button, what the arms are doing, and what came out. The order
// of things is calibrate.py's. Where the markers sit and whether a joint's zero is off are two
// answers, with a button each: the first is all that a moved marker needs.

const PLACES = { base: "底座", left: "左", right: "右" };
const calibration = () => app.console?.calibration;
const calibrating = () => !["idle", "review", undefined].includes(calibration()?.phase);

const waitingFor = (list) =>
  names(list.map((name) => ({ arms: "手臂控制" })[name] ?? name));

const HAPPENED = {
  stopped: () => ["停止了，沒有改任何校正", ""],
  accepted: () => ["已改用新的校正。上方「Mocap 與關節角相差」現在就是用它算的", "fine"],
  discarded: () => ["沒有採用，繼續用原本的校正", ""],
  zeros_written: () => ["這台電腦的零點改好了，還差 Thor", "warn"],
  not_ready: (m) => [`等不到${waitingFor(m.missing)}，沒有開始`, "warn"],
  arms_ended: (m) => [`手臂控制結束了：${m.text}`, "warn"],
  too_few: (m) => [`只擷取到 ${m.count} 個姿勢，不夠計算。先看看標記有沒有被遮住`, "warn"],
  no_fit: (m) => [`算不出來：${m.text}`, "warn"],
  error: (m) => [m.text, "warn"],
  silent: () => ["手臂控制沒有回應", "warn"],
  blocked: (m) => [`${joint(m.joint)} 被擋住，手臂已停。清開後按繼續`, "warn"],
  no_home: () => ["回不到初始姿勢，可能有東西擋住。清開後按繼續", "warn"],
  feedback: () => ["手臂的訊號中斷過，手臂已停", "warn"],
  hidden: (m) => [`連續三個姿勢看不到${names(m.bodies)}。處理好再按繼續`, "warn"],
  unsteady: () => ["連續三個姿勢停不穩。看看標記有沒有鬆，再按繼續", "warn"],
};
const note = ([text, level]) =>
  `<p${level ? ` class="${level}"` : ""}>${{ warn: ICONS.warning, fine: ICONS.done }[level] ?? ""}<span>${esc(text)}</span></p>`;

const POSE_S = 8.5; // a move and a capture
const minutes = (seconds) => (seconds < 50 ? "不到 1 分鐘" : `約 ${Math.max(Math.round(seconds / 60), 1)} 分鐘`);
const mm = (value) => `${num(value, 1)}\u00a0mm`;
const both = (values) => ` ${Object.entries(values).map(([arm, v]) => `${PLACES[arm]} ${mm(v)}`).join("、")}`;

const BEFORE = `<ul>
  <li>桌面和手臂周圍清空，兩手不要夾東西。姿勢清單沒有考慮桌子。</li>
  <li>先看右邊的表，三個標記都要追蹤得到。標記之間的距離變了的話，先在 Motive 用同樣的名稱重建剛體。</li>
  <li>只有標記動過時，關節零點和 Thor 都不用改。</li></ul>`;

function skippedText(list) {
  const why = (one) => (one.code === "hidden" ? `看不到${names(one.bodies)}` : "停不穩");
  return list.length ? `跳過 ${list.length} 個：${list.map((s) => `第 ${s.pose} 個${why(s)}`).join("、")}` : "";
}

function resultTable({ arms, moved }) {
  const sides = ["base", "left", "right"].filter((side) => side === "base" || arms[side]);
  const row = (name, title, cell) => `<tr><th scope="row" title="${title}">${name}</th>${sides.map((s) => `<td>${cell(s)}</td>`).join("")}</tr>`;
  const cell = (one) => (one ? `${mm(one[0])}<small>${num(one[1], 1)}°</small>` : "");
  return `<table><tr><th></th>${sides.map((s) => `<th scope="col">${PLACES[s]}</th>`).join("")}</tr>
    ${row("誤差", "輪流留下一個姿勢不算，再看 OptiTrack 和關節角差多少", (s) => cell(arms[s] && [arms[s].mm, arms[s].deg]))}
    ${moved ? row("標記移動", "和原本的校正相比", (s) => cell(moved[s])) : ""}</table>`;
}

const VERDICTS = {
  none: ["姿勢太少，看不出關節零點有沒有偏", ""],
  fine: ["關節零點沒有明顯偏移，不用改", "fine"],
  unsure: ["關節零點可能有偏，但還分不出是哪一個關節，先不要改", "warn"],
};
const signed = (degrees) => `${degrees > 0 ? "+" : ""}${num(degrees, 2)}°`;

// Why the buttons are what they are, and what is worth a second look.
function resultText({ result, skipped, good_mm }) {
  const { zeros } = result;
  const off = zeros?.verdict === "off";
  const out = [];
  if (off)
    out.push(
      `<p>改好後，誤差估計從${both(zeros.before)}，降到${both(zeros.after)}。兩台電腦都要改，按下後會給你 Thor 的指令。</p>`,
      `<p class="note">J1 和 J7 的偏移用這個方法看不出來。</p>`,
    );
  else if (!result.good) out.push(note([`誤差超過 ${num(good_mm, 0)}\u00a0mm。看看標記有沒有鬆、剛體有沒有選錯標記，再做一次`, "warn"]));
  if (result.base_moved_mm > 3)
    out.push(note([`底座在過程中移動了 ${mm(result.base_moved_mm)}。沒有人推機器人的話，是底座的標記鬆了`, "warn"]));
  if (skipped.length) out.push(note([skippedText(skipped), "warn"]));
  return out.join("");
}

const COPY = `<button type="button" class="copy">複製</button>`;
function copyButtons(box) {
  box.addEventListener("click", async (e) => {
    const button = e.target.closest(".copy");
    if (!button) return;
    const text = button.previousElementSibling.textContent;
    await navigator.clipboard?.writeText(text).catch(() => {});
    backend.copied?.(text);
    button.textContent = "已複製";
    setTimeout(() => (button.textContent = "複製"), 1500);
  });
}
const afterZeros = (command) => `<ol>
  <li>在 Thor 的終端機貼上：<div class="copied"><code>${esc(command)}</code>${COPY}</div></li>
  <li>停掉手臂控制和 Thor 的 <code>real_robot.py</code>，再重新啟動。</li>
  <li>再校正一次。Thor 也改好了的話，會顯示零點沒有偏。</li></ol>`;

// What each button does and says; null hides it. [words, what, what it asks before]
function calibrateButtons(c, poses) {
  if (c.phase === "idle") return [[`開始校正<small>${minutes(poses * POSE_S)}</small>`, "begin", ""]];
  if (c.phase === "paused") return [["繼續", "go", ""], ["停止", "stop"]];
  if (c.phase === "review") {
    const zeros = ["修改關節零點", "zeros", "會改 config.toml，再按一次"];
    if (c.result.zeros?.verdict === "off") return [zeros, ["只採用標記位置", "accept"], ["都不採用", "discard"]];
    return [["採用這次的校正", "accept"], ["不採用", "discard"]];
  }
  if (c.phase === "solving") return [];
  return c.phase === "preparing" ? [["停止", "stop"]] : [["暫停", "pause"], ["停止", "stop"]];
}

function drawCalibrate() {
  const c = calibration();
  const tab = document.querySelector('[data-tab="calibrate"]');
  tab.hidden = !c;
  if (!c) return;
  const box = $("calibrate");
  if (box.dataset.phase !== c.phase) box.scrollTop = 0;
  box.dataset.phase = c.phase;
  const off = c.result?.zeros?.verdict === "off";
  const at = c.pose ? `第 ${c.pose} / ${c.count} 個姿勢` : c.taken ? "回到起點" : "先回初始姿勢";
  const date = (text) => text.slice(5, 16).replace("-", "/").replace("T", " ");
  const TITLES = {
    idle: c.zeros_command ? "接著改 Thor" : c.in_use ? `使用中：${date(c.in_use.created)}` : "還沒有校正過",
    preparing: "準備中",
    moving: at,
    still: at,
    paused: "暫停中",
    solving: "計算中",
    review: off ? "關節零點有偏" : c.result?.good ? "找到標記位置了" : "誤差偏大",
  };
  put($("cal-title"), TITLES[c.phase]);
  const done = c.taken + c.skipped.length;
  $("cal-bar").style.width = `${c.phase === "solving" ? 100 : (100 * done) / Math.max(c.count, 1)}%`;

  const now = c.message ? [note(HAPPENED[c.message.code](c.message))] : [];
  if (c.phase === "idle" && c.in_use && !c.message)
    now.push(note([`誤差${both(c.in_use.arms)}`, ""]));
  if (c.phase === "preparing") now.push(note([c.waiting.length ? `等${waitingFor(c.waiting)}` : "訊號都到了，手臂要動了", ""]));
  if (["moving", "still", "paused"].includes(c.phase)) {
    const left = c.left_s == null ? "" : `，剩${minutes(c.left_s)}`;
    if (c.phase === "still") now.push(note(["等手臂停穩再擷取", ""]));
    now.push(note([`擷取了 ${c.taken} 個${left}`, ""]));
    if (c.skipped.length) now.push(note([skippedText(c.skipped), "warn"]));
  }
  if (c.phase === "review") {
    now.push(resultTable(c.result));
    const { zeros } = c.result;
    now.push(note(off ? [zeros.joints.map((j) => `${joint(j.joint)} ${signed(j.deg)}`.replaceAll(" ", "\u00a0")).join("、"), "warn"] : VERDICTS[zeros?.verdict ?? "none"]));
  }
  put($("cal-now"), now.join(""));

  $("cal-poses").hidden = c.phase !== "idle";
  const choices = c.choices.map((n, i) => `<option value="${n}">${n} 個，${i ? "只找標記位置" : "也檢查關節零點"}</option>`);
  const select = $("cal-poses").querySelector("select");
  put(select, choices.join(""));

  const buttons = calibrateButtons(c, Number(select.value));
  $("cal-second").parentElement.hidden = buttons.length < 2;
  ["cal-main", "cal-second", "cal-third"].forEach((id, i) => {
    const el = $(id);
    const button = buttons[i];
    el.hidden = !button;
    if (!button) return el.classList.remove("asking");
    const [words, what, asks] = button;
    // A button that asks to be pressed again is left alone, unless it means something else now.
    if (el.classList.contains("asking") && el.dataset.what === what) return;
    el.classList.remove("asking");
    el.dataset.what = what;
    if (asks == null) delete el.dataset.sure;
    else el.dataset.sure = asks;
    put(el, words);
    el.disabled = !mayAct() || (what === "begin" && (!c.choices.length || app.console.session.phase !== "idle" || driverBusy()));
  });
  const more = { idle: c.zeros_command ? afterZeros(c.zeros_command) : BEFORE, review: c.result && resultText(c) };
  put($("cal-more"), more[c.phase] ?? "");
}

function pressCalibrate(what) {
  const poses = Number($("cal-poses").querySelector("select").value);
  act({ action: "calibrate", what, ...(what === "begin" ? { poses } : {}) });
}

function setupCalibrate() {
  for (const id of ["cal-main", "cal-second", "cal-third"])
    $(id).addEventListener("click", (e) => sure(e.currentTarget) && pressCalibrate(e.currentTarget.dataset.what));
  copyButtons($("cal-more"));
  // Whoever opens the page in the middle of it sees it.
  if (calibration()?.phase !== "idle" || calibration()?.zeros_command) document.querySelector('[data-tab="calibrate"]').click();
}

// P and Esc as in a session of trials. Going on moves the arms, so that takes the button.
function calibrateKey(key) {
  const what = { p: "pause", escape: "stop" }[key];
  if (!what || !calibrating()) return false;
  const shown = ["cal-main", "cal-second"].some((id) => !$(id).hidden && $(id).dataset.what === what);
  if (shown) pressCalibrate(what);
  return true;
}
