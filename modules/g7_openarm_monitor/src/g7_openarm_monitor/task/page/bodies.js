// Which rigid bodies the OptiTrack driver sends: ticked here, or typed. The list is kept in
// the driver's own file, and the driver is started again to read it (bodies.py).

const NAME = /^[A-Za-z_][A-Za-z0-9_ ]*$/;
const NAME_RULE = "名稱只能用英文字母、數字和底線，而且不能用數字開頭";
const chosen = { open: false, names: new Set(), typed: [] };

const driverIs = () => app.console.programs.mocap.state;
const sameNames = (names, others) => names.size === others.length && others.every((name) => names.has(name));

function openChoice(open) {
  chosen.open = open;
  $("body-choice").parentElement.scrollTop = 0;
  if (open) {
    const { listed: now, fixed } = app.console.bodies;
    chosen.names = new Set([...now, ...fixed]);
    chosen.typed = [];
    act({ action: "bodies", what: "look" });
  }
  redraw();
}

function addTyped() {
  const field = $("body-name");
  const name = field.value.trim();
  if (!name) return;
  if (!NAME.test(name)) return say(`${NAME_RULE}。不合的話請先在 Motive 改名`);
  if (!chosen.typed.includes(name)) chosen.typed.push(name);
  chosen.names.add(name);
  field.value = "";
  say("");
  redraw();
}

async function saveChoice() {
  if (await act({ action: "bodies", what: "set", names: [...chosen.names] })) openChoice(false);
}

// ------------------------------------------------------------------ the words

// A driver that ran already when the console started, or that would not end.
function otherDriver(other) {
  if (!other) return [];
  const { state, users } = other;
  const it = `在別處執行的 OptiTrack 驅動${other.since ? `（${startedAt(other.since)} 開的）` : ""}`;
  if (state === "ending") return [[`正在關掉${it}，等幾秒`, "info"]];
  if (state === "ended") return [[`操作台啟動時關掉了${it}。要用 mocap 時，在「程式」按 OptiTrack 的啟動。`, "info"]];
  if (state === "kept" && users.length) return [[`${users.join("、")}正在用${it}，所以沒有自動關掉。確定不用了，可以在「程式」停止它。`, "info"]];
  if (state === "failed") return [[other.why, "warning"]];
  return [];
}

function startedAt(seconds) {
  const at = new Date(seconds * 1000);
  const day = at.toDateString() === new Date().toDateString() ? {} : { month: "numeric", day: "numeric" };
  return at.toLocaleString("zh-TW", { ...day, hour12: false, hour: "2-digit", minute: "2-digit" });
}

// What still has to happen before the driver sends what is listed: [text, level, button].
function driverNote(b) {
  const lines = otherDriver(app.console.programs.mocap.other);
  if (b.problem) lines.push([b.problem, "warning"]);
  if (b.busy) lines.push(["程式正在重啟，等幾秒", "info"]);
  else if (b.behind && driverIs() === "outside")
    lines.push(["設定已經改好，但 OptiTrack 驅動開在別的終端機，還在用舊的設定。可以由這一頁接手，或到那個終端機按 Ctrl+C，再按「程式」裡 OptiTrack 的啟動。", "warning", "結束那邊的，從這一頁重開"]);
  else if (b.behind) lines.push(["設定改過了，驅動重啟後才會用新的。", "warning", "重啟驅動"]);
  else if (b.unknown.length)
    lines.push([`Motive 裡找不到${names(b.unknown)}，所以驅動沒有送出。名稱要和 Motive 完全相同，大小寫也要。在 Motive 改好後要重啟驅動。`, "warning", "重啟驅動"]);
  return lines;
}

function rowNote(name, b) {
  if (b.refused[name]) return `${NAME_RULE}，請先在 Motive 改名`;
  if (b.fixed.includes(name)) return "底座或夾爪，固定要有";
  if (b.motive && !b.motive.includes(name)) return "Motive 裡沒有這個名稱";
  return "";
}

function changeNote(b) {
  const added = [...chosen.names].filter((name) => !b.listed.includes(name));
  const gone = b.listed.filter((name) => !chosen.names.has(name));
  const what = [added.length && `加入 ${added.join("、")}`, gone.length && `移除 ${gone.join("、")}`].filter(Boolean).join("，");
  if (!what) return "";
  const then = { running: "驅動會重啟，中間幾秒沒有 mocap", outside: "驅動開在別的終端機，套用後再從這一頁重開它" };
  return `${what}。${then[driverIs()] ?? "驅動沒有開，下次啟動時生效"}。`;
}

// ---------------------------------------------------------------------- draw

function drawChoice() {
  const b = app.console?.bodies;
  const free = b && !app.review && mayAct();
  const why = !b?.listed
    ? "找不到 OptiTrack 驅動的設定檔，請檢查 console.toml 的 [mocap]"
    : app.console.session.phase !== "idle"
      ? "停止收資料後才能改"
      : calibrating()
        ? "校正完才能改"
        : b.busy
          ? "程式正在重啟"
          : "";
  if (!free || why) chosen.open = false;
  const button = $("choose-bodies");
  button.hidden = !b || Boolean(app.review) || chosen.open;
  button.disabled = !free || Boolean(why);
  button.title = why || "選擇 OptiTrack 驅動要送出哪些剛體";
  $("body-view").hidden = chosen.open;
  $("body-choice").hidden = !chosen.open;

  const lines = b && !app.review && !chosen.open ? driverNote(b) : [];
  const asks = lines.at(-1)?.[2];
  $("driver-note").hidden = !lines.length;
  put($("driver-words"), lines.map(([text, level]) => `<p>${ICONS[level]}<span>${esc(text)}</span></p>`).join(""));
  const again = $("driver-again");
  again.hidden = !asks;
  if (asks && !again.classList.contains("asking")) put(again, asks);
  again.disabled = !free || app.console.session.phase !== "idle";
  if (chosen.open) drawNames(b);
}

function drawNames(b) {
  // What can be changed comes first.
  const last = (name) => (b.fixed.includes(name) ? 2 : b.refused[name] ? 1 : 0);
  const all = [...new Set([...chosen.typed, ...b.listed, ...(b.motive ?? []), ...b.fixed])].sort((x, y) => last(x) - last(y));
  put(
    $("body-names"),
    all
      .map((name) => {
        const note = rowNote(name, b);
        const stuck = b.fixed.includes(name) || (b.refused[name] && !chosen.names.has(name));
        return `<li><label${stuck ? ' class="stuck"' : ""}><input type="checkbox" value="${esc(name)}"${stuck ? " disabled" : ""} />
          <span>${esc(name)}${note ? `<small>${note}</small>` : ""}</span></label></li>`;
      })
      .join(""),
  );
  for (const box of $("body-names").querySelectorAll("input")) box.checked = chosen.names.has(box.value);
  put(
    $("motive-note"),
    b.looking
      ? "正在讀 Motive 的剛體名單"
      : b.motive
        ? `Motive 裡有 ${b.motive.length} 個剛體。在 Motive 新增後按重新讀取。`
        : `讀不到 Motive 的名單${b.why ? `：${esc(b.why)}` : ""}。可以直接輸入名稱，要和 Motive 完全相同。`,
  );
  $("motive-again").disabled = b.looking;
  $("choice-note").textContent = changeNote(b);
  put($("body-save"), driverIs() === "running" ? "套用並重啟驅動" : "套用");
  $("body-save").disabled = !mayAct() || sameNames(chosen.names, b.listed);
}

function setupChoice() {
  $("choose-bodies").addEventListener("click", () => openChoice(true));
  $("body-cancel").addEventListener("click", () => openChoice(false));
  $("body-save").addEventListener("click", saveChoice);
  $("motive-again").addEventListener("click", () => act({ action: "bodies", what: "look" }));
  $("body-add").addEventListener("submit", (e) => {
    e.preventDefault();
    addTyped();
  });
  $("body-names").addEventListener("change", ({ target }) => {
    if (target.checked) chosen.names.add(target.value);
    else chosen.names.delete(target.value);
    redraw();
  });
  $("driver-again").addEventListener("click", ({ currentTarget }) => {
    if (sure(currentTarget)) act({ action: "bodies", what: "restart" });
  });
}
