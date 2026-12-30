// Which camera is where: told from their pictures, and kept by the camera program on the
// computer that they are plugged into (cameras.py, cameras.local.yaml).

const NOWHERE = "";
const COMPRESSIONS = { 21: "細節最多，檔案最大", 24: "細節多", 27: "一般", 30: "檔案小，細紋會糊" };
const RENEW_MS = 4000; // the cameras without a place are shown for as long as somebody asks
const placing = { open: false, rows: new Map(), compression: null, touched: false, asked: -Infinity };

const setup = () => app.console?.places;
const keyOf = (camera) => camera.serial || camera.port;

function openPlaces(open) {
  Object.assign(placing, { open, rows: new Map(), compression: null, touched: false, asked: -Infinity });
  if (open) showFound();
  redraw();
}

// While it is open: ask again and again, and fetch the pictures one after the other.
async function showFound() {
  while (placing.open) {
    if (performance.now() - placing.asked > RENEW_MS && !document.hidden) {
      placing.asked = performance.now();
      if (!(await act({ action: "cameras", what: "look" }))) return openPlaces(false);
    }
    for (const li of $("camera-list").children)
      if (li.dataset.picture) await backend.show(li.dataset.picture, li.querySelector("figure"));
    await new Promise((done) => setTimeout(done, 150));
  }
}

// What is plugged in now, and the places whose camera is not there. What was picked here stays.
function followFound(s) {
  const rows = new Map();
  for (const camera of s.plugged) {
    const now = s.places[camera.place];
    rows.set(keyOf(camera), { camera, place: camera.place ?? NOWHERE, rotate: now?.rotate ?? 0, now: now?.rotate ?? 0 });
  }
  for (const [name, place] of Object.entries(s.places))
    if (!s.plugged.some((c) => c.place === name)) rows.set(keyOf(place), { camera: place, place: name, rotate: place.rotate, now: place.rotate, gone: true });
  for (const [key, row] of rows) {
    const before = placing.rows.get(key);
    if (before && placing.touched) Object.assign(row, { place: before.place, rotate: before.rotate });
  }
  placing.rows = rows;
  placing.compression ??= s.compression;
}

// The place that was somebody else's goes to them in exchange: left and right are easily mixed up.
function pickPlace(key, place) {
  const row = placing.rows.get(key);
  for (const other of placing.rows.values()) if (place && other !== row && other.place === place) other.place = fits(other, row.place) ? row.place : NOWHERE;
  row.place = place;
}
const fits = ({ camera }, place) => camera.kind !== "zed2" || place === "head" || place === NOWHERE;

function chosenPlaces(s) {
  const cameras = {};
  for (const name of Object.keys(CAMERAS)) {
    const row = [...placing.rows.values()].find((r) => r.place === name);
    const { kind, port, serial } = row?.camera ?? { kind: s.places[name]?.kind ?? "realsense", port: "", serial: "" };
    // By its serial number it is found in any port.
    cameras[name] = { kind, port: serial ? "" : port, serial, rotate: row?.rotate ?? 0 };
  }
  return { compression: placing.compression, cameras };
}

function placesNote(s) {
  const changes = [];
  let turned = false;
  for (const [name, words] of Object.entries(CAMERAS)) {
    const row = [...placing.rows.values()].find((r) => r.place === name);
    const was = [...placing.rows.values()].find((r) => (r.gone ? s.places[name] && keyOf(s.places[name]) === keyOf(r.camera) : r.camera.place === name));
    if (row !== was) changes.push(row ? `${words}改用${row.camera.port ? `孔 ${row.camera.port}` : ` ${row.camera.serial}`}` : `${words}不用相機`);
    else if (row && row.rotate !== row.now) {
      changes.push(`${words}轉 ${row.rotate} 度`);
      turned = true;
    }
  }
  if (placing.compression !== s.compression) changes.push(`壓縮程度 ${placing.compression}`);
  if (!changes.length) return "";
  return `${changes.join("，")}。${turned ? "之後錄的畫面方向會和之前的不同。" : ""}`;
}
const where = (camera) => [camera.port && `孔 ${camera.port}`, camera.serial].filter(Boolean).join("，");

// ---------------------------------------------------------------------- draw

function drawPlaces() {
  const s = setup();
  const free = Boolean(app.console) && !app.review && mayAct();
  const busy = app.console && app.console.session.phase !== "idle";
  if (placing.open && (!free || busy)) placing.open = false;
  const button = $("choose-cameras");
  button.hidden = !app.console || Boolean(app.review) || placing.open;
  button.disabled = !free || busy;
  button.title = busy ? "停止收資料後才能改" : "選擇哪一台相機在頭部、左腕、右腕";
  $("pictures").hidden = placing.open;
  $("camera-choice").hidden = !placing.open;
  const wrong = !app.review && s?.error;
  $("camera-wrong").hidden = !wrong;
  if (wrong) put($("camera-wrong"), `${ICONS.warning}<span>相機設定沒有改成：${esc(cameraWords(s.error))}</span>`);
  if (!placing.open) return;

  if (s?.plugged) followFound(s);
  const { problem, address } = app.console.far ?? {};
  const pretended = s === null && Object.keys(app.console.cameras ?? {}).length > 0;
  $("camera-note").textContent = s?.plugged
    ? s.plugged.length
      ? `${address ? "Thor " : "這台電腦"}接了 ${s.plugged.length} 台相機。看畫面選位置，之後換 USB 孔不用再改。`
      : `${address ? "Thor " : "這台電腦"}沒有接相機，請檢查 USB 線。`
    : problem
      ? cameraWords(problem)
      : pretended
        ? "現在是測試畫面，不能設定"
        : "正在找接著的相機";
  put($("camera-list"), [...placing.rows].map(([key, row]) => cameraRow(key, row)).join(""));
  for (const li of $("camera-list").children) {
    const row = placing.rows.get(li.dataset.key);
    li.dataset.picture = row.camera.picture ?? "";
    li.querySelector(".place").value = row.place;
    const turn = li.querySelector(".turn");
    turn.value = row.rotate;
    turn.disabled = !row.place;
    li.querySelector("figure").style.setProperty("--turn", `${row.rotate - row.now}deg`);
  }
  const degrees = new Set([...Object.keys(COMPRESSIONS).map(Number), placing.compression ?? 27]);
  put($("compression"), [...degrees].sort((a, b) => a - b).map((n) => `<option value="${n}">${n}${COMPRESSIONS[n] ? `，${COMPRESSIONS[n]}` : ""}</option>`).join(""));
  $("compression").value = placing.compression ?? 27;
  const note = s?.plugged ? placesNote(s) : "";
  $("places-note").textContent = note;
  $("places-save").disabled = !note;
  $("places-reset").hidden = !s?.local;
}

function cameraRow(key, { camera, gone }) {
  const places = Object.entries(CAMERAS).filter(([name]) => camera.kind !== "zed2" || name === "head");
  const slow = camera.usb && !camera.usb.startsWith("3");
  return `<li data-key="${esc(key)}"><figure><img alt="" hidden /><canvas hidden></canvas></figure>
    <div><b>${esc(camera.model ?? (camera.kind === "zed2" ? "ZED 2" : "D435i"))}</b> <small>${esc(where(camera))}</small>
      ${gone ? "<p>沒有接上</p>" : slow ? `<p>只跑 USB ${esc(camera.usb)}，請換 USB 3 的孔和線</p>` : ""}
      <span><select class="place" aria-label="位置"><option value="">不使用</option>${places.map(([name, words]) => `<option value="${name}">${words}</option>`).join("")}</select>
      <select class="turn" aria-label="順時針旋轉">${[0, 90, 180, 270].map((n) => `<option value="${n}">轉 ${n}°</option>`).join("")}</select></span>
    </div></li>`;
}

function setupPlaces() {
  $("choose-cameras").addEventListener("click", () => openPlaces(true));
  $("places-cancel").addEventListener("click", () => openPlaces(false));
  $("camera-list").addEventListener("change", ({ target }) => {
    const { key } = target.closest("li").dataset;
    if (target.matches(".place")) pickPlace(key, target.value);
    else placing.rows.get(key).rotate = Number(target.value);
    placing.touched = true;
    redraw();
  });
  $("compression").addEventListener("change", ({ target }) => {
    placing.compression = Number(target.value);
    redraw();
  });
  $("places-save").addEventListener("click", async () => {
    if (await act({ action: "cameras", what: "set", choice: chosenPlaces(setup()) })) openPlaces(false);
  });
  $("places-reset").addEventListener("click", async ({ currentTarget }) => {
    if (sure(currentTarget) && (await act({ action: "cameras", what: "reset" }))) openPlaces(false);
  });
}
