// DELTA Home: the app for the person whose home it is.
//
//   Dashboard        quick actions, recent environments, the scan going on
//   My environments  every place mapped; one of them: its scans, its maps
//                    (3D, grey, photo, floor plan, objects, occupancy,
//                    heights), walking in on the drone's own pictures,
//                    finding an object, comparing two scans
//   New scan         a new environment, or an existing one -- all of it,
//                    rooms, a drawn region, an object, an earlier area
//   Mission          the drone's own view, where it is on the map,
//                    pause / resume / return home / cancel
//   Simulator        the world the drone flies in (sim.html)
//
// The drawing is the viewer's own (gl, splat, mesh, camera, flat, things,
// eyes); this page only decides what is shown.

import { context, multiply } from "./gl.js";
import { Shapes, fetchShape } from "./mesh.js";
import { Splat } from "./splat.js";
import { Camera } from "./camera.js";
import { Flat } from "./flat.js";
import { Eyes, onFloor } from "./eyes.js";
import * as T from "./things.js";

const FLAT = { photo: "4_topdown_photo.png", plan: "5_floor_plan.png", objects: "8_semantic.png",
               occupancy: "6_occupancy.png", height: "7_height.png" };
const CHANGE = { appeared: [46, 170, 90], gone: [224, 72, 72], "changed height": [235, 160, 30] };
const CHANGE_NAME = { appeared: "New", gone: "Removed", "changed height": "Height changed" };
const CHANGE_TITLE = { appeared: "Something new", gone: "Something removed", "changed height": "Height changed" };

// What a person calls each kind of thing the drone finds.
const ONE = { bed: "Bed", sofa: "Sofa", chair: "Chair", table: "Table", television: "TV", refrigerator: "Fridge",
              toilet: "Toilet", bath: "Bath", sink: "Sink", door: "Door" };
const MANY = { bed: "Beds", sofa: "Sofas", chair: "Chairs & stools", table: "Tables & desks", television: "TVs",
               refrigerator: "Fridges", toilet: "Toilets", bath: "Baths & showers", sink: "Sinks", door: "Doors" };
const ALSO = { chair: "stool seat", table: "desk counter island", television: "tv screen monitor",
               refrigerator: "fridge freezer", bath: "bathtub shower tub", sofa: "couch settee", bed: "mattress" };
const TASKS = [["map", "Map the environment", "Every map, as always"],
               ["search", "Search for objects", "Find the ones you pick"],
               ["both", "Map and search", "The maps, and the objects marked"]];

const $ = (s) => document.querySelector(s);
const $$ = (s) => [...document.querySelectorAll(s)];
const canvas3d = $("#scene");
const canvas2d = $("#sheet");
const gl = context(canvas3d);
const shapes = new Shapes(gl);
const splat = new Splat(gl);
const flat = new Flat(canvas2d);
const eyes = new Eyes();
let camera = null;

const state = {
  page: "dash",
  homes: [],
  docks: {},
  home: null,
  scan: null,
  folder: null,
  details: null,
  form: "splat",
  loaded: {},
  splatFor: null,
  area: null,            // a part scan: {loops, room}; only it is shown unless `whole`
  whole: false,
  everyThing: [],
  things: [],
  rooms: [],
  query: "",
  matches: [],
  picked: null,          // {type: "thing" | "room" | "change", item}
  compare: null,         // {data, base, other, showing}
  keepView: false,
  server: true,
  running: null,
  seenJob: null,
  goal: null,            // where the camera is gliding to
  walkAt: null,          // the picture on screen
  seeing: false,         // "What it saw": blue dots where pictures were taken, on every view
  hasViews: false,       // this scan kept its pictures (views.json)
  showPath: localStorage.getItem("delta-path") !== "0",   // the way the drone flew, on every view
  showObjects: false,    // the objects it was asked to find (all of them, if none were asked for)
};

// ---------------------------------------------------------------------------
// Small helpers

const when = (m) => new Date(m.when).toLocaleString([], { month: "short", day: "numeric", hour: "numeric",
                                                         minute: "2-digit" });
const day = (m) => new Date(m.when).toLocaleString([], { month: "short", day: "numeric" });
const roomOf = (m) => (m.scope || "").replace(/^(room|area): /, "");
const isPart = (m) => /^(room|area)/.test(m.scope || "");
const nameOf = (m) => m.name || (isPart(m) ? roomOf(m) : "Whole home");
const newestFirst = (home) => home.maps.slice().sort((a, b) => b.when.localeCompare(a.when));
const rgb = (c, a = 1) => `rgba(${c[0]}, ${c[1]}, ${c[2]}, ${a})`;
const m2 = (x) => `${Number(x).toFixed(Number(x) < 10 ? 1 : 0)} m²`;
const metres = (s) => `${s[0].toFixed(1)} × ${s[1].toFixed(1)} m`;
const escape = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const homeOf = (id) => state.homes.find((h) => h.id === id);
const scanned = () => state.homes.filter((h) => h.maps.length);

async function api(path, body) {
  const asked = await fetch(path, body === undefined ? {} : {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  });
  const got = await asked.json().catch(() => ({}));
  if (asked.status === 401 && state.server) {
    // Signed out (the ticket ran out, or signed out in another window).
    location.href = "login.html";
    throw new Error("sign in again");
  }
  if (!asked.ok || got.error) throw new Error(got.error || asked.statusText);
  return got;
}

// "Are you sure?" in the app's own dialog: the browser's confirm() can be
// switched off in an app window, and then it answers "no" without asking.
function askUser(title, words, yes = "Delete", danger = true) {
  const dialog = $("#askDialog");
  $("#askTitle").textContent = title;
  $("#askWords").textContent = words;
  $("#askYes").textContent = yes;
  $("#askYes").className = danger ? "danger solid" : "primary";
  dialog.returnValue = "";
  dialog.showModal();
  $("#askDialog [value=no]").focus();
  return new Promise((done) => { dialog.onclose = () => done(dialog.returnValue === "yes"); });
}

function loading(words) {
  $("#loading").classList.toggle("hidden", !words);
  if (words) $("#loadingText").textContent = words;
}

function inLoop(loop, [x, y]) {
  let hit = false;
  for (let i = 0, j = loop.length - 1; i < loop.length; j = i++) {
    const [xi, yi] = loop[i];
    const [xj, yj] = loop[j];
    if ((yi > y) !== (yj > y) && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) hit = !hit;
  }
  return hit;
}

const edgeOf = (room) => (room.outline?.length >= 3 ? room.outline : room.corners);
const middleOf = (loop) => loop.reduce((m, q) => [m[0] + q[0] / loop.length, m[1] + q[1] / loop.length], [0, 0]);
const onlyFlown = () => !!state.area && !state.whole;
const inArea = (xy) => state.area.loops.some((loop) => inLoop(loop, xy));
const loopsOf = (m) => m.areas || (m.area ? [m.area] : null);

function roomAt(xy) {
  return state.rooms.find((room) => inLoop(edgeOf(room), xy))?.name || "";
}

// Does the drone start somewhere else now than on this scan's flight? The
// dock moved in the Simulator since, or a scan flown before the drone started
// ON its dock (about 2 m away then). A part of a home is laid into the scan it
// came from, so it needs the same start.
function dockMoved(home, scan) {
  const now = state.docks?.[home.id];
  if (!now || !scan) return false;
  if (!scan.dock?.on_dock) return true;
  if (scan.dock) {
    const turn = Math.abs(Math.atan2(Math.sin(now.heading - scan.dock.heading), Math.cos(now.heading - scan.dock.heading)));
    return Math.hypot(now.xy[0] - scan.dock.xy[0], now.xy[1] - scan.dock.xy[1]) > 0.05 || turn > 0.03;
  }
  return !!now.placed && now.placed > scan.when;
}

// A flat map's pixels and its metres (map.json's bounds and pixel size).
function pixelOf(details, picture, xy) {
  const low = details.bounds[0];
  const pixel = details.pixel ?? 0.0125;
  return [(xy[0] - low[0]) / pixel, picture.height - (xy[1] - low[1]) / pixel];
}

function metresOf(details, picture, [px, py]) {
  const low = details.bounds[0];
  const pixel = details.pixel ?? 0.0125;
  return [low[0] + px * pixel, low[1] + (picture.height - py) * pixel];
}

function traceOn(ink, loop, details, picture) {
  ink.beginPath();
  loop.forEach((corner, i) => {
    const [x, y] = pixelOf(details, picture, corner);
    if (i) ink.lineTo(x, y); else ink.moveTo(x, y);
  });
  ink.closePath();
}

function tag(ink, words, [x, y], scale) {
  ink.font = `600 ${13 / scale}px Inter, Segoe UI, sans-serif`;
  const w = ink.measureText(words).width;
  const pad = 6 / scale;
  ink.fillStyle = "rgba(14, 17, 24, 0.88)";
  ink.beginPath();
  ink.roundRect(x - w / 2 - pad, y - 18 / scale, w + 2 * pad, 22 / scale, 6 / scale);
  ink.fill();
  ink.fillStyle = "#fff";
  ink.textAlign = "center";
  ink.fillText(words, x, y - 2 / scale);
  ink.textAlign = "start";
}

// ---------------------------------------------------------------------------
// Pages and the menu

const PAGES = ["dash", "drone", "envs", "env", "new", "mission", "sim"];
const MENU = { dash: "dash", drone: "drone", envs: "envs", env: "envs", new: "new", mission: "dash", sim: "sim" };

function show(page) {
  state.page = page;
  for (const p of PAGES) $(`#page-${p}`).classList.toggle("hidden", p !== page);
  $$(".nav").forEach((b) => b.classList.toggle("on", b.dataset.page === MENU[page]));
  if (page !== "mission") stopMission();
  if (page === "env") requestAnimationFrame(() => size());
}

async function go(where, extra = {}) {
  if (where === "dash") { renderDash(); show("dash"); }
  else if (where === "drone") { show("drone"); paintDrone(); pollDrone(); }
  else if (where === "envs") { renderEnvs(); show("envs"); }
  else if (where === "env") { show("env"); await openEnv(extra.home, extra.scan); }
  else if (where === "new" || where === "new-fresh" || where === "new-existing") {
    if (scanJob() && state.running?.alive) return openMission();
    if (cantScan()) return noHabitat();
    if (!droneReady()) return needDrone();
    startWizard(where === "new" ? null : where === "new-fresh" ? "fresh" : "existing", extra.home);
    show("new");
  } else if (where === "compare") openCompareFromMenu();
  else if (where === "sim") {
    if (!$("#simFrame").src) $("#simFrame").src = "sim.html";
    show("sim");
  } else if (where === "mission") openMission();
}

$$(".nav").forEach((b) => b.addEventListener("click", () => go(b.dataset.page)));
document.addEventListener("click", (event) => {
  const b = event.target.closest("[data-go]");
  if (b) go(b.dataset.go);
});

// ---------------------------------------------------------------------------
// Environments: the dashboard's and the list's cards

function envCard(home, onPick) {
  const card = document.createElement("button");
  const maps = newestFirst(home);
  const newest = maps[0];
  const going = scanJob()?.house === home.id && state.running?.alive;
  card.className = "envCard";
  card.innerHTML = (newest
    ? `<div class="pic" style="background-image:url('data/${newest.folder}/4_topdown_photo.png')"></div>`
    : '<div class="pic none">Not scanned yet</div>')
    + (going ? '<span class="badge"><span class="pulse"></span>Scanning now</span>' : "")
    + `<div class="words"><b>${escape(home.name)}</b>`
    + (home.about ? `<span class="about">${escape(home.about)}</span>` : "")
    + `<small>${maps.length ? `${maps.length} scan${maps.length > 1 ? "s" : ""} · last ${day(newest)}` : "No scans yet"}</small></div>`;
  card.addEventListener("click", () => (onPick ? onPick(home) : go("env", { home: home.id })));
  return card;
}

function renderDash() {
  const hour = new Date().getHours();
  $("#hello").textContent = hour < 12 ? "Good morning" : hour < 18 ? "Good afternoon" : "Good evening";
  const box = $("#recentEnvs");
  box.innerHTML = "";
  const recent = scanned().sort((a, b) => newestFirst(b)[0].when.localeCompare(newestFirst(a)[0].when)).slice(0, 6);
  recent.forEach((home) => box.appendChild(envCard(home)));
  if (!recent.length) box.innerHTML = '<div class="emptyCard">No environments yet. Start with <b>New scan</b>.</div>';
  $("#dashSub").textContent = `${scanned().length} environment${scanned().length === 1 ? "" : "s"} mapped. `
    + "Your drone maps them and finds things in them.";
}

function renderEnvs() {
  const box = $("#allEnvs");
  box.innerHTML = "";
  scanned().forEach((home) => box.appendChild(envCard(home)));
  if (!scanned().length) box.innerHTML = '<div class="emptyCard">No environments yet.</div>';
}

async function loadHomes() {
  try {
    const got = await api("/api/state");
    state.homes = got.houses.houses;
    state.docks = got.docks || {};
    noteRunning(got);
  } catch {
    // Opened from plain files: looking only, no scanning.
    state.server = false;
    state.homes = (await (await fetch("data/houses.json")).json()).houses;
    $("#droneStatus").textContent = "Viewing only (no server)";
    $("#droneDot").className = "dot off";
  }
}

// ---------------------------------------------------------------------------
// One environment and its scans

async function openEnv(id, scanId) {
  const home = homeOf(id) || scanned()[0] || state.homes[0];
  state.home = home;
  localStorage.setItem("delta-home", home.id);
  closeCompare(false);

  $("#envName").textContent = home.name;
  $("#envAbout").textContent = home.about || "";
  const maps = newestFirst(home);
  $("#scanCount").textContent = maps.length ? String(maps.length) : "";
  $("#empty").classList.toggle("hidden", maps.length > 0);
  $("#compareOpen").disabled = maps.length < 2;
  $("#envRescan").disabled = !state.server;

  if (!maps.length) {
    state.scan = null;
    fillList();
    $("#scanTitle").textContent = home.name;
    $("#scanWhen").textContent = "";
    return;
  }

  await openScan((maps.find((m) => m.id === scanId) || maps[0]).id);
}

function fillList() {
  const list = $("#scanList");
  list.innerHTML = "";

  for (const m of newestFirst(state.home)) {
    const row = document.createElement("div");
    row.className = "scan" + (state.scan?.id === m.id ? " on" : "");
    row.tabIndex = 0;
    row.innerHTML = `<div class="thumb" style="background-image:url('data/${m.folder}/4_topdown_photo.png')"></div>`
      + `<div class="words"><div class="name">${escape(nameOf(m))}</div>`
      + `<div class="meta">${when(m)}<span class="tag">${isPart(m) ? "Part" : "Whole"}</span></div></div>`
      + `<button class="more" title="Rename or remove" aria-label="Rename or remove">`
      + `<svg viewBox="0 0 24 24"><path d="M4 20h4L19 9l-4-4L4 16Z" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round"/></svg></button>`;
    row.addEventListener("click", (event) => {
      if (event.target.closest(".more")) return rename(m);
      if (state.compare) closeCompare(false);
      openScan(m.id);
    });
    row.addEventListener("keydown", (event) => { if (event.key === "Enter") openScan(m.id); });
    row.querySelector(".more").hidden = !state.server;
    list.appendChild(row);
  }
}

async function openScan(id, keep = false) {
  const scan = state.home.maps.find((m) => m.id === id);
  state.scan = scan;
  state.whole = false;
  const loops = loopsOf(scan);
  state.area = loops ? { loops, room: roomOf(scan) } : null;
  // A scan asked to find things opens with them shown.
  if (!keep) state.showObjects = !!scan.looking_for?.length;
  history.replaceState(null, "", `?home=${state.home.id}&scan=${encodeURIComponent(scan.id)}`);
  fillList();

  $("#scanTitle").textContent = nameOf(scan);
  $("#scanWhen").textContent = `${when(scan)} · ${isPart(scan) ? `${roomOf(scan)} only` : "whole home"}`;
  showAreaChip();

  state.keepView = keep;
  await openMap(scan.folder);
  state.keepView = false;
  showLooking();
}

function showAreaChip() {
  $("#areaChip").classList.toggle("hidden", !state.area);
  if (!state.area) return;
  $("#areaText").textContent = state.whole ? "Showing the whole home" : `Only ${state.area.room} was scanned this time`;
  $("#areaToggle").textContent = state.whole ? `Show only ${state.area.room}` : "Show whole home";
}

// What the person asked the drone to look for, and what it found.
function showLooking() {
  setToggles();
  const chip = $("#lookingChip");
  const asked = state.scan?.looking_for || [];
  chip.classList.toggle("hidden", !asked.length);
  if (!asked.length) return;

  chip.innerHTML = "Looked for:" + asked.map((kind) => {
    const n = state.things.filter((t) => t.kind === kind).length;
    return `<button class="${n ? "" : "none"}" data-look="${kind}"><i style="background:${T.css(T.COLOURS[kind] || [255, 255, 255])}"></i>`
      + `${MANY[kind] || kind} <b>${n || "none"}</b></button>`;
  }).join("");
  chip.querySelectorAll("[data-look]").forEach((b) => b.addEventListener("click", () => {
    const words = MANY[b.dataset.look];
    $("#search").value = words;
    search(words, false);
    if (state.form === "splat") showForm("plan");
    flat.paint();
  }));
}

// ---------------------------------------------------------------------------
// One map: its file, its things and rooms, and a view of it

async function openMap(folder) {
  loading("Opening the scan…");
  state.folder = folder;
  state.loaded = {};
  state.splatFor = null;
  state.walkAt = null;
  if (camera?.mode === "walk") camera.circle();

  const details = await (await fetch(`data/${folder}/map.json`)).json();
  state.details = details;
  const [low, high] = details.bounds;
  const span = Math.max(high[0] - low[0], high[1] - low[1]);

  if (!camera) camera = new Camera(canvas3d, details.middle, span);
  else if (!state.keepView) camera.frameOn([details.middle[0], details.middle[1], 1.2], span);

  state.everyThing = [];
  if (details.things?.file) {
    const answer = await fetch(`data/${folder}/${details.things.file}`);
    if (answer.ok) state.everyThing = (await answer.json()).things;
  }

  keepFlown();
  if (!state.keepView) state.picked = null;
  else if (state.picked?.type !== "change") state.picked = null;
  showCard();
  search(state.query, false);
  await offerForms(details, folder);
  await showForm(state.form);
}

// A part scan's map is the part laid into the older map: shown alone unless
// the person asks for the whole home.
function keepFlown() {
  const rooms = (state.details.rooms || []).filter((room) => room.name);
  state.rooms = onlyFlown() ? rooms.filter((room) => inArea(room.middle ?? middleOf(edgeOf(room)))) : rooms;
  const things = onlyFlown() ? state.everyThing.filter((t) => inArea(t.xy)) : state.everyThing;

  // Numbered per kind, in the order they lie, and placed in their room.
  const counts = {};
  state.things = things.slice().sort((a, b) => a.kind.localeCompare(b.kind) || a.xy[0] - b.xy[0]).map((thing) => {
    counts[thing.kind] = (counts[thing.kind] || 0) + 1;
    return Object.assign(thing, { label: `${ONE[thing.kind] || thing.kind} ${counts[thing.kind]}`,
                                  where: roomAt(thing.xy) });
  });
}

function keepFlownBlobs(bytes) {
  if (!onlyFlown()) return bytes;

  const asFloat = new Float32Array(bytes);
  const count = Math.floor(bytes.byteLength / 32);
  const kept = new Uint8Array(bytes.byteLength);
  const from = new Uint8Array(bytes);
  let n = 0;

  for (let i = 0; i < count; i++) {
    if (inArea([asFloat[i * 8], asFloat[i * 8 + 1]])) {
      kept.set(from.subarray(i * 32, i * 32 + 32), n * 32);
      n++;
    }
  }

  return kept.buffer.slice(0, n * 32);
}

async function offerForms(details, folder) {
  const has = new Set(details.flat || []);
  const head = (url) => fetch(url, { method: "HEAD" }).then((a) => a.ok).catch(() => false);
  const [scannedSplat, views] = await Promise.all([head(`data/${folder}.splat`), head(`data/${folder}/views.json`)]);
  const here = { splat: scannedSplat, grey: !!details.counts?.grey };
  state.hasViews = views;
  $("#showSeen").classList.toggle("hidden", !views);
  if (!views) state.seeing = false;
  for (const form of ["photo", "plan", "objects", "occupancy", "height"]) here[form] = has.has(FLAT[form]);

  $$("#views [data-form]").forEach((button) => button.classList.toggle("hidden", !here[button.dataset.form]));
  if (!here[state.form]) state.form = Object.keys(here).find((form) => here[form]) || "photo";
}

async function needSplat() {
  const want = state.folder + (onlyFlown() ? "#part" : "");
  if (state.splatFor === want) return;

  loading("Loading the 3D scan…");
  const answer = await fetch(`data/${state.folder}.splat`);
  if (answer.ok) {
    splat.load(keepFlownBlobs(await answer.arrayBuffer()));
    state.splatFor = want;
    if (!state.keepView) {
      camera.frameOn(splat.middle, splat.span);
      camera.distance *= 1.25;                // the whole scan in view, with room round it
    }
  }
}

const HINTS = {
  flat: "Drag to move · Scroll to zoom",
  seen: "Blue dots: where the drone took a picture · click one to see it · ← → along its flight · ↑ ↓ higher, lower",
  space: "Drag to turn · Right-drag to move · Scroll to zoom",
  walking: "W A S D to walk · Q E to turn · 1 and 0 up and down · drag to look · shift to hurry",
};

function setHint() {
  const walking = !FLAT[state.form] && camera?.mode === "walk";
  $("#hint").textContent = state.seeing ? HINTS.seen : walking ? HINTS.walking : FLAT[state.form] ? HINTS.flat : HINTS.space;
}

// "What it saw" on or off: the pictures load once per scan, the panel shows
// beside whatever view is up.
async function setSeeing(on) {
  state.seeing = on && state.hasViews;
  $("#showSeen").classList.toggle("on", state.seeing);
  $("#walkPanel").classList.toggle("hidden", !state.seeing);
  if (state.seeing) {
    $("#card").classList.add("hidden");
    loading("Loading the drone's pictures…");
    await eyes.load(state.folder);
    loading(null);
  } else {
    state.walkAt = null;
  }
  state.loaded.trail = null;
  state.loaded.standing = null;
  showWalk();
  setHint();
  flat.paint();
}

async function showForm(form) {
  state.form = form;
  $$("#views [data-form]").forEach((b) => b.classList.toggle("on", b.dataset.form === form));

  const flatName = FLAT[form];
  canvas2d.classList.toggle("hidden", !flatName);
  canvas3d.classList.toggle("hidden", !!flatName);
  $("#walk3d").classList.toggle("hidden", !!flatName);
  if (flatName && camera?.mode === "walk") camera.circle();
  $("#walk3d").classList.toggle("on", camera?.mode === "walk");
  $("#walkPanel").classList.toggle("hidden", !state.seeing);
  size();
  setHint();

  if (state.seeing) {
    loading("Loading the drone's pictures…");
    await eyes.load(state.folder);
    showWalk();
  }

  if (flatName) {
    loading("Loading…");
    await flat.show(`data/${state.folder}/${flatName}`).catch(() => {});
    if (state.picked) focusOn(state.picked);
  } else if (form === "splat") {
    await needSplat();
  } else if (state.loaded.grey === undefined) {
    loading("Loading the model…");
    state.loaded.grey = await fetchShape(shapes, `data/${state.folder}/grey.bin`);
  }

  loading(null);
}

// ---------------------------------------------------------------------------
// Drawing

function size() {
  let changed = false;

  for (const canvas of [canvas3d, canvas2d]) {
    const ratio = Math.min(devicePixelRatio || 1, 2);
    const wide = Math.round(canvas.clientWidth * ratio);
    const tall = Math.round(canvas.clientHeight * ratio);
    if (wide && tall && (canvas.width !== wide || canvas.height !== tall)) {
      canvas.width = wide;
      canvas.height = tall;
      changed = true;
    }
  }

  if (changed) flat.fit();
  else flat.paint();
}

function shownThings() {
  if (state.picked?.type === "thing") return [state.picked.item];
  if (state.query) return state.matches.filter((r) => r.type === "thing").map((r) => r.item);
  if (state.showObjects) {
    const asked = state.scan?.looking_for || [];
    return asked.length ? state.things.filter((t) => asked.includes(t.kind)) : state.things;
  }
  return [];
}

// The way the drone flew (map.json's path, in the map's own metres) as
// points a little above the floor, and its dock: for the 3D views.
function pathShape(path, dock) {
  const places = [];
  const tints = [];
  for (let i = 1; i < path.length; i++) {
    const [a, b] = [path[i - 1], path[i]];
    const steps = Math.max(1, Math.round(Math.hypot(b[0] - a[0], b[1] - a[1]) / 0.04));
    for (let k = 0; k < steps; k++) {
      places.push(a[0] + ((b[0] - a[0]) * k) / steps, a[1] + ((b[1] - a[1]) * k) / steps, 0.3);
      tints.push(255, 196, 92);
    }
  }
  if (dock?.xy) {
    for (let r = 0; r <= 0.22; r += 0.04) {
      for (let a = 0; a < Math.PI * 2; a += 0.25) {
        places.push(dock.xy[0] + Math.cos(a) * r, dock.xy[1] + Math.sin(a) * r, 0.05);
        tints.push(46, 170, 90);
      }
    }
  }
  const n = places.length / 3;
  const bytes = new ArrayBuffer(n * 15);
  new Float32Array(bytes, 0, n * 3).set(places);
  new Uint8Array(bytes, n * 12, n * 3).set(tints);
  return bytes;
}

function drawPathFlat(ink, scale) {
  const path = state.details.path;
  if (!state.showPath || !path?.length) return;
  ink.strokeStyle = "rgba(255, 196, 92, 0.9)";
  ink.lineWidth = 2.5 / scale;
  ink.lineJoin = "round";
  ink.beginPath();
  path.forEach((q, i) => {
    const [x, y] = toPixel(q);
    if (i) ink.lineTo(x, y); else ink.moveTo(x, y);
  });
  ink.stroke();
  const dock = state.details.dock?.xy || path[0];
  const [x, y] = toPixel(dock);
  ink.fillStyle = "#2eaa5a";
  ink.strokeStyle = "#0b0d12";
  ink.lineWidth = 2 / scale;
  ink.beginPath();
  ink.arc(x, y, 8 / scale, 0, Math.PI * 2);
  ink.fill();
  ink.stroke();
  tag(ink, "Dock", [x, y - 12 / scale], scale);
}

function setToggles() {
  $("#showPath").classList.toggle("on", state.showPath);
  $("#showObjects").classList.toggle("on", state.showObjects);
  $("#showObjectsText").textContent = state.scan?.looking_for?.length ? "Objects asked for" : "All objects";
  state.loaded.dots = null;
  flat.paint();
}

$("#showPath").addEventListener("click", () => {
  state.showPath = !state.showPath;
  localStorage.setItem("delta-path", state.showPath ? "1" : "0");
  setToggles();
});
$("#showObjects").addEventListener("click", () => {
  state.showObjects = !state.showObjects;
  if (state.showObjects && state.query) {
    $("#search").value = "";
    search("", false);
  }
  setToggles();
});

function changeLoops() {
  const cmp = state.compare;
  if (!cmp) return [];
  const [[a, b, c], [d, e, f]] = cmp.data.to_base;
  const move = cmp.showing === "base" ? ([x, y]) => [a * x + b * y + c, d * x + e * y + f] : (xy) => xy;

  return cmp.data.changes.filter((p) => p.outline?.length >= 3).map((p) => ({
    patch: p,
    change: p.change,
    height: p.height,
    tint: CHANGE[p.change],
    loop: p.outline.map(move),
    xy: move(p.xy),
    runs: p.runs,
    move,
  }));
}

function frame(now) {
  requestAnimationFrame(frame);

  if (state.page !== "env" || !camera || !canvas3d.clientWidth || FLAT[state.form] || !state.details) return;

  const seconds = Math.min((now - (frame.last || now)) / 1000, 0.1);
  frame.last = now;
  camera.move(seconds);
  glide(seconds);
  draw();
}

// The camera eases to what was picked, rather than jumping there.
function glide(seconds) {
  const goal = state.goal;
  if (!goal) return;

  const k = 1 - Math.exp(-seconds * 7);
  for (let i = 0; i < 3; i++) camera.middle[i] += (goal.middle[i] - camera.middle[i]) * k;
  camera.distance += (goal.distance - camera.distance) * k;

  if (Math.abs(goal.distance - camera.distance) < 0.02
      && Math.hypot(goal.middle[0] - camera.middle[0], goal.middle[1] - camera.middle[1]) < 0.01) state.goal = null;
}

for (const event of ["pointerdown", "wheel"]) canvas3d.addEventListener(event, () => { state.goal = null; });

function draw() {
  const width = canvas3d.width;
  const height = canvas3d.height;

  gl.viewport(0, 0, width, height);
  gl.clearColor(0.043, 0.051, 0.07, 1);
  gl.enable(gl.DEPTH_TEST);
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

  const view = camera.view();
  const proj = camera.projection(width, height);
  const viewProj = multiply(proj, view);
  const cut = (state.details.ceiling ?? 2.6) - 0.15;      // the roof off, always
  const lens = camera.focal(width, height)[0];

  if (state.form === "splat") {
    if (state.splatFor) splat.draw(view, proj, new Float32Array([width, height]), camera.focal(width, height), cut,
                                   camera.eye(), 0);
  } else if (state.loaded.grey) {
    shapes.draw(state.loaded.grey, viewProj, { grey: 1, cut });
  }

  if (state.showPath && state.details.path?.length) {
    if (!state.loaded.path) state.loaded.path = shapes.load(pathShape(state.details.path, state.details.dock));
    shapes.draw(state.loaded.path, viewProj, { asPoints: true, size: 0.03 * lens, cut: 99 });
  }

  if (state.compare) {
    if (!state.loaded.changes) state.loaded.changes = shapes.load(T.changeShape(changeLoops()));
    shapes.drawGlass(state.loaded.changes, viewProj, { alpha: 0.38, cut: 99 });
  }

  const things = shownThings();
  if (things.length && state.picked?.type !== "thing") {
    if (!state.loaded.dots) state.loaded.dots = shapes.load(T.dotsShape(things));
    shapes.draw(state.loaded.dots, viewProj, { asPoints: true, size: 0.18 * lens, cut: 99 });
  }

  if (state.picked?.type === "thing") {
    if (!state.loaded.picked) state.loaded.picked = shapes.load(T.thingShape(state.picked.item));
    shapes.draw(state.loaded.picked, viewProj, { asPoints: true, size: 0.05 * lens, cut: 99 });
  }

  if (state.picked?.type === "room") {
    if (!state.loaded.picked) state.loaded.picked = shapes.load(T.roomShape(edgeOf(state.picked.item)));
    shapes.draw(state.loaded.picked, viewProj, { asPoints: true, size: 0.06 * lens, cut: 99 });
  }

  // What it saw: a blue dot wherever a picture was taken, the one on screen big and yellow.
  if (state.seeing && eyes.count && eyes.map === state.folder) {
    if (!state.loaded.trail) state.loaded.trail = shapes.load(eyes.trail());
    shapes.draw(state.loaded.trail, viewProj, { asPoints: true, size: 0.07 * lens, cut: 99 });
    if (state.walkAt != null) {
      if (!state.loaded.standing) state.loaded.standing = shapes.load(eyes.trail([255, 196, 92], state.walkAt));
      shapes.draw(state.loaded.standing, viewProj, { asPoints: true, size: 0.4 * lens, cut: 99 });
    }
  }
}

const toPixel = (xy) => pixelOf(state.details, flat.picture, xy);
const toMetres = (p) => metresOf(state.details, flat.picture, p);
const trace = (ink, loop) => traceOn(ink, loop, state.details, flat.picture);

flat.overlay = (ink, view) => {
  if (!state.details?.bounds || !flat.picture) return;
  const scale = view.scale;

  if (onlyFlown()) {
    ink.beginPath();
    ink.rect(0, 0, flat.picture.width, flat.picture.height);
    for (const loop of state.area.loops) {
      loop.forEach((corner, i) => {
        const [x, y] = toPixel(corner);
        if (i) ink.lineTo(x, y); else ink.moveTo(x, y);
      });
      ink.closePath();
    }
    ink.fillStyle = "rgba(11, 13, 18, 0.92)";
    ink.fill("evenodd");
  }

  drawPathFlat(ink, scale);

  for (const p of changeLoops()) {
    const on = state.picked?.type === "change" && state.picked.item === p.patch;
    trace(ink, p.loop);
    ink.fillStyle = rgb(p.tint, on ? 0.6 : 0.45);
    ink.fill();
    ink.strokeStyle = rgb(p.tint);
    ink.lineWidth = (on ? 5 : 2.5) / scale;
    ink.stroke();
  }

  for (const thing of shownThings()) {
    trace(ink, thing.corners);
    ink.strokeStyle = T.css(T.COLOURS[thing.kind] || [255, 255, 255]);
    ink.lineWidth = (state.picked?.item === thing ? 4 : 2.5) / scale;
    ink.stroke();
  }

  if (state.picked?.type === "room") {
    const edge = edgeOf(state.picked.item);
    trace(ink, edge);
    ink.fillStyle = "rgba(91, 140, 255, 0.12)";
    ink.fill();
    ink.strokeStyle = "#5b8cff";
    ink.lineWidth = 3 / scale;
    ink.stroke();
  }

  if (state.picked?.type === "thing") {
    const [x, y] = toPixel(state.picked.item.corners.reduce((best, q) => (q[1] > best[1] ? q : best)));
    tag(ink, state.picked.item.label, [x, y - 4 / scale], scale);
  } else if (state.picked?.type === "room") {
    tag(ink, state.picked.item.name, toPixel(middleOf(edgeOf(state.picked.item))), scale);
  }

  if (state.seeing) drawWalk(ink, scale);
};

// ---------------------------------------------------------------------------
// Walk in: what the drone saw, from where it stood

function drawWalk(ink, scale) {
  if (!eyes.count || eyes.map !== state.folder) return;
  ink.fillStyle = "rgba(86, 182, 255, 0.8)";
  const r = 3 / scale;
  for (let i = 0; i < eyes.count; i++) {
    const [x, y] = toPixel([eyes.eye[i * 3], eyes.eye[i * 3 + 1]]);
    ink.beginPath();
    ink.arc(x, y, r, 0, Math.PI * 2);
    ink.fill();
  }

  const at = state.walkAt;
  if (at == null) return;
  const [x, y] = toPixel([eyes.eye[at * 3], eyes.eye[at * 3 + 1]]);
  const way = Math.atan2(eyes.look[at * 3 + 1], eyes.look[at * 3]);
  const reach = 1.6 / (state.details.pixel ?? 0.0125);

  // What the camera took in: a fan the way it looked.
  ink.fillStyle = "rgba(255, 196, 92, 0.28)";
  ink.beginPath();
  ink.moveTo(x, y);
  ink.arc(x, y, reach, -way - 0.5, -way + 0.5);
  ink.closePath();
  ink.fill();
  ink.fillStyle = "#ffc45c";
  ink.beginPath();
  ink.arc(x, y, 7 / scale, 0, Math.PI * 2);
  ink.fill();
  ink.strokeStyle = "#111";
  ink.lineWidth = 2 / scale;
  ink.stroke();
}

function showWalk() {
  const at = state.walkAt;
  const pic = $("#walkPic");
  if (at == null || !eyes.count) {
    pic.removeAttribute("src");
    $("#walkNote").textContent = eyes.count ? `${eyes.count.toLocaleString()} pictures` : "No pictures were kept for this scan.";
    return;
  }
  const shot = eyes.tell(at);
  pic.src = shot.url;
  const where = roomAt([eyes.eye[at * 3], eyes.eye[at * 3 + 1]]);
  $("#walkNote").textContent = `${where ? `${where} · ` : ""}${shot.height.toFixed(1)} m up · picture ${at + 1} of ${eyes.count.toLocaleString()}`;
}

function walkTo(index) {
  if (index == null || index < 0) return;
  state.walkAt = index;
  state.loaded.standing = null;
  $("#walkPanel").classList.remove("hidden");
  showWalk();
  flat.paint();
}

// A click on the flat map: the blue dot under it (within 9 screen pixels), if any.
function flatDot(event) {
  if (!eyes.count) return -1;
  const [px, py] = flat.toPicture(event.clientX, event.clientY);
  const reach = (9 * (canvas2d.width / canvas2d.getBoundingClientRect().width)) / flat.scale;
  let pick = -1;
  let least = reach;
  for (let i = 0; i < eyes.count; i++) {
    const [x, y] = toPixel([eyes.eye[i * 3], eyes.eye[i * 3 + 1]]);
    const off = Math.hypot(x - px, y - py);
    if (off < least) { least = off; pick = i; }
  }
  return pick;
}

// A dot clicked: its picture. Anywhere else: the picture with the best look at that spot.
function seeAt(spot, dot) {
  if (!eyes.count) return;
  if (dot >= 0) return walkTo(dot);
  const shot = eyes.best([spot[0], spot[1], 0.5]);
  if (shot) walkTo(shot.index);
}

// ← → ride the line it flew (up in the air, where there is no line, they
// turn on the spot); ↑ ↓ the pictures above and below; A D look round.
function walkStep(way) {
  const at = state.walkAt;
  if (at == null) return;
  if (way === "left" || way === "right") return walkTo(eyes.spin(at, way === "left" ? "back" : "on"));
  const turning = (way === "on" || way === "back") && eyes.lifted(at);
  walkTo(turning ? eyes.spin(at, way) : eyes.step(at, way));
}

$("#walkBack").addEventListener("click", () => walkStep("back"));
$("#walkOn").addEventListener("click", () => walkStep("on"));
$("#walkLeft").addEventListener("click", () => walkStep("left"));
$("#walkRight").addEventListener("click", () => walkStep("right"));
addEventListener("keydown", (event) => {
  if (state.page !== "env" || !state.seeing || state.walkAt == null || event.target.closest("input, select")) return;
  if (event.metaKey || event.ctrlKey || event.altKey) return;
  const keys = { ArrowLeft: "back", ArrowRight: "on", ArrowUp: "up", ArrowDown: "down" };
  if (camera?.mode !== "walk") Object.assign(keys, { a: "left", d: "right", A: "left", D: "right" });
  const way = keys[event.key];
  if (way) { event.preventDefault(); walkStep(way); }
});

$("#seenShut").addEventListener("click", () => {
  state.walkAt = null;
  state.loaded.standing = null;
  showWalk();
  flat.paint();
});

$("#showSeen").addEventListener("click", () => setSeeing(!state.seeing));

$("#walk3d").addEventListener("click", () => {
  if (!camera || FLAT[state.form]) return;
  state.goal = null;
  if (camera.mode === "walk") camera.circle();
  else camera.stand();
  $("#walk3d").classList.toggle("on", camera.mode === "walk");
  setHint();
});

// ---------------------------------------------------------------------------
// Picking: an object, a room, a change -- the view goes to it, a card says what it is

function pick(type, item) {
  state.picked = item ? { type, item } : null;
  state.loaded.picked = null;
  state.loaded.dots = null;
  showCard();
  if (item) focusOn(state.picked);
  fillChanges();
  flat.paint();
}

function focusOn({ type, item }) {
  let xy;
  let z = 0.6;
  let span;

  if (type === "thing") {
    xy = item.xy;
    z = item.height / 2;
    span = Math.max(item.size[0], item.size[1]) * 3 + 2.5;
  } else if (type === "room") {
    xy = middleOf(edgeOf(item));
    span = item.size ? Math.max(...item.size) * 1.1 : 6;
  } else {
    const p = changeLoops().find((c) => c.patch === item);
    xy = p ? p.xy : item.xy;
    z = item.height / 2;
    span = Math.max(item.size[0], item.size[1]) * 2.5 + 3;
  }

  if (FLAT[state.form]) {
    if (!flat.picture) return;
    const pixel = state.details.pixel ?? 0.0125;
    const [px, py] = toPixel(xy);
    flat.scale = Math.max(0.05, Math.min(40, Math.min(canvas2d.width, canvas2d.height) / (span * 1.2 / pixel)));
    flat.at = [canvas2d.width / 2 - px * flat.scale, canvas2d.height / 2 - py * flat.scale];
    flat.paint();
  } else if (camera) {
    state.goal = { middle: [xy[0], xy[1], Math.min(z, 1.4)], distance: Math.max(span * 1.1, 3) };
  }
}

function showCard() {
  const p = state.picked;
  $("#card").classList.toggle("hidden", !p || state.seeing);
  if (!p) return;

  const row = (k, v) => (v ? `<dt>${k}</dt><dd>${escape(v)}</dd>` : "");
  let head;
  let title;
  let facts;

  if (p.type === "thing") {
    const t = p.item;
    head = `<i style="background:${T.css(T.COLOURS[t.kind] || [255, 255, 255])}"></i>${escape(ONE[t.kind] || t.kind)}`;
    title = t.label;
    facts = row("Room", t.where) + row("Size", metres(t.size)) + row("Height", `${t.height.toFixed(2)} m`);
  } else if (p.type === "room") {
    const r = p.item;
    const inside = state.things.filter((t) => inLoop(edgeOf(r), t.xy)).length;
    head = `<i style="background:#5b8cff"></i>Room`;
    title = r.name;
    facts = row("Floor", m2(r.area)) + row("Size", r.size ? metres(r.size) : "")
      + row("Objects found", String(inside));
  } else {
    const c = p.item;
    const at = changeLoops().find((x) => x.patch === c);
    head = `<i style="background:${rgb(CHANGE[c.change])}"></i>${CHANGE_NAME[c.change]}`;
    title = CHANGE_TITLE[c.change];
    facts = row("Room", at ? roomAt(at.xy) : "") + row("Size", metres(c.size)) + row("Area", m2(c.area))
      + row("Height", `${Number(c.height).toFixed(2)} m`);
  }

  $("#cardBody").innerHTML = `<div class="cardKind">${head}</div><h2>${escape(title)}</h2><dl class="facts">${facts}</dl>`;
}

$("#cardClose").addEventListener("click", () => pick(null, null));

// ---------------------------------------------------------------------------
// Search: objects and rooms. Typing lights up what matches in the view.

function search(query, open = true) {
  state.query = query.trim().toLowerCase();
  const q = state.query;
  const box = $("#results");
  state.loaded.dots = null;

  const things = state.things.filter((t) => !q || [t.label, ONE[t.kind], MANY[t.kind], t.kind, ALSO[t.kind] || "",
    ...(t.words || []), t.where].join(" ").toLowerCase().includes(q));
  const rooms = state.rooms.filter((r) => !q || r.name.toLowerCase().includes(q));
  state.matches = q ? [...rooms.map((item) => ({ type: "room", item })), ...things.map((item) => ({ type: "thing", item }))] : [];
  flat.paint();

  if (!open) return;
  box.classList.remove("hidden");

  let html = "";

  if (!q) {
    const kinds = T.KINDS.map((k) => [k, state.things.filter((t) => t.kind === k).length]).filter(([, n]) => n);
    html += `<h3>Objects</h3><div class="kinds">${kinds.map(([k, n]) =>
      `<button class="kind" data-kind="${k}"><i style="background:${T.css(T.COLOURS[k])}"></i>${MANY[k]} <b>${n}</b></button>`).join("")
      || '<div class="none">No objects found in this scan.</div>'}</div>`;
    html += `<h3>Rooms</h3>${rooms.map((r, i) => resultRow("room", i, "#5b8cff", r.name, m2(r.area))).join("")
      || '<div class="none">No rooms in this scan.</div>'}`;
  } else {
    if (rooms.length) html += `<h3>Rooms</h3>${rooms.map((r, i) => resultRow("room", i, "#5b8cff", r.name, m2(r.area))).join("")}`;
    if (things.length) {
      html += `<h3>Objects · ${things.length}</h3>${things.map((t, i) => resultRow("thing", i,
        T.css(T.COLOURS[t.kind] || [255, 255, 255]), t.label, [t.where, metres(t.size)].filter(Boolean).join(" · "))).join("")}`;
    }
    if (!html) html = `<div class="none">Nothing called “${escape(query.trim())}” in this scan.</div>`;
  }

  box.innerHTML = html;
  box.querySelectorAll("[data-kind]").forEach((b) => b.addEventListener("click", () => {
    $("#search").value = MANY[b.dataset.kind];
    search(MANY[b.dataset.kind]);
    $("#search").focus();
  }));
  box.querySelectorAll("[data-pick]").forEach((b) => b.addEventListener("click", () => {
    const [type, n] = b.dataset.pick.split(":");
    if (state.seeing) setSeeing(false);
    pick(type, (type === "room" ? rooms : things)[Number(n)]);
    box.classList.add("hidden");
  }));
}

function resultRow(type, n, colour, words, small) {
  return `<button class="result" data-pick="${type}:${n}"><i style="background:${colour}"></i>`
    + `<span>${escape(words)}</span><small>${escape(small || "")}</small></button>`;
}

$("#search").addEventListener("input", (event) => search(event.target.value));
$("#search").addEventListener("focus", (event) => search(event.target.value));
$("#search").addEventListener("keydown", (event) => {
  if (event.key === "Escape") {
    $("#results").classList.add("hidden");
    event.target.blur();
  }
  if (event.key === "Enter") $("#results [data-pick]")?.click();
});
document.addEventListener("pointerdown", (event) => {
  if (!event.target.closest(".search")) $("#results").classList.add("hidden");
});

// ---------------------------------------------------------------------------
// Clicks on the view

let pressed = null;

for (const canvas of [canvas3d, canvas2d]) {
  canvas.addEventListener("pointerdown", (event) => { pressed = [event.clientX, event.clientY]; });
  canvas.addEventListener("pointerup", (event) => {
    if (!pressed || Math.hypot(event.clientX - pressed[0], event.clientY - pressed[1]) > 5) return;
    pressed = null;
    clicked(event, canvas === canvas2d);
  });
}

function clicked(event, isFlat) {
  if (!state.details) return;

  if (isFlat) {
    if (!flat.picture) return;
    const spot = toMetres(flat.toPicture(event.clientX, event.clientY));
    if (state.seeing) return seeAt(spot, flatDot(event));
    const thing = shownThings().find((t) => inLoop(t.corners, spot));
    if (thing) return pick("thing", thing);
    const change = changeLoops().find((c) => inLoop(c.loop, spot));
    if (change) return pick("change", change.patch);
    return state.picked && pick(null, null);
  }

  const box = canvas3d.getBoundingClientRect();
  const ratio = canvas3d.width / box.width;
  const view = camera.view();
  const viewProj = multiply(camera.projection(canvas3d.width, canvas3d.height), view);

  // What it saw: on a blue dot, the picture taken there looking the way you
  // look; anywhere else, the picture with the best look at that bit of floor.
  if (state.seeing && eyes.count) {
    const dot = eyes.dotAt(viewProj, (event.clientX - box.left) * ratio, (event.clientY - box.top) * ratio,
                           canvas3d.width, canvas3d.height, 0.07 * camera.focal(canvas3d.width, canvas3d.height)[0], 8 * ratio);
    if (dot >= 0) return walkTo(eyes.facing(dot, [-view[2], -view[6], -view[10]]));
    const fx = ((event.clientX - box.left) / box.width) * 2 - 1;
    const fy = 1 - ((event.clientY - box.top) / box.height) * 2;
    const spot = onFloor(viewProj, fx, fy);
    return spot && seeAt(spot, -1);
  }

  const things = shownThings();
  const thing = things.length && T.dotAt(things, viewProj, (event.clientX - box.left) * ratio,
                                         (event.clientY - box.top) * ratio, canvas3d.width, canvas3d.height, 16 * ratio);
  if (thing) return pick("thing", thing === state.picked?.item ? null : thing);
}

// ---------------------------------------------------------------------------
// Controls

$$("#views [data-form]").forEach((b) => b.addEventListener("click", () => showForm(b.dataset.form)));

$("#zoomIn").addEventListener("click", () => {
  if (FLAT[state.form]) flat.zoom(1.3);
  else if (camera) { state.goal = null; camera.distance = Math.max(1.5, camera.distance / 1.3); }
});
$("#zoomOut").addEventListener("click", () => {
  if (FLAT[state.form]) flat.zoom(1 / 1.3);
  else if (camera) { state.goal = null; camera.distance = Math.min(120, camera.distance * 1.3); }
});
$("#zoomFit").addEventListener("click", () => {
  if (FLAT[state.form]) return flat.fit();
  if (state.form === "splat" && state.splatFor) {
    state.goal = { middle: [splat.middle[0], splat.middle[1], Math.min(splat.middle[2], 1.4)],
                   distance: Math.max(splat.span * 1.1, 4) };
  } else {
    const [low, high] = state.details.bounds;
    state.goal = { middle: [state.details.middle[0], state.details.middle[1], 1.2],
                   distance: Math.max(high[0] - low[0], high[1] - low[1]) * 1.1 };
  }
});

$("#areaToggle").addEventListener("click", async () => {
  state.whole = !state.whole;
  showAreaChip();
  keepFlown();
  state.picked = null;
  showCard();
  search(state.query, false);
  state.loaded = {};
  await showForm(state.form);
  flat.paint();
});

addEventListener("resize", () => { size(); drawLive(); drawLiveMap(); if (wiz.flat) wiz.size(); });

$("#emptyScan").addEventListener("click", () => go("new-existing"));
$("#envRescan").addEventListener("click", () => {
  if (scanJob() && state.running?.alive) return openMission();
  if (cantScan()) return noHabitat();
  if (!droneReady()) return needDrone();
  startWizard("existing", state.home.id);
  show("new");
});

// ---------------------------------------------------------------------------
// Rename a scan, remove it; name and describe an environment

function rename(m) {
  const dialog = $("#renameDialog");
  $("#renameName").value = nameOf(m);
  dialog.returnValue = "";
  dialog.showModal();
  $("#renameName").select();
  dialog.onclose = async () => {
    if (dialog.returnValue === "delete") return deleteScan(m);
    const name = $("#renameName").value.trim();
    if (dialog.returnValue !== "go" || !name || name === nameOf(m)) return;
    try {
      await api("/api/rename", { house: state.home.id, map: m.id, name });
      m.name = name;
      fillList();
      if (state.scan?.id === m.id) $("#scanTitle").textContent = name;
    } catch (error) {
      alert(`Could not rename: ${error.message}`);
    }
  };
}

async function deleteScan(m) {
  const sure = await askUser(`Delete "${nameOf(m)}"?`,
    `The scan from ${when(m)} and its maps are deleted from ${state.home.name}.\nYour other scans are not touched.`,
    "Delete scan");
  if (!sure) return;
  try {
    await api("/api/delete", { house: state.home.id, map: m.id });
    state.home.maps = state.home.maps.filter((x) => x !== m);
    closeCompare(false);
    if (!state.home.maps.length) return go("envs");
    await openEnv(state.home.id, state.scan?.id === m.id ? null : state.scan?.id);
  } catch (error) {
    await askUser("Could not delete it", error.message, "OK", false);
  }
}

async function deleteEnv(home) {
  const n = home.maps.length;
  const sure = await askUser(`Delete ${home.name}?`,
    `The environment and all ${n} of its scan${n === 1 ? "" : "s"} are deleted. `
    + "It also leaves the Simulator's list of houses.", "Delete environment");
  if (!sure) return;
  try {
    await api("/api/deletehouse", { house: home.id });
    state.homes = state.homes.filter((h) => h !== home);
    state.home = null;
    state.scan = null;
    localStorage.removeItem("delta-home");
    history.replaceState(null, "", "home.html");
    go("envs");
  } catch (error) {
    await askUser("Could not delete it", error.message, "OK", false);
  }
}

$("#envEdit").addEventListener("click", () => {
  if (!state.server) return;
  const dialog = $("#envDialog");
  $("#envNameIn").value = state.home.name;
  $("#envAboutIn").value = state.home.about || "";
  dialog.returnValue = "";
  dialog.showModal();
  dialog.onclose = async () => {
    if (dialog.returnValue === "delete") return deleteEnv(state.home);
    const name = $("#envNameIn").value.trim();
    const about = $("#envAboutIn").value.trim();
    if (dialog.returnValue !== "go" || !name) return;
    try {
      await api("/api/envedit", { house: state.home.id, name, about });
      state.home.name = name;
      state.home.about = about;
      $("#envName").textContent = name;
      $("#envAbout").textContent = about;
    } catch (error) {
      alert(`Could not save: ${error.message}`);
    }
  };
});

// ---------------------------------------------------------------------------
// Compare two scans

function fillCompareChoices(home) {
  const maps = newestFirst(home);
  const options = maps.map((m) => `<option value="${m.id}">${escape(nameOf(m))} — ${when(m)}</option>`).join("");
  $("#cmpBase").innerHTML = options;
  $("#cmpOther").innerHTML = options;
  $("#cmpBase").value = (maps[1] || maps[0])?.id;
  $("#cmpOther").value = maps[0]?.id;
}

let least = 0.3;

$("#cmpLeast").addEventListener("click", (event) => {
  const b = event.target.closest("[data-least]");
  if (!b) return;
  least = Number(b.dataset.least);
  $("#cmpLeast").querySelectorAll("button").forEach((x) => x.classList.toggle("on", x === b));
});

function openCompareDialog(home, pickEnv) {
  const able = scanned().filter((h) => h.maps.length >= 2);
  $("#cmpEnvField").classList.toggle("hidden", !pickEnv);
  $("#cmpEnv").innerHTML = able.map((h) => `<option value="${h.id}">${escape(h.name)}</option>`).join("");
  $("#cmpEnv").value = home.id;
  fillCompareChoices(home);
  $("#cmpError").classList.add("hidden");
  $("#compareDialog").showModal();
}

function openCompareFromMenu() {
  const able = scanned().filter((h) => h.maps.length >= 2);
  if (!able.length) return alert("Comparing needs an environment with at least two scans.");
  const home = able.find((h) => h.id === state.home?.id) || able[0];
  openCompareDialog(home, true);
}

$("#cmpEnv").addEventListener("change", () => fillCompareChoices(homeOf($("#cmpEnv").value)));
$("#compareOpen").addEventListener("click", () => openCompareDialog(state.home, false));

$("#cmpGo").addEventListener("click", async (event) => {
  event.preventDefault();
  const home = $("#cmpEnvField").classList.contains("hidden") ? state.home : homeOf($("#cmpEnv").value);
  const base = home.maps.find((m) => m.id === $("#cmpBase").value);
  const other = home.maps.find((m) => m.id === $("#cmpOther").value);
  const error = $("#cmpError");

  if (base.id === other.id) {
    error.textContent = "Pick two different scans.";
    error.classList.remove("hidden");
    return;
  }

  $("#cmpGo").disabled = true;
  $("#cmpGo").textContent = "Comparing…";

  try {
    const got = await api("/api/compare", { house: home.id, a: base.id, b: other.id, least });
    const data = await (await fetch(`data/${got.folder}/compare.json?${Date.now()}`)).json();
    $("#compareDialog").close();
    if (state.page !== "env" || state.home?.id !== home.id) {
      show("env");
      await openEnv(home.id, other.id);
    }
    await startCompare({ data, base, other, showing: "other" });
  } catch (failure) {
    error.textContent = state.server ? `Could not compare: ${failure.message}`
                                     : "Comparing needs the DELTA server (web/serve.py).";
    error.classList.remove("hidden");
  }

  $("#cmpGo").disabled = false;
  $("#cmpGo").textContent = "Compare";
});

async function startCompare(cmp) {
  state.compare = cmp;
  const t = cmp.data.totals_m2;
  $("#baseWhen").textContent = day(cmp.base) === day(cmp.other) ? when(cmp.base).split(", ").pop() : day(cmp.base);
  $("#otherWhen").textContent = day(cmp.base) === day(cmp.other) ? when(cmp.other).split(", ").pop() : day(cmp.other);
  $("#sumNew").textContent = m2(t.appeared);
  $("#sumGone").textContent = m2(t.gone);
  $("#sumHeight").textContent = m2(t["changed height"]);
  $("#compareBar").classList.remove("hidden");
  $("#changeList").classList.remove("hidden");
  state.picked = null;
  await showSide("other");
}

async function showSide(which) {
  const cmp = state.compare;
  cmp.showing = which;
  $("#beforeAfter").querySelectorAll("button").forEach((b) => b.classList.toggle("on", b.dataset.show === which));
  const keep = !!camera && state.scan && [cmp.base.id, cmp.other.id].includes(state.scan.id);
  await openScan((which === "base" ? cmp.base : cmp.other).id, keep);
  state.loaded.changes = null;
  fillChanges();
  showCard();
  flat.paint();
}

function fillChanges() {
  const box = $("#changeList");
  if (!state.compare) return;
  const all = changeLoops().sort((a, b) => b.patch.area - a.patch.area);

  box.innerHTML = `<h3>${all.length ? `${all.length} change${all.length > 1 ? "s" : ""}` : "Changes"}</h3>`
    + (all.length ? "" : '<div class="nothing">Nothing changed that the drone could see.</div>');

  all.forEach((c) => {
    const b = document.createElement("button");
    b.className = "change" + (state.picked?.item === c.patch ? " on" : "");
    b.innerHTML = `<i style="background:${rgb(c.tint)}"></i><span><b>${CHANGE_NAME[c.change]}</b>`
      + `<small>${escape([roomAt(c.xy), metres(c.patch.size)].filter(Boolean).join(" · "))}</small></span>`;
    b.addEventListener("click", () => pick("change", state.picked?.item === c.patch ? null : c.patch));
    box.appendChild(b);
  });
}

function closeCompare(repaint = true) {
  if (!state.compare) return;
  state.compare = null;
  $("#compareBar").classList.add("hidden");
  $("#changeList").classList.add("hidden");
  if (state.picked?.type === "change") pick(null, null);
  state.loaded.changes = null;
  if (repaint) flat.paint();
}

$("#beforeAfter").addEventListener("click", (event) => {
  const b = event.target.closest("[data-show]");
  if (b && state.compare && state.compare.showing !== b.dataset.show) showSide(b.dataset.show);
});
$("#compareClose").addEventListener("click", () => closeCompare());

// ---------------------------------------------------------------------------
// New scan: where (new or existing), what (all, rooms, a region, an object,
// an earlier area), and what the drone should do

const wiz = {
  kind: null,            // "fresh" | "existing"
  home: null,
  base: null,            // the newest scan: its map is the one picked on
  details: null,
  things: [],
  picture: null,
  mode: "all",
  rooms: new Set(),
  region: null,          // [[x, y] x 4], in the base map's metres
  spot: null,            // {loop, label, xy}
  again: null,           // an earlier part scan's id
  named: false,          // the person typed a name of their own
  flat: null,
  drawing: null,
};

function wizStep(step) {
  for (const s of ["Where", "Fresh", "Pick", "Area"]) $(`#step${s}`).classList.toggle("hidden", s !== step);
  $("#page-new").scrollTop = 0;
  if (step === "Area") requestAnimationFrame(() => wiz.size?.());
}

function startWizard(kind, homeId) {
  wiz.kind = kind;
  if (!state.server) {
    wizStep("Where");
    $("#newSub").textContent = "Scanning needs the DELTA server (web/serve.py).";
    return;
  }
  $("#newSub").textContent = "The drone takes off from its dock, scans and comes back by itself.";
  if (kind === "fresh") return openFresh();
  if (kind === "existing" && homeId && homeOf(homeId)?.maps.length) return openArea(homeOf(homeId));
  if (kind === "existing") return openPick();
  wizStep("Where");
}

$("#pickFresh").addEventListener("click", () => openFresh());
$("#pickExisting").addEventListener("click", () => openPick());
$$("[data-back]").forEach((b) => b.addEventListener("click", () => {
  if (b.dataset.back === "pick" && scanned().length) openPick();
  else wizStep("Where");
}));

function taskChoices(box, objectsField, objectsBox) {
  box.innerHTML = TASKS.map(([v, words, small], i) => `<label class="choice"><input type="radio" name="${box.id}" value="${v}"`
    + `${i ? "" : " checked"}><span><b>${words}</b><small>${small}</small></span></label>`).join("");
  objectsBox.innerHTML = T.KINDS.map((k) => `<button type="button" class="objectChip" data-kind="${k}">`
    + `<i style="background:${T.css(T.COLOURS[k])}"></i>${MANY[k]}</button>`).join("");
  objectsField.classList.add("hidden");
  box.onchange = () => objectsField.classList.toggle("hidden", box.querySelector("input:checked").value === "map");
  objectsBox.onclick = (event) => event.target.closest(".objectChip")?.classList.toggle("on");
}

function taskOf(box, objectsBox, error) {
  const task = box.querySelector("input:checked").value;
  const looking = [...objectsBox.querySelectorAll(".objectChip.on")].map((b) => b.dataset.kind);
  if (task !== "map" && !looking.length) {
    error.textContent = "Pick at least one object to search for.";
    error.classList.remove("hidden");
    return null;
  }
  return task === "map" ? [] : looking;
}

// A new environment

async function openFresh() {
  wiz.kind = "fresh";
  $("#freshName").value = "";
  $("#freshAbout").value = "";
  $("#freshError").classList.add("hidden");
  taskChoices($("#freshTask"), $("#freshObjectsField"), $("#freshObjects"));
  wizStep("Fresh");
  $("#freshName").focus();

  // Where the drone can be put down: a house in the Simulator never
  // scanned, or any of HSSD's not added yet.
  const select = $("#freshPlace");
  select.innerHTML = "<option>Loading the places…</option>";
  const empty = state.homes.filter((h) => !h.maps.length);
  let scenes = [];
  try { scenes = (await api("/api/catalogue")).scenes; } catch { /* only the empty ones */ }
  select.innerHTML = (empty.length ? `<optgroup label="Set up in the Simulator">${empty.map((h) =>
      `<option value="${h.scene}">${escape(h.name)}</option>`).join("")}</optgroup>` : "")
    + `<optgroup label="Other houses (HSSD)">${scenes.map((s) => `<option value="${s}">House ${s}</option>`).join("")}</optgroup>`;
}

$("#stepFresh").addEventListener("submit", async (event) => {
  event.preventDefault();
  const error = $("#freshError");
  error.classList.add("hidden");
  const name = $("#freshName").value.trim();
  if (!name) {
    error.textContent = "Give the environment a name.";
    error.classList.remove("hidden");
    return $("#freshName").focus();
  }
  const looking = taskOf($("#freshTask"), $("#freshObjects"), error);
  if (!looking) return;

  $("#freshGo").disabled = true;
  try {
    const got = await api("/api/newenv", { name, about: $("#freshAbout").value.trim(), scene: $("#freshPlace").value, looking });
    beginMission({ name: "First scan", what: `${name} · new environment`, house: got.house, looking, fresh: true });
  } catch (failure) {
    error.textContent = busyWords(failure);
    error.classList.remove("hidden");
  }
  $("#freshGo").disabled = false;
});

function busyWords(failure) {
  return /already|DELTA run/.test(failure.message)
    ? "The drone is busy right now. Try again when it is back on its dock." : `Could not start: ${failure.message}`;
}

// An existing environment

function openPick() {
  wiz.kind = "existing";
  const box = $("#pickEnvs");
  box.innerHTML = "";
  scanned().forEach((home) => box.appendChild(envCard(home, (h) => openArea(h))));
  if (!scanned().length) box.innerHTML = '<div class="emptyCard">No environments yet: create a new one first.</div>';
  wizStep("Pick");
}

async function openArea(home) {
  wiz.kind = "existing";
  wiz.home = home;
  wiz.base = newestFirst(home)[0];
  wiz.rooms = new Set();
  wiz.region = wiz.spot = wiz.again = null;
  wiz.named = false;
  $("#areaEnvName").textContent = `Where in ${home.name}?`;
  $("#areaError").classList.add("hidden");
  taskChoices($("#areaTask"), $("#areaObjectsField"), $("#areaObjects"));
  wizStep("Area");

  // Only the whole home if the dock moved: a part is laid into the old map.
  const moved = dockMoved(home, wiz.base);
  $("#dockNote").classList.toggle("hidden", !moved);
  $$("#areaModes .mode").forEach((label) => {
    const v = label.querySelector("input").value;
    const earlier = home.maps.some((m) => loopsOf(m));
    label.classList.toggle("off", v !== "all" && (moved || (v === "again" && !earlier)));
  });
  $("#areaModes").querySelector('[value="all"]').checked = true;
  wiz.mode = "all";

  const [details, things] = await Promise.all([
    fetch(`data/${wiz.base.folder}/map.json`).then((a) => a.json()),
    fetch(`data/${wiz.base.folder}/things.json`).then((a) => (a.ok ? a.json() : { things: [] })).catch(() => ({ things: [] })),
  ]);
  wiz.details = details;
  wiz.rooms_ = (details.rooms || []).filter((r) => r.name && edgeOf(r)?.length >= 3);
  const counts = {};
  wiz.things = (things.things || []).slice().sort((a, b) => a.kind.localeCompare(b.kind) || a.xy[0] - b.xy[0])
    .map((t) => {
      counts[t.kind] = (counts[t.kind] || 0) + 1;
      return { ...t, label: `${ONE[t.kind] || t.kind} ${counts[t.kind]}` };
    });

  if (!wiz.flat) makeAreaMap();
  await wiz.flat.show(`data/${wiz.base.folder}/5_floor_plan.png`).catch(() => {});
  wiz.size();
  wiz.flat.fit();
  areaMode("all");
}

function makeAreaMap() {
  const canvas = $("#areaMap");
  wiz.flat = new Flat(canvas);
  wiz.size = () => {
    const ratio = Math.min(devicePixelRatio || 1, 2);
    const wide = Math.round(canvas.clientWidth * ratio);
    const tall = Math.round(canvas.clientHeight * ratio);
    if (wide && tall && (canvas.width !== wide || canvas.height !== tall)) {
      canvas.width = wide;
      canvas.height = tall;
      wiz.flat.fit();
    } else wiz.flat.paint();
  };
  wiz.flat.overlay = drawArea;
  const at = (event) => metresOf(wiz.details, wiz.flat.picture, wiz.flat.toPicture(event.clientX, event.clientY));
  let down = null;

  canvas.addEventListener("pointerdown", (event) => {
    down = [event.clientX, event.clientY];
    if (wiz.mode === "region" && wiz.flat.picture) wiz.drawing = [at(event), at(event)];
  });
  canvas.addEventListener("pointermove", (event) => {
    if (wiz.drawing) {
      wiz.drawing[1] = at(event);
      wiz.flat.paint();
    }
  });
  canvas.addEventListener("pointerup", (event) => {
    if (wiz.drawing) {
      const [[x0, y0], [x1, y1]] = wiz.drawing;
      wiz.drawing = null;
      if (Math.abs(x1 - x0) > 0.8 && Math.abs(y1 - y0) > 0.8) {
        wiz.region = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]];
      }
      areaChanged();
      return;
    }
    if (!down || Math.hypot(event.clientX - down[0], event.clientY - down[1]) > 5 || !wiz.flat.picture) return;
    const spot = at(event);
    if (wiz.mode === "rooms") {
      const room = wiz.rooms_.find((r) => inLoop(edgeOf(r), spot));
      if (room) wiz.rooms.has(room.name) ? wiz.rooms.delete(room.name) : wiz.rooms.add(room.name);
      areaChanged();
    } else if (wiz.mode === "inspect") {
      const thing = wiz.things.find((t) => inLoop(t.corners, spot));
      setSpot(thing ? thing.xy : spot, thing ? thing.label : `the spot in ${roomIn(spot) || "the home"}`);
    }
  });
  $("#areaFit").addEventListener("click", () => wiz.flat.fit());
}

const roomIn = (xy) => wiz.rooms_.find((r) => inLoop(edgeOf(r), xy))?.name || "";

// The space round an object or a spot: a square the drone can look round in.
function setSpot(xy, label) {
  const h = 1.8;
  wiz.spot = { xy, label, loop: [[xy[0] - h, xy[1] - h], [xy[0] + h, xy[1] - h], [xy[0] + h, xy[1] + h], [xy[0] - h, xy[1] + h]] };
  const select = $("#spotPick");
  if (select) select.value = wiz.things.find((t) => t.label === label) ? label : "";
  areaChanged();
}

$("#areaModes").addEventListener("change", () => areaMode($("#areaModes").querySelector("input:checked").value));

function areaMode(mode) {
  wiz.mode = mode;
  wiz.flat.still = mode === "region";
  const pickers = $("#areaPickers");
  pickers.innerHTML = "";

  if (mode === "rooms") {
    pickers.innerHTML = wiz.rooms_.map((r) => `<button type="button" class="objectChip${wiz.rooms.has(r.name) ? " on" : ""}" `
      + `data-room="${escape(r.name)}">${escape(r.name)}</button>`).join("");
    pickers.onclick = (event) => {
      const b = event.target.closest("[data-room]");
      if (!b) return;
      const name = b.dataset.room;
      wiz.rooms.has(name) ? wiz.rooms.delete(name) : wiz.rooms.add(name);
      areaChanged();
    };
  } else if (mode === "inspect") {
    pickers.innerHTML = `<select id="spotPick"><option value="">Pick an object…</option>${wiz.things.map((t) =>
      `<option>${escape(t.label)}</option>`).join("")}</select>`;
    $("#spotPick").onchange = (event) => {
      const thing = wiz.things.find((t) => t.label === event.target.value);
      if (thing) setSpot(thing.xy, thing.label);
    };
    if (wiz.spot) $("#spotPick").value = wiz.spot.label;
  } else if (mode === "again") {
    const earlier = newestFirst(wiz.home).filter((m) => loopsOf(m));
    pickers.innerHTML = `<select id="againPick">${earlier.map((m) => `<option value="${m.id}">${escape(nameOf(m))} — ${when(m)}</option>`).join("")}</select>`;
    wiz.again = wiz.again || earlier[0]?.id || null;
    $("#againPick").value = wiz.again;
    $("#againPick").onchange = (event) => { wiz.again = event.target.value; areaChanged(); };
  }
  areaChanged();
}

function areaPrompt() {
  return { all: "The whole environment will be scanned",
           rooms: wiz.rooms.size ? `${wiz.rooms.size} room${wiz.rooms.size > 1 ? "s" : ""} picked · click to add or remove` : "Click the rooms to scan",
           region: wiz.region ? "Drag again to draw a new box" : "Drag a box over the area to scan",
           inspect: wiz.spot ? `Around ${wiz.spot.label}` : "Click an object or a spot, or pick one below",
           again: "The same area as that scan" }[wiz.mode];
}

function areaTitle() {
  if (wiz.mode === "rooms") return [...wiz.rooms].join(" & ") || "Rooms";
  if (wiz.mode === "region") return "Drawn area";
  if (wiz.mode === "inspect") return wiz.spot ? `Around ${wiz.spot.label}` : "Inspect";
  if (wiz.mode === "again") return nameOf(wiz.home.maps.find((m) => m.id === wiz.again) || {});
  return "Whole home";
}

function areaChanged() {
  $("#areaPrompt").textContent = areaPrompt();
  if (wiz.mode === "rooms") $$("#areaPickers [data-room]").forEach((b) => b.classList.toggle("on", wiz.rooms.has(b.dataset.room)));
  if (!wiz.named) $("#areaName").value = areaTitle();
  $("#areaError").classList.add("hidden");
  wiz.flat?.paint();
}

$("#areaName").addEventListener("input", () => { wiz.named = !!$("#areaName").value.trim(); });

function drawArea(ink, view) {
  const d = wiz.details;
  const pic = wiz.flat.picture;
  if (!d || !pic) return;
  const s = view.scale;
  const outline = (loop, fill, stroke, width, dash) => {
    traceOn(ink, loop, d, pic);
    if (fill) { ink.fillStyle = fill; ink.fill(); }
    ink.setLineDash(dash ? [8 / s, 6 / s] : []);
    ink.strokeStyle = stroke;
    ink.lineWidth = width / s;
    ink.stroke();
    ink.setLineDash([]);
  };

  if (wiz.mode === "all") {
    for (const r of wiz.rooms_) outline(edgeOf(r), "rgba(91, 140, 255, 0.10)", "rgba(91, 140, 255, 0.55)", 1.5);
  }

  if (wiz.mode === "rooms") {
    for (const r of wiz.rooms_) {
      const on = wiz.rooms.has(r.name);
      outline(edgeOf(r), on ? "rgba(91, 140, 255, 0.38)" : "rgba(255, 255, 255, 0.04)",
              on ? "#5b8cff" : "rgba(255, 255, 255, 0.35)", on ? 3 : 1.2);
    }
  }

  const box = wiz.drawing ? (([[x0, y0], [x1, y1]]) => [[x0, y0], [x1, y0], [x1, y1], [x0, y1]])(wiz.drawing) : null;
  if (wiz.mode === "region" && (box || wiz.region)) outline(box || wiz.region, "rgba(91, 140, 255, 0.28)", "#5b8cff", 3, !!box);

  if (wiz.mode === "inspect") {
    for (const t of wiz.things) {
      traceOn(ink, t.corners, d, pic);
      ink.strokeStyle = T.css(T.COLOURS[t.kind] || [255, 255, 255]);
      ink.lineWidth = 2 / s;
      ink.stroke();
    }
    if (wiz.spot) {
      outline(wiz.spot.loop, "rgba(91, 140, 255, 0.22)", "#5b8cff", 2.5, true);
      tag(ink, wiz.spot.label, pixelOf(d, pic, [wiz.spot.xy[0], wiz.spot.loop[2][1]]), s);
    }
  }

  if (wiz.mode === "again") {
    const earlier = wiz.home.maps.find((m) => m.id === wiz.again);
    for (const loop of loopsOf(earlier || {}) || []) outline(loop, "rgba(91, 140, 255, 0.28)", "#5b8cff", 3);
  }
}

// The area asked for, as /api/remap takes it (tools/lab_jobs.py area_loops).
function areaAsk() {
  if (wiz.mode === "rooms") return wiz.rooms.size ? { rooms: [...wiz.rooms] } : "Click at least one room on the map.";
  if (wiz.mode === "region") return wiz.region ? { loops: [wiz.region], name: "Drawn area" } : "Drag a box over the area on the map.";
  if (wiz.mode === "inspect") return wiz.spot ? { loops: [wiz.spot.loop], name: `Around ${wiz.spot.label}` } : "Pick an object, or click a spot on the map.";
  if (wiz.mode === "again") return wiz.again ? { again: wiz.again } : "Pick an earlier scan.";
  return null;
}

$("#areaGo").addEventListener("click", async () => {
  const error = $("#areaError");
  error.classList.add("hidden");
  const ask = areaAsk();
  if (typeof ask === "string") {
    error.textContent = ask;
    error.classList.remove("hidden");
    return;
  }
  const looking = taskOf($("#areaTask"), $("#areaObjects"), error);
  if (!looking) return;
  const name = $("#areaName").value.trim() || areaTitle();
  const home = wiz.home;

  $("#areaGo").disabled = true;
  try {
    await api("/api/remap", ask ? { house: home.id, scope: "area", base: wiz.base.id, area: ask, name, looking }
                                : { house: home.id, scope: "house", name, looking });
    const loops = ask?.loops || (ask?.rooms ? wiz.rooms_.filter((r) => wiz.rooms.has(r.name)).map(edgeOf)
      : ask?.again ? loopsOf(home.maps.find((m) => m.id === ask.again)) : null);
    beginMission({ name, what: `${ask ? areaTitle() : "Entire environment"} · ${home.name}`, house: home.id,
                   looking, loops, base: wiz.base });
  } catch (failure) {
    error.textContent = busyWords(failure);
    error.classList.remove("hidden");
  }
  $("#areaGo").disabled = false;
});

// ---------------------------------------------------------------------------
// The mission: the drone's own view, where it is, and what it is doing

const STAGE = { starting: "prepare", route: "prepare", plan: "prepare", objects_lab: "prepare", photos: "prepare",
                fly: "fly", depth: "build", export: "build", set: "build", train: "build", web: "build",
                greydep: "build", objects: "objects", splice: "maps", maps: "maps", tidy: "maps", done: "done" };
const ORDER = ["prepare", "fly", "build", "objects", "maps", "done"];

const live = { open: false, name: "", what: "", stage: "prepare", frame: null, picture: null, lidar: null,
               timer: null, since: null, facts: null, mapPic: null, mapStamp: null, trail: [], seen: null, known: null,
               base: null, baseDetails: null, basePic: null, loops: null, looking: [], paused: false,
               asked: null, found: null };

function scanJob() {
  const r = state.running;
  return r?.job && r.what?.startsWith("remapping") ? r.job : null;
}

function noteRunning(got) {
  state.running = got.running;
  const job = scanJob();
  const going = !!(got.running?.alive && job);
  const busy = got.running?.alive || got.elsewhere?.length > 0;
  if (got.docks) state.docks = got.docks;
  if (got.habitat !== undefined) state.habitat = got.habitat;
  if (got.scan_needs !== undefined) state.scanNeeds = got.scan_needs;

  // The menu's line about the drone.
  const stage = job ? STAGE[job.step] : null;
  if (!state.server || going || busy || !drone.got) {
    // Otherwise the drone's own line (paintDrone): battery, connected or not.
    $("#droneStatus").textContent = !state.server ? "Viewing only (no server)"
      : going ? (stage === "fly" ? (live.paused ? "Drone paused" : "Drone scanning") : stage === "prepare" ? "Getting ready" : "Making the map")
      : busy ? "Simulator in use" : "Drone on its dock";
    $("#droneDot").className = "dot" + (going || busy ? " busy" : "");
  }

  $("#liveCard").classList.toggle("hidden", !going || state.page === "mission");
  $("#dashMission").classList.toggle("hidden", !going);

  if (!job) return;

  const ended = job.state === "failed" || job.state === "cancelled";
  const now = ended ? live.stage : (STAGE[job.step] || live.stage);
  live.stage = job.state === "done" ? "done" : now;
  live.failed = ended;
  live.cancelled = job.state === "cancelled";
  live.message = job.message || "";
  live.finishing = live.finishing || !!job.lines?.some((line) => line.startsWith("finished early"));
  live.since = got.running.since;
  live.house = job.house;
  live.job = job;
  if (!live.name) live.name = job.room || "Scan";
  if (!live.looking?.length && job.looking) live.looking = job.looking;

  const words = $(`#steps [data-stage="${live.stage}"] b`)?.textContent || "Scanning";
  $("#liveCardName").textContent = live.name;
  $("#liveCardStep").textContent = words;
  $("#dashMissionName").textContent = `${live.name} — ${homeOf(job.house)?.name || ""}`;
  $("#dashMissionStep").textContent = words;

  // A scan that just finished: its map joins the list.
  if (job.state === "done" && state.seenJob !== job.job + ":done") {
    state.seenJob = job.job + ":done";
    if (got.houses) refreshHomes(got.houses.houses);
  }

  if (state.page === "mission") showLive();
}

function refreshHomes(homes) {
  state.homes = homes;
  if (state.home) state.home = homeOf(state.home.id) || state.home;
  if (state.page === "dash") renderDash();
  if (state.page === "envs") renderEnvs();
  if (state.page === "env" && state.home) {
    fillList();
    $("#compareOpen").disabled = state.home.maps.length < 2;
    $("#empty").classList.toggle("hidden", state.home.maps.length > 0);
    if (!state.scan && state.home.maps.length) openEnv(state.home.id);
  }
  if (state.page === "mission" && live.stage === "done") showFound();
}

async function poll() {
  if (!state.server) return;
  try {
    const got = await api("/api/state");
    if (got.houses && JSON.stringify(got.houses.houses.map((h) => [h.id, h.name, h.maps.length]))
        !== JSON.stringify(state.homes.map((h) => [h.id, h.name, h.maps.length]))) refreshHomes(got.houses.houses);
    noteRunning(got);
  } catch { /* the server went away; try again next time */ }
}

// A scan just asked for: the mission page, fresh.
async function beginMission({ name, what, house, looking, loops = null, base = null, fresh = false }) {
  $("#bigMap").classList.add("hidden");
  Object.assign(live, { stage: "prepare", failed: false, cancelled: false, finishing: false, message: "",
                        frame: null, picture: null, lidar: null, facts: null, mapPic: null, mapStamp: null,
                        trail: [], seen: null, known: null, name, what, looking: looking || [], loops, paused: false,
                        asked: null, found: null, fresh });
  live.base = fresh ? null : base;
  await poll();
  openMission();
}

async function openMission() {
  show("mission");
  live.open = true;
  $("#liveCard").classList.add("hidden");
  const job = scanJob();

  // The map it is shown on: the environment's newest scan, if the drone
  // starts from the same dock (its own frame then lies on that map);
  // otherwise -- a new place, or the dock moved -- the map it is making.
  const home = homeOf(job?.house || live.house);
  if (!live.base && home && !live.fresh) {
    // Opened again later (a reload): the newest scan from before this one.
    const local = (t) => new Date(t * 1000 - new Date().getTimezoneOffset() * 60000).toISOString().slice(0, 19);
    live.base = newestFirst(home).find((m) => !job?.started || m.when < local(job.started)) || null;
  }
  if (live.base && home && dockMoved(home, live.base)) live.base = null;
  live.baseDetails = live.basePic = null;
  if (live.base) {
    try {
      live.baseDetails = await (await fetch(`data/${live.base.folder}/map.json`)).json();
      const picture = new Image();
      picture.src = `data/${live.base.folder}/5_floor_plan.png`;
      await picture.decode();
      live.basePic = picture;
    } catch { live.baseDetails = null; }
  }
  if (!live.what && home) live.what = home.name;

  showLive();
  clearInterval(live.timer);
  live.timer = setInterval(tickLive, 1000);
  tickLive();
  feedLive(live.feed = (live.feed || 0) + 1);
}

function stopMission() {
  live.open = false;
  clearInterval(live.timer);
}

// The camera, where it is, and its map: asked for about 10 times a second
// while it flies (the flight writes its picture up to 10 a second, where it
// is 5 a second, the map once a second). One loop at a time: a newer one
// (the mission page opened again) ends the older.
async function feedLive(loop) {
  if (!live.open || loop !== live.feed) return;
  const started = Date.now();
  // While it flies, every new picture and map; after, the last ones stay up.
  if (live.stage === "fly" || live.stage === "prepare" || !live.picture) await feedOnce();
  const flying = live.stage === "fly" || live.stage === "prepare";
  setTimeout(() => feedLive(loop), Math.max(30, (flying ? 100 : 1000) - (Date.now() - started)));
}

async function feedOnce() {
  try {
    const facts = await api("/api/live");
    live.facts = facts;
    if (facts.map) {
      // The flight's own word on whether it is paused (it acts on ours).
      if (live.asked === null || live.asked === facts.map.paused) {
        live.paused = !!facts.map.paused;
        live.asked = null;
      }
      noteWhere(facts.map);
    }
    if (facts.frame && facts.frame !== live.frame) {
      live.frame = facts.frame;
      live.lidar = facts.lidar;
      const picture = new Image();
      // The flight's live picture is the right way round; its recording's is
      // blue-for-red.
      const fresh = facts.camera === "jpg";
      picture.src = fresh ? `/api/live.jpg?f=${facts.frame}` : `/api/live.png?f=${facts.frame}`;
      await picture.decode();
      live.picture = fresh ? picture : swapped(picture);
      drawLive();
    }
  } catch { /* the next one */ }
}

function showLive() {
  $("#liveName").textContent = live.name;
  $("#liveWhat").textContent = live.what || (live.house ? homeOf(live.house)?.name : "");
  const now = ORDER.indexOf(live.stage);

  $("#steps").querySelectorAll("li").forEach((li, i) => {
    li.className = i < now || live.stage === "done" ? "past" : i === now ? (live.failed ? "failed" : "now") : "";
  });

  const done = live.stage === "done";
  const alive = state.running?.alive && !live.failed;
  const flying = alive && live.stage === "fly";
  const held = flying && live.paused;
  $("#liveTag").textContent = done ? "READY" : live.cancelled ? "CANCELLED" : live.failed ? "STOPPED" : held ? "PAUSED" : "LIVE";
  $("#liveTagBox").classList.toggle("done", done);
  $("#liveTagBox").classList.toggle("held", held);

  $("#livePause").classList.toggle("hidden", !flying || live.finishing);
  $("#livePause").querySelector("span").textContent = live.paused ? "Resume" : "Pause";
  $("#livePause").querySelector("svg").innerHTML = live.paused
    ? '<path d="M7 5v14l12-7Z" fill="currentColor"/>'
    : '<path d="M8 5v14M16 5v14" stroke="currentColor" stroke-width="2.6" stroke-linecap="round"/>';
  $("#liveHome").classList.toggle("hidden", !flying);
  $("#liveHome").disabled = live.finishing;
  $("#liveHome").querySelector("span").textContent = live.finishing ? "Coming home…" : "Return home";
  $("#liveCancel").classList.toggle("hidden", done || !alive);
  $("#liveOpen").classList.toggle("hidden", !done);
  $("#liveClock").classList.toggle("hidden", done || live.failed);

  const note = live.failed ? (live.message || "The scan stopped before it finished.")
    : done ? "Your map is ready."
    : live.stage === "prepare" ? "Getting ready to take off…"
    : live.stage === "fly" ? (live.finishing ? "" : live.picture ? "" : "Taking off…")
    : "The drone is back on its dock.\nNow building your map — you can leave this page, it keeps going.";
  $("#camNote").textContent = note;
  $("#camNote").style.whiteSpace = "pre-line";
  $("#doing").innerHTML = doingWords();
  showLookingFor();
}

// What the drone is doing, in plain words.
function doingWords() {
  const label = live.facts?.map?.label || "";
  const stop = label.match(/scan (\d+)/);
  if (live.failed) return live.cancelled ? "Cancelled" : "Stopped";
  if (live.stage === "done") return "Done<small>The new map is in your scans.</small>";
  if (live.stage === "prepare") return "Getting ready<small>Planning where to fly.</small>";
  if (live.stage === "build") return "Building the 3D map<small>From every picture it took.</small>";
  if (live.stage === "objects") return "Finding objects<small>Furniture, doors and more.</small>";
  if (live.stage === "maps") return "Making the maps<small>Photo, floor plan, objects.</small>";
  if (live.paused) return "Paused<small>Holding where it is. Press Resume to go on.</small>";
  if (live.finishing || /home|finish/.test(label)) return "Flying home<small>Back to the dock; the map is made from what it saw.</small>";
  if (/make sure/.test(label)) return "Checking it saw everything<small>Looking again where the map is unsure.</small>";
  // A spot: one stop on the route. It lands there, looks all round low,
  // then rises and looks all round again at each height.
  const spots = scanJob()?.spots;
  if (stop) return `Scanning spot ${stop[1]}${spots ? ` of ${spots}` : ""}<small>${/drive/.test(label) ? "Flying there" : "Looking all round, low to high"}.</small>`;
  return live.facts?.map ? "Taking off<small>Rising to scanning height.</small>" : "Starting the drone<small>Its cameras and map are waking up.</small>";
}

function showLookingFor() {
  const box = $("#lookingFor");
  box.classList.toggle("hidden", !live.looking?.length);
  if (!live.looking?.length) return;
  box.innerHTML = "<b>Searching for</b>" + live.looking.map((k) => {
    const n = live.found ? live.found[k] || 0 : null;
    return `<span><i style="background:${T.css(T.COLOURS[k])}"></i>${MANY[k]}${n === null ? "" : ` · <b style="display:inline;color:var(--ink)">${n || "none"}</b>`}</span>`;
  }).join("") + (live.found ? "" : '<div class="dim" style="margin-top:4px;font-size:12px">Marked on the map when it is ready.</div>');
}

// Once the map is made: how many of each asked-for object it found.
async function showFound() {
  const job = scanJob();
  const home = homeOf(job?.house);
  const scan = home?.maps.find((m) => m.id === job?.map_id);
  if (!scan || !live.looking?.length || live.found) return;
  try {
    const things = (await (await fetch(`data/${scan.folder}/things.json`)).json()).things;
    const loops = loopsOf(scan);
    live.found = {};
    for (const t of things) {
      if (loops && !loops.some((loop) => inLoop(loop, t.xy))) continue;
      live.found[t.kind] = (live.found[t.kind] || 0) + 1;
    }
    showLookingFor();
  } catch { /* no things file */ }
}

async function tickLive() {
  if (!live.open) return;
  const since = live.since ? Math.max(0, Date.now() / 1000 - live.since) : 0;
  if (live.stage !== "done" && !live.failed) {
    $("#liveClock").textContent = `${Math.floor(since / 60)}:${String(Math.floor(since % 60)).padStart(2, "0")}`;
  }

  if (tickLive.n = (tickLive.n || 0) + 1, tickLive.n % 2 === 0) await poll();
  if (live.stage === "done") showFound();
  // The camera and the map come in by feedLive, many times a second.
  showLive();
}

// Where it is now, and its map, as the flight wrote them.
async function noteWhere(map) {
  if (map.pose) {
    const p = toShown([map.pose.x, map.pose.y]);
    const last = live.trail[live.trail.length - 1];
    if (!last || Math.hypot(p[0] - last[0], p[1] - last[1]) > 0.05) live.trail.push(p);
    if (live.trail.length > 4000) live.trail.shift();
  }
  // map_t: which map picture it is (t changes with every note, 5 a second).
  const stamp = map.map_t ?? map.t;
  if (map.grid && stamp !== live.mapStamp) {
    live.mapStamp = stamp;
    const picture = new Image();
    picture.src = `/api/livemap.png?t=${stamp}`;
    try {
      await picture.decode();
      live.mapPic = lit(picture, map.grid);
      live.grid = map.grid;
    } catch { /* being replaced */ }
  }
  drawLiveMap();
}

// The brain's map picture made easy to see: its free floor lighter (it is
// drawn nearly as dark as the panel), and the part it has mapped at all, in
// metres (live.known), so the map can be fitted to that and not to the
// whole grid it has room for.
function lit(picture, grid) {
  const sheet = document.createElement("canvas");
  sheet.width = picture.width;
  sheet.height = picture.height;
  const ink = sheet.getContext("2d");
  ink.drawImage(picture, 0, 0);
  const image = ink.getImageData(0, 0, sheet.width, sheet.height);
  const px = image.data;
  let x0 = Infinity, y0 = Infinity, x1 = -1, y1 = -1;
  for (let y = 0; y < sheet.height; y++) {
    for (let x = 0; x < sheet.width; x++) {
      const i = (y * sheet.width + x) * 4;
      if (!px[i + 3]) continue;
      if (x < x0) x0 = x;
      if (x > x1) x1 = x;
      if (y < y0) y0 = y;
      if (y > y1) y1 = y;
      if (px[i] < 120) { px[i] = 70; px[i + 1] = 96; px[i + 2] = 132; }      // free floor
    }
  }
  ink.putImageData(image, 0, 0);
  if (x1 >= 0) {
    // Row 0 is the map's far (+y) edge.
    const r = grid.resolution;
    const top = grid.origin[1] + sheet.height * r;
    live.known = [[grid.origin[0] + x0 * r, top - (y1 + 1) * r], [grid.origin[0] + (x1 + 1) * r, top - y0 * r]];
  }
  return sheet;
}

// The drone's own frame onto the map shown: the saved map's placing of it
// (scan_flat's own_spot: map = turned by `angle`, then moved by `start`),
// or, with no saved map, as it is.
function placing() {
  const placed = live.baseDetails?.placed;
  if (!placed) return [1, 0, 0, 1, 0, 0];
  const c = Math.cos(placed.angle);
  const s = Math.sin(placed.angle);
  return [c, s, -s, c, placed.start[0], placed.start[1]];
}

const after = (A, B) => [A[0] * B[0] + A[2] * B[1], A[1] * B[0] + A[3] * B[1],
                         A[0] * B[2] + A[2] * B[3], A[1] * B[2] + A[3] * B[3],
                         A[0] * B[4] + A[2] * B[5] + A[4], A[1] * B[4] + A[3] * B[5] + A[5]];
const apply = (A, [x, y]) => [A[0] * x + A[2] * y + A[4], A[1] * x + A[3] * y + A[5]];

function toShown(xy) {
  return apply(placing(), xy);
}

function drawLiveMap() {
  paintMap($("#liveMap"));
  if (!$("#bigMap").classList.contains("hidden")) paintMap($("#liveMapBig"), true);
}

$("#mapBigOpen").addEventListener("click", () => { $("#bigMap").classList.remove("hidden"); drawLiveMap(); });
$("#mapBigClose").addEventListener("click", () => $("#bigMap").classList.add("hidden"));

function paintMap(canvas, big = false) {
  if (!live.open || !canvas.clientWidth) return;
  const ratio = Math.min(devicePixelRatio || 1, 2);
  canvas.width = canvas.clientWidth * ratio;
  canvas.height = canvas.clientHeight * ratio;
  const ink = canvas.getContext("2d");
  ink.setTransform(1, 0, 0, 1, 0, 0);
  ink.fillStyle = "#0e1016";
  ink.fillRect(0, 0, canvas.width, canvas.height);

  const saved = !!(live.baseDetails && live.basePic);
  const place = placing();
  const pose = live.facts?.map?.pose;

  // The metres to fit: the saved map, or all the drone has mapped so far.
  let low;
  let high;
  if (saved) [low, high] = live.baseDetails.bounds;
  else {
    const points = [...live.trail];
    if (live.known) {
      const [[ax, ay], [bx, by]] = live.known;
      points.push(...[[ax, ay], [bx, ay], [ax, by], [bx, by]].map(toShown));
    }
    if (!points.length) points.push([-3, -3], [3, 3]);
    low = [Math.min(...points.map((p) => p[0])) - 1, Math.min(...points.map((p) => p[1])) - 1];
    high = [Math.max(...points.map((p) => p[0])) + 1, Math.max(...points.map((p) => p[1])) + 1];
    // Grows, never shrinks: the map does not jump about as it fills in.
    if (live.seen) {
      low = [Math.min(low[0], live.seen[0][0]), Math.min(low[1], live.seen[0][1])];
      high = [Math.max(high[0], live.seen[1][0]), Math.max(high[1], live.seen[1][1])];
    }
    live.seen = [low, high];
  }

  const k = Math.min(canvas.width / (high[0] - low[0]), canvas.height / (high[1] - low[1])) * 0.94;
  const ox = (canvas.width - (high[0] - low[0]) * k) / 2;
  const oy = (canvas.height - (high[1] - low[1]) * k) / 2;
  const view = [k, 0, 0, -k, ox - low[0] * k, oy + high[1] * k];     // metres -> canvas

  if (saved) {
    const d = live.baseDetails;
    const pixel = d.pixel ?? 0.0125;
    const pic = live.basePic;
    ink.setTransform(...after(view, [pixel, 0, 0, -pixel, d.bounds[0][0], d.bounds[0][1] + pic.height * pixel]));
    ink.globalAlpha = 0.9;
    ink.drawImage(pic, 0, 0);
    ink.globalAlpha = 1;
  }

  // The drone's own map as it stands (brain frame, laid where it belongs).
  if (live.mapPic && live.grid) {
    const g = live.grid;
    const r = g.resolution;
    ink.setTransform(...after(view, after(place, [r, 0, 0, -r, g.origin[0], g.origin[1] + g.size[1] * r])));
    ink.imageSmoothingEnabled = false;
    ink.globalAlpha = saved ? 0.55 : 1;
    ink.drawImage(live.mapPic, 0, 0);
    ink.globalAlpha = 1;
    ink.imageSmoothingEnabled = true;
  }

  ink.setTransform(1, 0, 0, 1, 0, 0);
  const at = (xy) => apply(view, xy);

  // The area asked for.
  if (saved && live.loops) {
    ink.setLineDash([7 * ratio, 5 * ratio]);
    ink.strokeStyle = "#5b8cff";
    ink.lineWidth = 2 * ratio;
    for (const loop of live.loops) {
      ink.beginPath();
      loop.forEach((q, i) => (i ? ink.lineTo(...at(q)) : ink.moveTo(...at(q))));
      ink.closePath();
      ink.stroke();
    }
    ink.setLineDash([]);
  }

  // The dock (the drone's own origin) and the way it flew.
  const dock = at(apply(place, [0, 0]));
  ink.fillStyle = "#2eaa5a";
  ink.fillRect(dock[0] - 5 * ratio, dock[1] - 5 * ratio, 10 * ratio, 10 * ratio);

  if (live.trail.length > 1) {
    ink.strokeStyle = "rgba(255, 196, 92, 0.85)";
    ink.lineWidth = 2 * ratio;
    ink.beginPath();
    live.trail.forEach((q, i) => (i ? ink.lineTo(...at(q)) : ink.moveTo(...at(q))));
    ink.stroke();
  }

  if (pose) {
    const [x, y] = at(toShown([pose.x, pose.y]));
    const yaw = pose.yaw + (live.baseDetails?.placed?.angle || 0);
    const f = [Math.cos(yaw), -Math.sin(yaw)];                  // on screen, y down
    const side = [-f[1], f[0]];
    const r = 9 * ratio;
    ink.fillStyle = live.paused ? "#eba01e" : "#ff4d5e";
    ink.beginPath();
    ink.moveTo(x + f[0] * r * 1.3, y + f[1] * r * 1.3);
    ink.lineTo(x - f[0] * r + side[0] * r, y - f[1] * r + side[1] * r);
    ink.lineTo(x - f[0] * r * 0.4, y - f[1] * r * 0.4);
    ink.lineTo(x - f[0] * r - side[0] * r, y - f[1] * r - side[1] * r);
    ink.closePath();
    ink.fill();
    ink.strokeStyle = "#fff";
    ink.lineWidth = 1.5 * ratio;
    ink.stroke();
  }

  if (big) return;
  $("#mapTitle").textContent = saved ? `Map of ${homeOf(live.house)?.name || "the home"}` : "Live map";
  $("#mapNote").textContent = !pose ? "The drone's position shows once it is up"
    : saved ? "What it maps now is drawn over the saved map" : "Built as the drone explores";
}

// The flight records its pictures blue-for-red; turned the right way round here.
function swapped(picture) {
  const sheet = document.createElement("canvas");
  sheet.width = picture.naturalWidth;
  sheet.height = picture.naturalHeight;
  const ink = sheet.getContext("2d", { willReadFrequently: true });
  ink.drawImage(picture, 0, 0);
  const pixels = ink.getImageData(0, 0, sheet.width, sheet.height);
  const d = pixels.data;
  for (let i = 0; i < d.length; i += 4) {
    const r = d[i];
    d[i] = d[i + 2];
    d[i + 2] = r;
  }
  ink.putImageData(pixels, 0, 0);
  return sheet;
}

function drawLive() {
  if (!live.open) return;
  const cam = $("#liveCam");
  const ratio = Math.min(devicePixelRatio || 1, 2);
  cam.width = cam.clientWidth * ratio;
  cam.height = cam.clientHeight * ratio;
  const ink = cam.getContext("2d");
  ink.fillStyle = "#05060a";
  ink.fillRect(0, 0, cam.width, cam.height);

  if (live.picture) {
    const s = Math.min(cam.width / live.picture.width, cam.height / live.picture.height);
    const w = live.picture.width * s;
    const h = live.picture.height * s;
    ink.drawImage(live.picture, (cam.width - w) / 2, (cam.height - h) / 2, w, h);
  }
}

async function tell(how) {
  try {
    return await api("/api/finish", { how });
  } catch (error) {
    alert(`Could not ${how === "finish" ? "return home" : how}: ${error.message}`);
    return null;
  }
}

$("#liveCard").addEventListener("click", openMission);
$("#dashMission").addEventListener("click", openMission);

$("#livePause").addEventListener("click", async () => {
  const how = live.paused ? "resume" : "pause";
  const got = await tell(how);
  if (got?.asked === how) {
    live.paused = how === "pause";
    live.asked = live.paused;          // shown at once; the flight confirms within a second or two
  }
  showLive();
  drawLiveMap();
});

$("#liveHome").addEventListener("click", async () => {
  if (!await askUser("Return home?", "The drone stops scanning and flies back to its dock.\n"
    + "The map is made from what it has seen so far.", "Return home", false)) return;
  const got = await tell("finish");
  live.finishing = got?.asked === "finish";
  live.paused = false;
  showLive();
});

$("#liveCancel").addEventListener("click", async () => {
  if (!await askUser("Cancel this scan?", "The drone stops and nothing from this scan is saved.", "Cancel scan")) return;
  await tell("cancel");
  await poll();
  showLive();
});

$("#liveOpen").addEventListener("click", async () => {
  const job = scanJob();
  if (job?.map_id) go("env", { home: job.house, scan: job.map_id });
  else go("envs");
});

// ---------------------------------------------------------------------------
// The account, and the drone paired to it (web/account.py). The drone is
// simulated: its readings are made up but follow what it is doing; the scan
// times (running for, time left) are real.

const drone = { got: null, me: null, timer: null };
const droneReady = () => !state.server || !!drone.got?.connected;

const span = (s) => {
  s = Math.max(0, Math.round(s));
  if (s < 60) return `${s} s`;
  const m = Math.round(s / 60);
  return m < 60 ? `${m} min` : `${Math.floor(m / 60)} h ${m % 60 ? `${m % 60} min` : ""}`.trim();
};
const clock = (t) => new Date(t * 1000).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
const dayAt = (t) => new Date(t * 1000).toLocaleString([], { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" });
const STAGE_WORDS = { prepare: "Getting ready", fly: "Flying and scanning", build: "Back on its dock, building the 3D map",
                      objects: "Finding objects", maps: "Making the maps", done: "Done" };

async function whoAmI() {
  try {
    const asked = await fetch("/api/me");
    if (asked.status === 401) { location.href = "login.html"; return false; }
    drone.me = await asked.json();
  } catch {
    return true;            // plain files, no server: looking only
  }
  const me = drone.me;
  $("#avatar").textContent = me.name.split(/\s+/).map((w) => w[0]).join("").slice(0, 2).toUpperCase();
  $("#whoName").textContent = me.name;
  $("#whoEmail").textContent = me.email;
  return true;
}

$("#signOut").addEventListener("click", async () => {
  if (!await askUser("Sign out?", "You'll need your email and password to come back in.", "Sign out", false)) return;
  await fetch("/api/logout", { method: "POST" });
  location.href = "login.html";
});

async function pollDrone() {
  if (!state.server) return;
  try {
    drone.got = await api("/api/drone");
  } catch { return; }
  paintDrone();
}

// A computer without the simulator: the maps can be looked at, not made.
// What this computer still lacks to fly and map a scan (the server's
// scan_needs, scan/where.py), or nothing.
function cantScan() {
  return state.habitat === false || state.scanNeeds?.length > 0;
}

function noHabitat() {
  const needs = state.scanNeeds?.length ? state.scanNeeds : ["the Habitat simulator (simulation/README.md)"];
  askUser("Scanning needs a few things set up", "To fly and map a scan, this computer still needs:\n\n"
          + needs.map((n) => `• ${n}`).join("\n")
          + "\n\nYou can still look at every scan, compare them, rename and delete.", "OK", false);
}

function needDrone() {
  note("Connect your drone first: a scan needs it switched on and connected.");
  go("drone");
}

function note(words) {
  const box = $("#droneNote");
  box.textContent = words;
  box.classList.toggle("hidden", !words);
}

const level = (pct) => (pct > 50 ? "good" : pct > 20 ? "mid" : "low");
const fill = (id, frac, cls) => {
  const bar = $(id);
  bar.style.width = `${Math.max(0, Math.min(1, frac)) * 100}%`;
  bar.className = cls || "";
};

// Everywhere the drone shows: the menu, the dashboard, My drone, the mission.
function paintDrone() {
  const d = drone.got;
  const on = !!d?.connected;
  const m = d?.mission;

  // The menu's line.
  if (d && !m) {
    $("#droneStatus").textContent = !d.paired ? "No drone connected" : !on ? "Drone disconnected"
      : d.charging ? `On its dock · charging ${d.battery}%` : `On its dock · ${d.battery}%`;
    $("#droneDot").className = "dot" + (on ? "" : " off");
  }
  $("#navBattery").classList.toggle("hidden", !on);
  if (on) {
    $("#navBattery").textContent = `${d.battery}%`;
    $("#navBattery").className = `navBattery ${level(d.battery)}`;
  }

  // The dashboard's card.
  $("#dashDroneName").textContent = d?.paired ? d.name : "Connect your drone";
  $("#dashDroneWords").textContent = !d ? "Checking…" : !d.paired ? "Pair it once, then start scanning"
    : !on ? `${d.ssid} is disconnected · click to reconnect`
    : m ? `${STAGE_WORDS[m.stage]} · ${m.overdue ? "almost done" : `about ${span(m.left_s)} left`}`
    : `${d.ssid} · ${d.doing}`;
  $("#dashDroneStats").innerHTML = on
    ? `<span class="dstat ${level(d.battery)}">${d.charging ? "⚡ " : ""}${d.battery}%</span>`
      + `<span class="dstat">${d.cpu_temp} °C</span><span class="dstat">CPU ${d.cpu}%</span>`
    : '<span class="go">Connect</span>';

  // The mission screen's chips.
  $("#liveBattery").classList.toggle("hidden", !on || !m);
  $("#liveLeft").classList.toggle("hidden", !m);
  if (m) {
    if (on) {
      $("#liveBattery").textContent = `Battery ${d.battery}%`;
      $("#liveBattery").className = `chipStat ${level(d.battery)}`;
    }
    $("#liveLeft").textContent = m.stage === "done" ? "Done"
      : m.overdue ? "Almost done" : `About ${span(m.left_s)} left`;
  }

  if (state.page === "drone") paintDronePage();
}

function paintDronePage() {
  const d = drone.got;
  if (!d) return;
  const on = d.connected;
  $("#droneConnect").classList.toggle("hidden", on);
  $("#droneBoard").classList.toggle("hidden", !on);
  $("#droneHeadActions").classList.toggle("hidden", !on);

  if (!on) {
    $("#connectNew").classList.toggle("hidden", d.paired);
    $("#connectOff").classList.toggle("hidden", !d.paired);
    $("#droneTitle").textContent = d.paired ? d.name : "My drone";
    $("#droneSub").textContent = d.paired ? `${d.ssid} · paired to your account` : "Connect your drone to start scanning.";
    $("#connectTitle").textContent = d.paired ? `${d.name} is disconnected` : "Connect your drone";
    $("#connectWords").textContent = d.paired
      ? "Make sure it is switched on and near this computer, then reconnect."
      : "Switch the drone on and keep it near this computer. Search for it, or type the SSID printed on the label under it.";
    return;
  }

  note("");
  const m = d.mission;
  $("#droneTitle").textContent = d.name;
  $("#droneSub").textContent = `Paired ${d.paired_at ? dayAt(d.paired_at) : ""} · connected for ${span(Date.now() / 1000 - d.connected_since)}`;
  $("#heroName").textContent = d.name;
  $("#heroSsid").textContent = `${d.ssid} · ${d.where}`;
  const pill = $("#heroPill");
  pill.className = `pill ${m ? (m.stage === "fly" ? "live" : "busy") : d.charging ? "charge" : "ok"}`;
  pill.innerHTML = m ? `${m.stage === "fly" && !m.paused ? '<span class="pulse"></span>' : ""}${m.paused ? "Paused" : STAGE_WORDS[m.stage]}`
    : d.charging ? "Charging" : "Ready";

  // The mission: how long it has been going, and about how long is left.
  const box = $("#heroMission");
  if (m) {
    const whole = m.running_s + m.left_s;
    const home = homeOf(m.house)?.name || "";
    box.innerHTML = `<div class="mTitle"><b>${escape(m.name)}</b>${home ? ` · ${escape(home)}` : ""}</div>`
      + `<div class="progress"><i style="width:${Math.min(98, (m.running_s / whole) * 100)}%"></i></div>`
      + `<div class="mFacts"><span>Running for <b>${span(m.running_s)}</b></span>`
      + `<span>${m.overdue ? "<b>Almost done</b> · taking longer than usual" : `About <b>${span(m.left_s)}</b> left`}</span>`
      + `<span>Started ${clock(m.started)}${m.overdue ? "" : ` · done around <b>${clock(Date.now() / 1000 + m.left_s)}</b>`}</span></div>`
      + '<button class="primary small" data-go="mission">Watch live</button>';
  } else if (d.last) {
    const l = d.last;
    const home = homeOf(l.house)?.name || "";
    const result = { done: "finished", cancelled: "cancelled", failed: "stopped early" }[l.result] || l.result;
    box.innerHTML = `<div class="mTitle dim">Last scan</div><div><b>${escape(l.name)}</b>${home ? ` · ${escape(home)}` : ""} — ${result}`
      + `, took ${span(l.ended - l.started)}</div><small class="dim">${dayAt(l.started)} to ${clock(l.ended)}</small>`;
  } else {
    box.innerHTML = '<div class="dim">No scans yet with this drone.</div><button class="primary small" data-go="new">Start a scan</button>';
  }

  // Battery.
  $("#batPct").textContent = `${d.battery}%`;
  fill("#batFill", d.battery / 100, level(d.battery));
  $("#batBolt").classList.toggle("hidden", !d.charging);
  $("#batWords").textContent = d.charging
    ? (d.full_in_min > 0 ? `Charging on its dock · full in about ${span(d.full_in_min * 60)}` : "Charging · nearly full")
    : m && m.stage === "fly" ? `About ${span(d.battery_minutes * 60)} of flying left`
    : `Enough for about ${span(d.battery_minutes * 60)} of scanning`;

  // Processor.
  $("#cpuPct").textContent = `${d.cpu}%`;
  fill("#cpuBar", d.cpu / 100, d.cpu > 85 ? "low" : d.cpu > 60 ? "mid" : "good");
  $("#cpuWords").textContent = `${d.hardware.computer} · ${m?.stage === "fly" ? "cameras, lidar and the map" : "idle"}`;

  // Temperatures: the Pi slows itself down at 85 °C; a battery should stay under 45 °C.
  $("#cpuTemp").textContent = `${d.cpu_temp} °C`;
  $("#batTemp").textContent = `${d.battery_temp} °C`;
  fill("#cpuTempBar", (d.cpu_temp - 25) / 60, d.cpu_temp > 80 ? "low" : d.cpu_temp > 70 ? "mid" : "good");
  fill("#batTempBar", (d.battery_temp - 15) / 30, d.battery_temp > 42 ? "low" : d.battery_temp > 38 ? "mid" : "good");
  $("#tempWords").textContent = d.cpu_temp > 80 ? "Running hot: it slows down at 85 °C"
    : d.battery_temp > 42 ? "Battery warm: let it cool before the next scan" : "All normal";

  // Memory and storage.
  const hw = d.hardware;
  $("#memText").textContent = `${d.memory_used_gb} of ${hw.memory_gb} GB`;
  fill("#memBar", d.memory_used_gb / hw.memory_gb, "good");
  $("#diskText").textContent = `${d.storage_used_gb} of ${hw.storage_gb} GB`;
  fill("#diskBar", d.storage_used_gb / hw.storage_gb, d.storage_used_gb / hw.storage_gb > 0.9 ? "low" : "good");

  // Connection.
  const bars = d.signal > 85 ? 4 : d.signal > 70 ? 3 : d.signal > 50 ? 2 : 1;
  $$("#signalBars i").forEach((b, i) => b.classList.toggle("on", i < bars));
  $("#signalWords").textContent = `${["", "Weak", "Fair", "Good", "Excellent"][bars]} · ${d.signal}%`;
  $("#connWords").textContent = `Wi-Fi ${d.ssid} · connected for ${span(Date.now() / 1000 - d.connected_since)}`;

  // Flights.
  $("#flightCount").textContent = String(d.flights);
  $("#flightWords").textContent = d.flights
    ? `scan${d.flights === 1 ? "" : "s"} with this drone · ${span(d.flown_min * 60)} in the air`
    : "No scans with this drone yet";
}

// Pairing: a search finds drones nearby; or the SSID typed from the label.
async function connectTo(ssid, name) {
  $("#connectError").classList.add("hidden");
  $("#connecting").classList.remove("hidden");
  $("#connectNew").classList.add("hidden");
  $("#connectOff").classList.add("hidden");
  const steps = ["Finding the drone…", "Connecting to its Wi-Fi…", "Pairing it with your account…"];
  let n = 0;
  $("#connectingWords").textContent = steps[0];
  const ticker = setInterval(() => { $("#connectingWords").textContent = steps[Math.min(++n, steps.length - 1)]; }, 150);
  try {
    const got = await api("/api/drone/connect", { ssid, name });
    clearInterval(ticker);
    $("#connectingWords").textContent = got.paired ? "Paired. Welcome aboard!" : "Connected.";
    await new Promise((r) => setTimeout(r, 300));
  } catch (failure) {
    clearInterval(ticker);
    const box = $("#connectError");
    box.textContent = failure.message.charAt(0).toUpperCase() + failure.message.slice(1) + ".";
    box.classList.remove("hidden");
  }
  $("#connecting").classList.add("hidden");
  await pollDrone();
  paintDronePage();
}

$("#droneSearch").addEventListener("click", async () => {
  const button = $("#droneSearch");
  const box = $("#droneFound");
  button.disabled = true;
  box.innerHTML = '<div class="searching"><span class="spinner"></span>Looking for drones nearby…</div>';
  $(".connectArt").classList.add("searching");
  try {
    const got = await api("/api/drone/nearby");
    box.innerHTML = got.found.length ? "" : '<div class="dim">No drones found. Is it switched on?</div>';
    for (const f of got.found) {
      const row = document.createElement("button");
      row.className = "found";
      const bars = f.signal > 85 ? 4 : f.signal > 70 ? 3 : 2;
      row.innerHTML = `<span class="signal small">${[0, 1, 2, 3].map((i) => `<i class="${i < bars ? "on" : ""}"></i>`).join("")}</span>`
        + `<span class="liveText"><b>${escape(f.ssid)}</b><small>DELTA drone · signal ${f.signal}%</small></span><span class="go">Connect</span>`;
      row.addEventListener("click", () => connectTo(f.ssid, $("#droneNameIn").value));
      box.appendChild(row);
    }
  } catch (failure) {
    box.innerHTML = `<div class="error">${escape(failure.message)}</div>`;
  }
  $(".connectArt").classList.remove("searching");
  button.disabled = false;
});

$("#connectForm").addEventListener("submit", (event) => {
  event.preventDefault();
  const ssid = $("#ssid").value.trim();
  if (!ssid) {
    $("#connectError").textContent = "Type the SSID from the label under your drone.";
    $("#connectError").classList.remove("hidden");
    return;
  }
  connectTo(ssid, $("#droneNameIn").value);
});

$("#droneReconnect").addEventListener("click", () => connectTo(drone.got.ssid));

$("#droneForget").addEventListener("click", async () => {
  const d = drone.got;
  if (!await askUser(`Forget ${d.name}?`, `${d.ssid} is unpaired from your account. To use it again you'll pair it again, `
                     + "or someone else can pair it to theirs. Your homes and scans stay.", "Forget drone")) return;
  await api("/api/drone/forget", {});
  await pollDrone();
});

$("#droneDisconnect").addEventListener("click", async () => {
  const d = drone.got;
  const out = !!d.mission;
  if (!await askUser(`Disconnect from ${d.name}?`, out
    ? "It is scanning right now: it carries on and comes home by itself, but you won't see it until you reconnect."
    : "It stays paired to your account; reconnect any time. You can't start a scan while it is disconnected.",
                     "Disconnect", false)) return;
  await api("/api/drone/disconnect", {});
  await pollDrone();
});

$("#droneRename").addEventListener("click", () => {
  $("#droneNameEdit").value = drone.got?.name || "";
  $("#droneNameDialog").showModal();
});

$("#droneNameDialog").addEventListener("close", async () => {
  if ($("#droneNameDialog").returnValue !== "go") return;
  await api("/api/drone/rename", { name: $("#droneNameEdit").value });
  await pollDrone();
});

// ---------------------------------------------------------------------------
// The Simulator, in the menu or a window of its own

$("#simWindow").addEventListener("click", () => {
  window.open("sim.html", "delta-simulator", "popup,width=1400,height=900");
});

// ---------------------------------------------------------------------------

async function start() {
  if (!await whoAmI()) return;
  requestAnimationFrame(frame);
  await loadHomes();
  await pollDrone();

  const asked = new URLSearchParams(location.search);
  if (asked.get("home")) await go("env", { home: asked.get("home"), scan: asked.get("scan") });
  else if (scanJob() && state.running?.alive) openMission();
  else if (state.server && !drone.got?.paired) go("drone");     // first time: pair the drone
  else go("dash");

  if (state.server) {
    setInterval(() => { if (state.page !== "mission") poll(); }, 3000);
    setInterval(pollDrone, 3000);
  }
}

start();
