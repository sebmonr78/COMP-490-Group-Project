// DELTA Home: the app for the person whose home it is. Their scans, a new
// one (watched live while the drone flies), find an object or a room, look
// at the map four ways, and see what changed between two scans.
//
// The drawing is the viewer's own (gl, splat, mesh, camera, flat, things);
// this page only decides what is shown. The engineer's views stay in the
// classic viewer (index.html) and the House lab (lab.html).

import { context, multiply } from "./gl.js";
import { Shapes, fetchShape } from "./mesh.js";
import { Splat } from "./splat.js";
import { Camera } from "./camera.js";
import { Flat } from "./flat.js";
import * as T from "./things.js";

const FLAT = { photo: "4_topdown_photo.png", plan: "5_floor_plan.png" };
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

const $ = (s) => document.querySelector(s);
const canvas3d = $("#scene");
const canvas2d = $("#sheet");
const gl = context(canvas3d);
const shapes = new Shapes(gl);
const splat = new Splat(gl);
const flat = new Flat(canvas2d);
let camera = null;

const state = {
  homes: [],
  home: null,
  scan: null,
  folder: null,
  details: null,
  form: "splat",
  loaded: {},
  splatFor: null,
  area: null,            // a room scan: {loop, room}; only it is shown unless `whole`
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
};

// ---------------------------------------------------------------------------
// Small helpers

const when = (m) => new Date(m.when).toLocaleString([], { month: "short", day: "numeric", hour: "numeric",
                                                         minute: "2-digit" });
const day = (m) => new Date(m.when).toLocaleString([], { month: "short", day: "numeric" });
const roomOf = (m) => (m.scope || "").replace("room: ", "");
const isRoom = (m) => (m.scope || "").startsWith("room");
const nameOf = (m) => m.name || (isRoom(m) ? roomOf(m) : "Whole home");
const newestFirst = (home) => home.maps.slice().sort((a, b) => b.when.localeCompare(a.when));
const rgb = (c, a = 1) => `rgba(${c[0]}, ${c[1]}, ${c[2]}, ${a})`;
const m2 = (x) => `${Number(x).toFixed(Number(x) < 10 ? 1 : 0)} m²`;
const metres = (s) => `${s[0].toFixed(1)} × ${s[1].toFixed(1)} m`;
const escape = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

async function api(path, body) {
  const asked = await fetch(path, body === undefined ? {} : {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  });
  const got = await asked.json().catch(() => ({}));
  if (!asked.ok || got.error) throw new Error(got.error || asked.statusText);
  return got;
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

function roomAt(xy) {
  return state.rooms.find((room) => inLoop(edgeOf(room), xy))?.name || "";
}

// ---------------------------------------------------------------------------
// Homes and their scans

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
    $("#newScan").disabled = true;
    $("#newScan").title = "Scanning needs the DELTA server (web/serve.py)";
  }

  $("#homePick").innerHTML = state.homes.map((h) => `<option value="${h.id}">${escape(h.name)}</option>`).join("");
}

async function openHome(id, scanId) {
  const home = state.homes.find((h) => h.id === id) || state.homes.find((h) => h.maps.length) || state.homes[0];
  state.home = home;
  $("#homePick").value = home.id;
  localStorage.setItem("delta-home", home.id);
  closeCompare(false);

  const maps = newestFirst(home);
  $("#empty").classList.toggle("hidden", maps.length > 0);
  $("#compareOpen").disabled = maps.length < 2;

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
      + `<div class="meta">${when(m)}<span class="tag">${isRoom(m) ? "Room" : "Whole home"}</span></div></div>`
      + `<button class="more" title="Rename" aria-label="Rename">`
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
  state.area = scan.area ? { loop: scan.area, room: roomOf(scan) } : null;
  history.replaceState(null, "", `?home=${state.home.id}&scan=${encodeURIComponent(scan.id)}`);
  fillList();

  $("#scanTitle").textContent = nameOf(scan);
  $("#scanWhen").textContent = `${when(scan)} · ${isRoom(scan) ? `${roomOf(scan)} only` : "whole home"}`;
  showAreaChip();

  state.keepView = keep;
  await openMap(scan.folder);
  state.keepView = false;
}

function showAreaChip() {
  $("#areaChip").classList.toggle("hidden", !state.area);
  if (!state.area) return;
  $("#areaText").textContent = state.whole ? "Showing the whole home" : `Only ${state.area.room} was scanned this time`;
  $("#areaToggle").textContent = state.whole ? `Show only ${state.area.room}` : "Show whole home";
}

// ---------------------------------------------------------------------------
// One map: its file, its things and rooms, and a view of it

async function openMap(folder) {
  loading("Opening the scan…");
  state.folder = folder;
  state.loaded = {};
  state.splatFor = null;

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

// A room scan's map is the room laid into the older map: shown alone unless
// the person asks for the whole home.
function keepFlown() {
  const rooms = (state.details.rooms || []).filter((room) => room.name);
  state.rooms = onlyFlown() ? rooms.filter((room) => inLoop(state.area.loop, room.middle ?? middleOf(edgeOf(room))))
                            : rooms;
  const things = onlyFlown() ? state.everyThing.filter((t) => inLoop(state.area.loop, t.xy)) : state.everyThing;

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
    if (inLoop(state.area.loop, [asFloat[i * 8], asFloat[i * 8 + 1]])) {
      kept.set(from.subarray(i * 32, i * 32 + 32), n * 32);
      n++;
    }
  }

  return kept.buffer.slice(0, n * 32);
}

async function offerForms(details, folder) {
  const has = new Set(details.flat || []);
  const scanned = await fetch(`data/${folder}.splat`, { method: "HEAD" }).then((a) => a.ok).catch(() => false);
  const here = { splat: scanned, grey: !!details.counts?.grey, photo: has.has(FLAT.photo), plan: has.has(FLAT.plan) };

  document.querySelectorAll("#views [data-form]").forEach((button) => {
    button.classList.toggle("hidden", !here[button.dataset.form]);
  });

  if (!here[state.form]) state.form = Object.keys(here).find((form) => here[form]) || "photo";
}

async function needSplat() {
  const want = state.folder + (onlyFlown() ? "#room" : "");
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

async function showForm(form) {
  state.form = form;
  document.querySelectorAll("#views [data-form]").forEach((b) => b.classList.toggle("on", b.dataset.form === form));

  const flatName = FLAT[form];
  canvas2d.classList.toggle("hidden", !flatName);
  canvas3d.classList.toggle("hidden", !!flatName);
  size();

  $("#hint").textContent = flatName ? "Drag to move · Scroll to zoom"
                                    : "Drag to turn · Right-drag to move · Scroll to zoom";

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
    if (canvas.width !== wide || canvas.height !== tall) {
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
  return state.query ? state.matches.filter((r) => r.type === "thing").map((r) => r.item) : [];
}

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

  if (!camera || !canvas3d.clientWidth || FLAT[state.form] || !state.details) return;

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
}

function toPixel(xy) {
  const low = state.details.bounds[0];
  const pixel = state.details.pixel ?? 0.0125;
  return [(xy[0] - low[0]) / pixel, flat.picture.height - (xy[1] - low[1]) / pixel];
}

function toMetres([px, py]) {
  const low = state.details.bounds[0];
  const pixel = state.details.pixel ?? 0.0125;
  return [low[0] + px * pixel, low[1] + (flat.picture.height - py) * pixel];
}

function trace(ink, loop) {
  ink.beginPath();
  loop.forEach((corner, i) => {
    const [x, y] = toPixel(corner);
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

flat.overlay = (ink, view) => {
  if (!state.details?.bounds || !flat.picture) return;
  const scale = view.scale;

  if (onlyFlown()) {
    ink.beginPath();
    ink.rect(0, 0, flat.picture.width, flat.picture.height);
    state.area.loop.forEach((corner, i) => {
      const [x, y] = toPixel(corner);
      if (i) ink.lineTo(x, y); else ink.moveTo(x, y);
    });
    ink.closePath();
    ink.fillStyle = "rgba(11, 13, 18, 0.92)";
    ink.fill("evenodd");
  }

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
};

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
  $("#card").classList.toggle("hidden", !p);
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
    const thing = shownThings().find((t) => inLoop(t.corners, spot));
    if (thing) return pick("thing", thing);
    const change = changeLoops().find((c) => inLoop(c.loop, spot));
    if (change) return pick("change", change.patch);
    return state.picked && pick(null, null);
  }

  const box = canvas3d.getBoundingClientRect();
  const ratio = canvas3d.width / box.width;
  const viewProj = multiply(camera.projection(canvas3d.width, canvas3d.height), camera.view());
  const things = shownThings();
  const thing = things.length && T.dotAt(things, viewProj, (event.clientX - box.left) * ratio,
                                         (event.clientY - box.top) * ratio, canvas3d.width, canvas3d.height, 16 * ratio);
  if (thing) return pick("thing", thing === state.picked?.item ? null : thing);
}

// ---------------------------------------------------------------------------
// Controls

document.querySelectorAll("#views [data-form]").forEach((b) => b.addEventListener("click", () => showForm(b.dataset.form)));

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

$("#homePick").addEventListener("change", (event) => openHome(event.target.value));
addEventListener("resize", () => { size(); drawLive(); });

// ---------------------------------------------------------------------------
// Rename

function rename(m) {
  const dialog = $("#renameDialog");
  $("#renameName").value = nameOf(m);
  dialog.returnValue = "";
  dialog.showModal();
  $("#renameName").select();
  dialog.onclose = async () => {
    if (dialog.returnValue === "hide") return hideScan(m);
    const name = $("#renameName").value.trim();
    if (dialog.returnValue !== "go" || !name || name === nameOf(m)) return;
    try {
      await api("/api/rename", { house: state.home.id, map: m.id, name });
      m.name = name;
      fillList();
      if (state.scan?.id === m.id) $("#scanTitle").textContent = name;
      fillCompareChoices();
    } catch (error) {
      alert(`Could not rename: ${error.message}`);
    }
  };
}

async function hideScan(m) {
  if (!confirm(`Remove "${nameOf(m)}" from your scans?`)) return;
  try {
    await api("/api/hide", { house: state.home.id, map: m.id });
    state.home.maps = state.home.maps.filter((x) => x !== m);
    closeCompare(false);
    await openHome(state.home.id, state.scan?.id === m.id ? null : state.scan?.id);
  } catch (error) {
    alert(`Could not remove it: ${error.message}`);
  }
}

// ---------------------------------------------------------------------------
// Compare two scans

function fillCompareChoices() {
  if (!state.home) return;
  const maps = newestFirst(state.home);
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

$("#compareOpen").addEventListener("click", () => {
  fillCompareChoices();
  $("#cmpError").classList.add("hidden");
  $("#compareDialog").showModal();
});

$("#cmpGo").addEventListener("click", async (event) => {
  event.preventDefault();
  const base = state.home.maps.find((m) => m.id === $("#cmpBase").value);
  const other = state.home.maps.find((m) => m.id === $("#cmpOther").value);
  const error = $("#cmpError");

  if (base.id === other.id) {
    error.textContent = "Pick two different scans.";
    error.classList.remove("hidden");
    return;
  }

  $("#cmpGo").disabled = true;
  $("#cmpGo").textContent = "Comparing…";

  try {
    const got = await api("/api/compare", { house: state.home.id, a: base.id, b: other.id, least });
    const data = await (await fetch(`data/${got.folder}/compare.json?${Date.now()}`)).json();
    $("#compareDialog").close();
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
// A new scan

async function roomsToScan() {
  // The rooms the drone knows, from the newest map of this home.
  const newest = newestFirst(state.home)[0];
  if (!newest) return { base: null, rooms: [] };
  const details = await (await fetch(`data/${newest.folder}/map.json`)).json();
  return { base: newest, rooms: (details.rooms || []).filter((r) => r.name).map((r) => r.name) };
}

// Has the dock been moved (in the Simulator) since this scan was flown? A
// room is laid into the scan it came from, so it needs the same dock.
function dockMoved(scan) {
  const now = state.docks?.[state.home.id];
  if (!now || !scan) return false;
  if (scan.dock) {
    const turn = Math.abs(Math.atan2(Math.sin(now.heading - scan.dock.heading), Math.cos(now.heading - scan.dock.heading)));
    return Math.hypot(now.xy[0] - scan.dock.xy[0], now.xy[1] - scan.dock.xy[1]) > 0.05 || turn > 0.03;
  }
  return !!now.placed && now.placed > scan.when;
}

async function openNewScan() {
  if (!state.server) return;
  const dialog = $("#newDialog");
  $("#newError").classList.add("hidden");
  $("#newName").value = "";
  dialog.querySelector('[value="house"]').checked = true;
  $("#roomField").classList.add("hidden");

  // A home never scanned: the drone knows nothing of it, not even its rooms.
  const { base, rooms } = await roomsToScan();
  const fresh = !base;
  const moved = dockMoved(base);
  dialog.dataset.base = base?.id || "";
  $("#newRoom").innerHTML = rooms.map((r) => `<option>${escape(r)}</option>`).join("");
  dialog.querySelector('[value="room"]').disabled = fresh || moved || !rooms.length;
  $("#roomChoice").classList.toggle("off", fresh || moved || !rooms.length);
  $("#roomWhy").textContent = fresh ? "After the first scan" : moved ? "The dock was moved" : "About 15 minutes";
  $("#newIntro").textContent = fresh
    ? "A new home: the drone has never been here, so it flies through all of it and finds the rooms itself."
    : moved ? "The dock was moved since the last scan, so this scan covers the whole home."
    : "The drone takes off from its dock, scans and comes back by itself.";
  dialog.showModal();
}

$("#newScan").addEventListener("click", openNewScan);
$("#emptyScan").addEventListener("click", openNewScan);

$("#newForm").addEventListener("change", () => {
  const room = $("#newForm").querySelector('[name="scope"]:checked').value === "room";
  $("#roomField").classList.toggle("hidden", !room);
});

$("#newGo").addEventListener("click", async (event) => {
  event.preventDefault();
  const dialog = $("#newDialog");
  const name = $("#newName").value.trim();
  const scope = dialog.querySelector('[name="scope"]:checked').value;
  const error = $("#newError");

  if (!name) {
    $("#newName").focus();
    error.textContent = "Give the scan a name.";
    error.classList.remove("hidden");
    return;
  }

  try {
    await api("/api/remap", { house: state.home.id, scope, name,
                              ...(scope === "room" ? { base: dialog.dataset.base, room: $("#newRoom").value } : {}) });
    dialog.close();
    Object.assign(live, { stage: "prepare", failed: false, cancelled: false, finishing: false, message: "",
                          frame: null, picture: null, lidar: null, name });
    live.what = scope === "room" ? `${$("#newRoom").value} · ${state.home.name}` : `Whole home · ${state.home.name}`;
    await poll();
    openLive();
  } catch (failure) {
    error.textContent = /already|DELTA run/.test(failure.message)
      ? "The drone is busy right now. Try again when it is back on its dock." : `Could not start: ${failure.message}`;
    error.classList.remove("hidden");
  }
});

// ---------------------------------------------------------------------------
// Watching a scan: the drone's own camera, its laser all round, and how far along it is

const STAGE = { starting: "prepare", route: "prepare", fly: "fly", depth: "build", export: "build", set: "build",
                train: "build", web: "build", greydep: "build", objects: "objects", splice: "maps", maps: "maps",
                tidy: "maps", done: "done" };
const ORDER = ["prepare", "fly", "build", "objects", "maps", "done"];

const live = { open: false, name: "", what: "", stage: "prepare", frame: null, picture: null, lidar: null,
               timer: null, since: null };

function scanJob() {
  const r = state.running;
  return r?.job && r.what?.startsWith("remapping") ? r.job : null;
}

function noteRunning(got) {
  state.running = got.running;
  const job = scanJob();
  const going = !!(got.running?.alive && job);
  const busy = got.running?.alive || got.elsewhere?.length > 0;

  $("#newScan").disabled = !state.server || busy;
  $("#newScan").title = busy && !going ? "The drone is busy right now" : "";
  $("#liveCard").classList.toggle("hidden", !going || live.open);

  if (!job) return;

  if (got.docks) state.docks = got.docks;
  const ended = job.state === "failed" || job.state === "cancelled";
  const stage = ended ? live.stage : (STAGE[job.step] || live.stage);
  live.stage = job.state === "done" ? "done" : stage;
  live.failed = ended;
  live.cancelled = job.state === "cancelled";
  live.message = job.message || "";
  live.finishing = live.finishing || !!job.lines?.some((line) => line.startsWith("finished early"));
  live.since = got.running.since;
  live.house = job.house;
  if (!live.name) live.name = job.room || "Whole home";

  $("#liveCardName").textContent = live.name;
  $("#liveCardStep").textContent = $(`#steps [data-stage="${live.stage}"] b`)?.textContent || "Scanning";

  // A scan that just finished: its map joins the list.
  if (job.state === "done" && state.seenJob !== job.job + ":done") {
    state.seenJob = job.job + ":done";
    if (got.houses) refreshHomes(got.houses.houses);
  }

  if (live.open) showLive();
}

async function refreshHomes(homes) {
  state.homes = homes;
  state.home = homes.find((h) => h.id === state.home?.id) || state.home;
  if (state.home) {
    fillList();
    $("#compareOpen").disabled = state.home.maps.length < 2;
    $("#empty").classList.toggle("hidden", state.home.maps.length > 0);
    if (!state.scan && state.home.maps.length) openHome(state.home.id);
  }
}

async function poll() {
  if (!state.server) return;
  try {
    noteRunning(await api("/api/state"));
  } catch { /* the server went away; try again next time */ }
}

function openLive() {
  live.open = true;
  $("#livePage").classList.remove("hidden");
  $("#liveCard").classList.add("hidden");
  showLive();
  clearInterval(live.timer);
  live.timer = setInterval(tickLive, 1000);
  tickLive();
}

function closeLive() {
  live.open = false;
  clearInterval(live.timer);
  $("#livePage").classList.add("hidden");
  poll();
}

function showLive() {
  $("#liveName").textContent = live.name;
  $("#liveWhat").textContent = live.what || (live.house ? state.homes.find((h) => h.id === live.house)?.name : "");
  const now = ORDER.indexOf(live.stage);

  $("#steps").querySelectorAll("li").forEach((li, i) => {
    li.className = i < now || live.stage === "done" ? "past" : i === now ? (live.failed ? "failed" : "now") : "";
  });

  const done = live.stage === "done";
  const alive = state.running?.alive && !live.failed;
  const flying = alive && live.stage === "fly";
  $("#liveTag").textContent = done ? "READY" : live.cancelled ? "CANCELLED" : live.failed ? "STOPPED" : "LIVE";
  $("#liveTag").parentElement.classList.toggle("done", done);
  $("#liveStop").textContent = done ? "Open scan" : live.finishing ? "Coming home…" : "Finish now";
  $("#liveStop").disabled = !done && live.finishing;
  $("#liveStop").classList.toggle("hidden", !done && !flying);
  $("#liveCancel").classList.toggle("hidden", done || !alive);
  $("#liveClock").classList.toggle("hidden", done || live.failed);

  const note = live.failed ? (live.message || "The scan stopped before it finished.")
    : done ? "Your scan is ready."
    : live.stage === "prepare" ? "Getting ready to take off…"
    : live.stage === "fly" ? (live.finishing ? "Coming home to the dock.\nThe map will be made from what it saw."
                              : live.picture ? "" : "Taking off…")
    : "The drone is back on its dock.\nNow building your map — you can leave this page, it keeps going.";
  $("#camNote").textContent = note;
  $("#camNote").style.whiteSpace = "pre-line";
}

async function tickLive() {
  const since = live.since ? Math.max(0, Date.now() / 1000 - live.since) : 0;
  if (live.stage !== "done" && !live.failed) {
    $("#liveClock").textContent = `${Math.floor(since / 60)}:${String(Math.floor(since % 60)).padStart(2, "0")}`;
  }

  if (tickLive.n = (tickLive.n || 0) + 1, tickLive.n % 2 === 0) await poll();

  // While it flies, every new picture; after, its last one stays up.
  if (live.stage !== "fly" && live.stage !== "prepare" && live.picture) return;

  try {
    const facts = await api("/api/live");
    if (!facts.frame || facts.frame === live.frame) return;
    live.frame = facts.frame;
    live.lidar = facts.lidar;
    const picture = new Image();
    picture.src = `/api/live.png?f=${facts.frame}`;
    await picture.decode();
    live.picture = swapped(picture);
    showLive();
    drawLive();
  } catch { /* next second */ }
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

  drawRadar();
}

function drawRadar() {
  const radar = $("#radar");
  const ink = radar.getContext("2d");
  const half = radar.width / 2;
  const reach = 6;                                  // metres to the edge
  ink.clearRect(0, 0, radar.width, radar.height);
  radar.classList.toggle("hidden", !live.lidar || live.stage !== "fly");

  ink.strokeStyle = "rgba(255,255,255,0.12)";
  ink.lineWidth = 1.5;
  for (const r of [2, 4, 6]) {
    ink.beginPath();
    ink.arc(half, half, (r / reach) * (half - 6), 0, Math.PI * 2);
    ink.stroke();
  }

  if (live.lidar) {
    ink.fillStyle = "#4fd1ff";
    live.lidar.forEach((range, degree) => {
      if (!range || range > reach) return;
      const a = (degree * Math.PI) / 180;
      const r = (range / reach) * (half - 6);
      ink.fillRect(half - Math.sin(a) * r - 2, half - Math.cos(a) * r - 2, 4, 4);
    });
  }

  // The drone, facing up.
  ink.fillStyle = "#ff4d5e";
  ink.beginPath();
  ink.moveTo(half, half - 11);
  ink.lineTo(half + 8, half + 8);
  ink.lineTo(half, half + 3);
  ink.lineTo(half - 8, half + 8);
  ink.closePath();
  ink.fill();
}

$("#liveCard").addEventListener("click", openLive);
$("#liveHide").addEventListener("click", closeLive);
$("#liveStop").addEventListener("click", async () => {
  const job = scanJob();
  if (live.stage === "done") {
    closeLive();
    if (job?.map_id) {
      if (state.home?.id !== job.house) await openHome(job.house, job.map_id);
      else await openScan(job.map_id);
    }
    return;
  }
  try {
    const got = await api("/api/finish", { how: "finish" });
    live.finishing = got.asked === "finish";
  } catch (error) {
    alert(`Could not finish: ${error.message}`);
  }
  showLive();
});

$("#liveCancel").addEventListener("click", async () => {
  if (!confirm("Cancel this scan? The drone stops and nothing is saved.")) return;
  try {
    await api("/api/finish", { how: "cancel" });
  } catch (error) {
    alert(`Could not cancel: ${error.message}`);
  }
  await poll();
  showLive();
});

// ---------------------------------------------------------------------------

async function start() {
  size();
  requestAnimationFrame(frame);
  await loadHomes();

  const asked = new URLSearchParams(location.search);
  await openHome(asked.get("home") || localStorage.getItem("delta-home") || "h3", asked.get("scan"));

  if (state.server) setInterval(() => { if (!live.open) poll(); }, 3000);
}

start();
