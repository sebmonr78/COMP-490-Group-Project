// DELTA Simulator: the world the drone flies in (the examiner's side, never
// the drone's). Pick a house, move its furniture, save the layout scans fly
// in, place the dock the drone starts from, and look round it in 3D.
// DELTA Home (home.html) is the other window: its scans fly here.
//
// The furniture editor is the House lab's (lab.js): Habitat's own pictures
// from above, each piece drawn where it now stands.

import { COLOURS, NAMES } from "./things.js";

const $ = (q) => document.querySelector(q);
const canvas = $("#plan");
const ink = canvas.getContext("2d");

const sim = {
  houses: [],
  docks: {},
  house: null,
  plan: null,
  picture: null,
  sprites: {},
  images: {},
  catalogue: [],
  version: "",           // the layout open in the editor
  start: [],
  objects: [],
  undo: [],
  picked: null,
  placing: null,
  scale: 1,
  at: [0, 0],
  mode: "furniture",
  dock: null,            // as saved: {xy, heading}
  newDock: null,         // as being placed
  running: null,
};

async function api(path, body) {
  const answer = await fetch(path, body === undefined ? undefined : {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  });
  const got = await answer.json().catch(() => ({}));
  if (!answer.ok || got.error) throw new Error(got.error || answer.statusText);
  return got;
}

const escape = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const layoutName = (v) => (v.id ? v.name : "Original");
const when = (t) => (t ? new Date(t).toLocaleString([], { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" }) : "");

let toastTimer = 0;
function toast(words, bad = false) {
  const box = $("#toast");
  box.textContent = words;
  box.className = "toast" + (bad ? " bad" : "");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => box.classList.add("hidden"), bad ? 8000 : 4500);
}

function image(src) {
  return new Promise((done, fail) => {
    const picture = new Image();
    picture.onload = () => done(picture);
    picture.onerror = fail;
    picture.src = src;
  });
}

// ---------------------------------------------------------------------------
// Houses and layouts

async function refresh() {
  const got = await api("/api/state");
  sim.houses = got.houses.houses;
  sim.docks = got.docks || {};
  showDrone(got);
  return got;
}

function fillHouses() {
  $("#housePick").innerHTML = sim.houses.map((h) => `<option value="${h.id}">${escape(h.name)}</option>`).join("");
  if (sim.house) $("#housePick").value = sim.house.id;
}

const inUse = () => sim.house.current ?? sim.house.versions[sim.house.versions.length - 1].id;

function fillLayouts() {
  const list = $("#layoutList");
  list.innerHTML = "";
  const current = inUse();

  for (const v of sim.house.versions.slice().reverse()) {
    const row = document.createElement("div");
    row.className = "scan layout" + (v.id === sim.version ? " on" : "");
    const using = v.id === current;
    row.innerHTML = `<div class="thumb" style="background-image:url('data/lab/${sim.house.scene}/${v.id ? `photo__${v.id}` : "photo"}.png')"></div>`
      + `<div class="words"><div class="name">${escape(layoutName(v))}</div>`
      + `<div class="meta">${v.saved ? when(v.saved) : "As the house came"}${using ? '<span class="badge">Scans fly in this</span>' : ""}</div>`
      + (using ? "" : '<button class="use small">Use for scans</button>') + "</div>";
    row.addEventListener("click", async (event) => {
      if (event.target.closest(".use")) return useLayout(v.id);
      if (v.id === sim.version) return;
      if (edited() && !confirm("Leave this layout? Your changes are not saved.")) return;
      await openLayout(v.id);
    });
    list.appendChild(row);
  }
}

async function useLayout(id) {
  try {
    await api("/api/current", { house: sim.house.id, version: id });
    await refresh();
    sim.house = sim.houses.find((h) => h.id === sim.house.id);
    fillLayouts();
    showTitle();
    toast(`DELTA Home's next scan flies in "${layoutName(sim.house.versions.find((v) => v.id === id))}".`);
  } catch (error) {
    toast(`Could not change it: ${error.message}`, true);
  }
}

async function openHouse(id) {
  sim.house = sim.houses.find((h) => h.id === id) || sim.houses[0];
  history.replaceState(null, "", `?house=${sim.house.id}`);
  localStorage.setItem("delta-sim-house", sim.house.id);
  fillHouses();

  const scene = sim.house.scene;
  sim.plan = await (await fetch(`data/lab/${scene}/plan.json`)).json();
  sim.picture = await image(`data/lab/${scene}/bare.png`).catch(() => image(`data/lab/${scene}/plan.png`));

  if (!sim.catalogue.length) {
    sim.sprites = await (await fetch("data/lab/sprites/sprites.json")).json().catch(() => ({}));
    sim.catalogue = await (await fetch("data/lab/catalogue.json")).json();
    $("#addPick").innerHTML = sim.catalogue.map((c, n) =>
      `<option value="${n}">${escape(cap(NAMES[c.kind] || c.category.replace(/_/g, " ")))} — ${c.size[0]} × ${c.size[1]} m</option>`).join("");
  }

  sim.dock = sim.docks[sim.house.id];
  sim.newDock = null;
  dockButtons();
  await openLayout(inUse());
  fit();
}

const cap = (s) => s.charAt(0).toUpperCase() + s.slice(1);

async function openLayout(id) {
  const file = id ? `objects__${id}.json` : "objects.json";
  sim.version = id;
  sim.start = await (await fetch(`data/lab/${sim.house.scene}/${file}`)).json();
  sim.objects = sim.start.map((o) => ({ ...o, corners: o.corners.map((c) => c.slice()) }));
  sim.undo = [];
  sim.picked = null;
  sim.placing = null;
  fillLayouts();
  changed();
  sendLive();
}

function showTitle() {
  const v = sim.house.versions.find((x) => x.id === sim.version);
  $("#layoutTitle").textContent = `${sim.house.name} · ${layoutName(v || { id: "" })}${edited() ? " — edited" : ""}`;
  $("#layoutMore").textContent = edited() ? "Save the layout to fly a scan in it"
    : sim.version === inUse() ? "DELTA Home's scans fly in this layout" : "Scans fly in another layout";
}

// ---------------------------------------------------------------------------
// The picture: Habitat's from above, every piece where it now stands

let redraw = 0;
function spriteOf(key) {
  const facts = sim.sprites[key];
  if (!facts) return null;
  if (facts.none) return "none";
  if (!sim.images[key]) {
    sim.images[key] = { ready: false };
    image(`data/lab/sprites/${key}.png`).then((picture) => {
      const flat = document.createElement("canvas");
      flat.width = picture.width;
      flat.height = picture.height;
      const pen = flat.getContext("2d");
      pen.drawImage(picture, 0, 0);
      const all = pen.getImageData(0, 0, picture.width, picture.height).data;
      const { w, h } = facts;
      const colour = new Uint8ClampedArray(w * h * 3);
      const high = new Uint8Array(w * h);
      for (let v = 0; v < h; v++) {
        for (let u = 0; u < w; u++) {
          const from = (v * 2 * w + u) * 4;
          const to = v * w + u;
          colour.set(all.subarray(from, from + 3), to * 3);
          high[to] = all[(v * 2 * w + w + u) * 4];
        }
      }
      sim.images[key] = { ready: true, w, h, colour, high, k: facts.pixel / sim.plan.pixel };
      cancelAnimationFrame(redraw);
      redraw = requestAnimationFrame(draw);
    }).catch(() => { sim.images[key] = { ready: false, failed: true }; });
  }
  return sim.images[key].ready ? sim.images[key] : null;
}

const frame = { canvas: document.createElement("canvas"), bare: null };

function compose() {
  const [W, H] = sim.plan.size;
  if (frame.canvas.width !== W || frame.canvas.height !== H || frame.for !== sim.picture) {
    frame.canvas.width = W;
    frame.canvas.height = H;
    const pen = frame.canvas.getContext("2d");
    pen.drawImage(sim.picture, 0, 0);
    frame.bare = pen.getImageData(0, 0, W, H);
    frame.for = sim.picture;
  }

  const out = new ImageData(new Uint8ClampedArray(frame.bare.data), W, H);
  const px4 = out.data;
  const top = new Uint8Array(W * H);
  const order = sim.objects.slice().sort((a, b) => (a.bottom ?? 0) - (b.bottom ?? 0));

  for (const o of order) {
    const s = spriteOf(o.sprite);
    o.shown = s === "none" ? "none" : s ? "picture" : "";
    if (!s || s === "none") continue;

    const [cx, cy] = px([o.x, o.y]);
    const a = (-((o.yaw || 0) + (o.turn || 0)) * Math.PI) / 180;
    const cos = Math.cos(a);
    const sin = Math.sin(a);
    const reach = (Math.hypot(s.w, s.h) / 2) * s.k + 1;
    const x0 = Math.max(0, Math.floor(cx - reach));
    const x1 = Math.min(W - 1, Math.ceil(cx + reach));
    const y0 = Math.max(0, Math.floor(cy - reach));
    const y1 = Math.min(H - 1, Math.ceil(cy + reach));
    const mu = s.w / 2 - 0.5;
    const mv = s.h / 2 - 0.5;

    for (let y = y0; y <= y1; y++) {
      for (let x = x0; x <= x1; x++) {
        const dx = (x - cx) / s.k;
        const dy = (y - cy) / s.k;
        const u = Math.round(dx * cos + dy * sin + mu);
        const v = Math.round(-dx * sin + dy * cos + mv);
        if (u < 0 || v < 0 || u >= s.w || v >= s.h) continue;
        const at = v * s.w + u;
        const z = s.high[at];
        const here = y * W + x;
        if (z === 0 || z < top[here]) continue;
        top[here] = z;
        px4[here * 4] = s.colour[at * 3];
        px4[here * 4 + 1] = s.colour[at * 3 + 1];
        px4[here * 4 + 2] = s.colour[at * 3 + 2];
      }
    }
  }

  frame.canvas.getContext("2d").putImageData(out, 0, 0);
  return frame.canvas;
}

function fit() {
  const box = canvas.getBoundingClientRect();
  canvas.width = Math.round(box.width * devicePixelRatio);
  canvas.height = Math.round(box.height * devicePixelRatio);
  if (!sim.picture) return;
  sim.scale = Math.min(canvas.width / sim.picture.width, canvas.height / sim.picture.height) * 0.94;
  sim.at = [(canvas.width - sim.picture.width * sim.scale) / 2, (canvas.height - sim.picture.height * sim.scale) / 2];
  draw();
}

// Plan metres (x = Habitat x, y = -Habitat z) <-> the picture's pixels.
function px([x, y]) {
  const p = sim.plan;
  return [(x - p.low[0]) / p.pixel, p.size[1] - 1 - (y - p.low[1]) / p.pixel];
}

function metres(clientX, clientY) {
  const box = canvas.getBoundingClientRect();
  const sx = ((clientX - box.left) * devicePixelRatio - sim.at[0]) / sim.scale;
  const sy = ((clientY - box.top) * devicePixelRatio - sim.at[1]) / sim.scale;
  const p = sim.plan;
  return [p.low[0] + sx * p.pixel, p.low[1] + (p.size[1] - 1 - sy) * p.pixel];
}

function colour(o, alpha) {
  const c = COLOURS[o.kind];
  return c ? `rgba(${c[0]}, ${c[1]}, ${c[2]}, ${alpha})` : `rgba(120, 126, 140, ${alpha * 0.8})`;
}

function draw() {
  ink.setTransform(1, 0, 0, 1, 0, 0);
  ink.fillStyle = "#0b0d12";
  ink.fillRect(0, 0, canvas.width, canvas.height);
  if (!sim.picture || !sim.plan) return;

  ink.setTransform(sim.scale, 0, 0, sim.scale, sim.at[0], sim.at[1]);
  ink.imageSmoothingEnabled = sim.scale < 2;
  ink.drawImage(compose(), 0, 0);
  const line = devicePixelRatio / sim.scale;
  const furniture = sim.mode === "furniture";

  for (const o of sim.objects) {
    const pts = o.corners.map(px);
    ink.beginPath();
    pts.forEach((q, n) => (n ? ink.lineTo(...q) : ink.moveTo(...q)));
    ink.closePath();

    if (!o.shown) {
      ink.fillStyle = colour(o, 0.4);
      ink.fill();
    }

    if (furniture && o === sim.picked) {
      ink.lineWidth = 2.5 * line;
      ink.strokeStyle = "#fff";
      ink.stroke();
    }

    if (furniture && (o.added || o.moved)) {
      ink.fillStyle = o.added ? "#2eaa5a" : "#19b39b";
      const [cx, cy] = px([o.x, o.y]);
      ink.beginPath();
      ink.arc(cx, cy, 4 * line, 0, Math.PI * 2);
      ink.fill();
    }
  }

  // The rooms by name, faint, so the house reads at a glance.
  ink.font = `600 ${11 * line}px Inter, Segoe UI, sans-serif`;
  ink.textAlign = "center";
  ink.textBaseline = "middle";
  for (const room of sim.plan.rooms) {
    const xs = room.outline.map(px);
    const mid = xs.reduce((m, q) => [m[0] + q[0] / xs.length, m[1] + q[1] / xs.length], [0, 0]);
    const wide = ink.measureText(room.name).width + 12 * line;
    ink.fillStyle = "rgba(11, 13, 18, 0.55)";
    ink.beginPath();
    ink.roundRect(mid[0] - wide / 2, mid[1] - 9 * line, wide, 18 * line, 5 * line);
    ink.fill();
    ink.fillStyle = "rgba(255, 255, 255, 0.9)";
    ink.fillText(room.name, mid[0], mid[1]);
  }
  ink.textAlign = "start";
  ink.textBaseline = "alphabetic";

  drawDock(line);
}

// The dock: a pad the size of the drone's 45 cm cage, an arrow the way the
// drone faces. Heading 0 faces up the plan (Habitat -z); positive turns left.
function drawDock(line) {
  const dock = sim.newDock || sim.dock;
  if (!dock) return;

  const [cx, cy] = px(dock.xy);
  const r = 0.3 / sim.plan.pixel;
  const h = dock.heading || 0;
  const ahead = [-Math.sin(h), -Math.cos(h)];          // in the picture: y down
  const moving = !!sim.newDock;

  ink.fillStyle = moving ? "rgba(25, 179, 155, 0.35)" : "rgba(46, 170, 90, 0.3)";
  ink.strokeStyle = moving ? "#19b39b" : "#2eaa5a";
  ink.lineWidth = 2.5 * line;
  ink.beginPath();
  ink.arc(cx, cy, r, 0, Math.PI * 2);
  ink.fill();
  ink.stroke();

  const tip = [cx + ahead[0] * r * 2.2, cy + ahead[1] * r * 2.2];
  const side = [-ahead[1], ahead[0]];
  ink.fillStyle = ink.strokeStyle;
  ink.beginPath();
  ink.moveTo(...tip);
  ink.lineTo(cx + ahead[0] * r * 1.1 + side[0] * r * 0.55, cy + ahead[1] * r * 1.1 + side[1] * r * 0.55);
  ink.lineTo(cx + ahead[0] * r * 1.1 - side[0] * r * 0.55, cy + ahead[1] * r * 1.1 - side[1] * r * 0.55);
  ink.closePath();
  ink.fill();

  ink.font = `700 ${11 * line}px Inter, Segoe UI, sans-serif`;
  ink.textAlign = "center";
  ink.fillStyle = "#fff";
  ink.fillText("DOCK", cx, cy + r + 14 * line);
  ink.textAlign = "start";
}

// ---------------------------------------------------------------------------
// Editing the furniture

function inside(corners, [x, y]) {
  let hit = false;
  for (let i = 0, j = corners.length - 1; i < corners.length; j = i++) {
    const [xi, yi] = corners[i];
    const [xj, yj] = corners[j];
    if ((yi > y) !== (yj > y) && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) hit = !hit;
  }
  return hit;
}

const hung = (o) => ((o.bottom ?? 0) > 0.9 ? 1 : 0);

function area(corners) {
  let a = 0;
  corners.forEach(([x1, y1], i) => { const [x2, y2] = corners[(i + 1) % corners.length]; a += x1 * y2 - x2 * y1; });
  return Math.abs(a) / 2;
}

function under(spot) {
  const hits = sim.objects.filter((o) => inside(o.corners, spot));
  hits.sort((a, b) => hung(a) - hung(b) || a.small - b.small || area(a.corners) - area(b.corners));
  return hits[0] || null;
}

function remember() {
  sim.undo.push(JSON.stringify(sim.objects));
  if (sim.undo.length > 50) sim.undo.shift();
}

function moveBy(o, dx, dy) {
  o.x += dx;
  o.y += dy;
  o.corners = o.corners.map(([x, y]) => [x + dx, y + dy]);
  if (!o.added) o.moved = true;
}

function turnBy(o, degrees) {
  const a = (degrees * Math.PI) / 180;
  const c = Math.cos(a);
  const s = Math.sin(a);
  o.corners = o.corners.map(([x, y]) => [o.x + (x - o.x) * c - (y - o.y) * s, o.y + (x - o.x) * s + (y - o.y) * c]);
  o.turn = (o.turn || 0) + degrees;
  if (!o.added) o.moved = true;
}

function editList() {
  return sim.objects.map((o) => (o.added
    ? { template: o.template, x: o.x, y: o.y, turn: o.turn || 0 }
    : { i: o.i, x: o.x, y: o.y, turn: o.turn || 0 }));
}

function counts() {
  const kept = sim.objects.filter((o) => o.i !== undefined);
  return { removed: sim.start.length - kept.length, moved: kept.filter((o) => o.moved).length,
           added: sim.objects.filter((o) => o.added).length };
}

const edited = () => { const c = counts(); return c.removed + c.moved + c.added > 0; };

// The 3D view (the simulator window) shows what the editor holds, live.
let liveTimer = 0;
let liveLast = 0;
function sendLive() {
  if (!sim.house) return;
  clearTimeout(liveTimer);
  liveTimer = setTimeout(() => {
    liveLast = Date.now();
    const p = sim.picked;
    fetch("/api/live", {
      method: "POST",
      body: JSON.stringify({ scene: sim.house.scene, base: sim.version, changes: counts(), objects: editList(),
                             picked: p ? { name: p.name, corners: p.corners } : null }),
    }).catch(() => {});
  }, Math.max(0, 120 - (Date.now() - liveLast)));
}

function select(o) {
  sendLive();
  sim.picked = o;
  for (const id of ["#remove", "#turnLeft", "#turnRight"]) $(id).disabled = !o;
  const kind = o && (NAMES[o.kind] || o.kind || o.category.replace(/_/g, " "));
  $("#pickedName").innerHTML = o ? `<b>${escape(cap(kind))}</b> · ${o.top.toFixed(2)} m tall — drag to move, R to turn, Delete to take out`
    : sim.placing ? `Click where the ${escape(sim.placing.category.replace(/_/g, " "))} goes (Esc: never mind)`
    : "Click a piece of furniture to pick it";
  draw();
}

function changed() {
  $("#saveLayout").disabled = !edited();
  $("#undo").disabled = !sim.undo.length;
  showTitle();
  select(sim.picked && sim.objects.includes(sim.picked) ? sim.picked : null);
}

// ---------------------------------------------------------------------------
// Pointer: furniture, the dock, or moving round the picture

let drag = null;

canvas.addEventListener("pointerdown", (event) => {
  canvas.setPointerCapture(event.pointerId);
  const spot = metres(event.clientX, event.clientY);

  if (sim.mode === "dock") {
    sim.newDock = { xy: spot, heading: (sim.newDock || sim.dock)?.heading || 0 };
    drag = { dock: true, from: spot };
    dockButtons();
    draw();
    return;
  }

  if (sim.placing) {
    remember();
    const c = sim.placing;
    const [w, d] = c.size;
    const o = { template: c.template, name: c.name, category: c.category, kind: c.kind, x: spot[0], y: spot[1],
                corners: [[spot[0] - w / 2, spot[1] - d / 2], [spot[0] + w / 2, spot[1] - d / 2],
                          [spot[0] + w / 2, spot[1] + d / 2], [spot[0] - w / 2, spot[1] + d / 2]],
                top: c.height, bottom: 0, small: false, turn: 0, yaw: 0, sprite: c.sprite, added: true };
    sim.objects.push(o);
    sim.placing = null;
    $("#addGo").classList.remove("on");
    canvas.classList.remove("placing");
    changed();
    select(o);
    return;
  }

  const o = under(spot);
  select(o);
  drag = { o, last: [event.clientX, event.clientY], spot, moved: false };
});

canvas.addEventListener("pointermove", (event) => {
  if (!drag) return;

  if (drag.dock) {
    const spot = metres(event.clientX, event.clientY);
    const dx = spot[0] - drag.from[0];
    const dy = spot[1] - drag.from[1];
    if (Math.hypot(dx, dy) > 0.15) sim.newDock.heading = Math.atan2(-dx, dy);
    draw();
    return;
  }

  if (drag.o) {
    const spot = metres(event.clientX, event.clientY);
    if (!drag.moved) { remember(); drag.moved = true; }
    moveBy(drag.o, spot[0] - drag.spot[0], spot[1] - drag.spot[1]);
    drag.spot = spot;
    sendLive();
  } else {
    sim.at[0] += (event.clientX - drag.last[0]) * devicePixelRatio;
    sim.at[1] += (event.clientY - drag.last[1]) * devicePixelRatio;
  }

  drag.last = [event.clientX, event.clientY];
  draw();
});

canvas.addEventListener("pointerup", () => {
  if (drag?.moved) changed();
  drag = null;
});

canvas.addEventListener("wheel", (event) => {
  event.preventDefault();
  const box = canvas.getBoundingClientRect();
  const x = (event.clientX - box.left) * devicePixelRatio;
  const y = (event.clientY - box.top) * devicePixelRatio;
  const by = event.deltaY < 0 ? 1.15 : 1 / 1.15;
  sim.at = [x - (x - sim.at[0]) * by, y - (y - sim.at[1]) * by];
  sim.scale *= by;
  draw();
}, { passive: false });

function removePicked() {
  if (!sim.picked) return;
  remember();
  sim.objects = sim.objects.filter((o) => o !== sim.picked);
  sim.picked = null;
  changed();
}

function turnPicked(degrees) {
  if (!sim.picked) return;
  remember();
  turnBy(sim.picked, degrees);
  changed();
}

addEventListener("keydown", (event) => {
  if (["INPUT", "SELECT"].includes(event.target.tagName) || sim.mode !== "furniture") return;
  if (event.key === "Delete" || event.key === "Backspace") removePicked();
  if (event.key === "r" || event.key === "R") turnPicked(event.shiftKey ? -15 : 15);
  if (event.key === "Escape") {
    sim.placing = null;
    $("#addGo").classList.remove("on");
    canvas.classList.remove("placing");
    select(null);
  }
});

$("#remove").addEventListener("click", removePicked);
$("#turnLeft").addEventListener("click", () => turnPicked(15));
$("#turnRight").addEventListener("click", () => turnPicked(-15));
$("#undo").addEventListener("click", () => {
  if (!sim.undo.length) return;
  sim.objects = JSON.parse(sim.undo.pop());
  sim.picked = null;
  changed();
  sendLive();
});
$("#addGo").addEventListener("click", () => {
  sim.placing = sim.catalogue[Number($("#addPick").value)];
  $("#addGo").classList.add("on");
  canvas.classList.add("placing");
  select(null);
});

// ---------------------------------------------------------------------------
// Modes, the dock

function setMode(mode) {
  sim.mode = mode;
  $("#modes").querySelectorAll("button").forEach((b) => b.classList.toggle("on", b.dataset.mode === mode));
  $("#furnitureTools").classList.toggle("hidden", mode !== "furniture");
  $("#dockTools").classList.toggle("hidden", mode !== "dock");
  $("#planNote").textContent = mode === "dock" ? "Scroll to zoom"
    : "Drag a piece to move it · drag the floor to move around · scroll to zoom";
  sim.placing = null;
  $("#addGo").classList.remove("on");
  canvas.classList.toggle("placing", mode === "dock");
  dockButtons();
  draw();
}

function dockButtons() {
  $("#dockSave").disabled = !sim.newDock;
  $("#dockReset").disabled = !sim.newDock;
  const last = lastScanDock();
  $("#dockLast").disabled = !last || sameDock(last, sim.newDock || sim.dock);
}

// Where this home's newest scan took off (the drone stands ON its dock). With
// the dock there, a room or area is rescanned into that scan; anywhere else,
// the next scan has to be the whole home.
function lastScanDock() {
  const flown = (sim.house?.maps || []).filter((m) => m.dock?.on_dock);
  flown.sort((a, b) => b.when.localeCompare(a.when));
  return flown[0]?.dock || null;
}

function sameDock(a, b) {
  if (!a || !b) return false;
  const turn = Math.abs(Math.atan2(Math.sin(a.heading - b.heading), Math.cos(a.heading - b.heading)));
  return Math.hypot(a.xy[0] - b.xy[0], a.xy[1] - b.xy[1]) <= 0.05 && turn <= 0.03;
}

$("#dockLast").addEventListener("click", () => {
  const last = lastScanDock();
  if (!last) return;
  sim.newDock = { xy: [...last.xy], heading: last.heading };
  dockButtons();
  draw();
  toast("Here is where the last scan started. Save dock to keep it there.");
});

$("#modes").addEventListener("click", (event) => {
  const b = event.target.closest("[data-mode]");
  if (b) setMode(b.dataset.mode);
});

$("#dockReset").addEventListener("click", () => {
  sim.newDock = null;
  dockButtons();
  draw();
});

$("#dockSave").addEventListener("click", async () => {
  const dock = sim.newDock;
  const inHouse = sim.plan.rooms.some((room) => inside(room.outline, dock.xy));
  if (!inHouse && !confirm("That spot is not inside any room. Put the dock there anyway?")) return;

  try {
    sim.dock = await api("/api/dock", { house: sim.house.id, xy: dock.xy, heading: dock.heading });
    sim.newDock = null;
    dockButtons();
    draw();
    toast(!sim.house.maps.length ? "Dock saved. The drone starts here from now on."
      : sameDock(lastScanDock(), sim.dock) ? "Dock saved where the last scan started: rooms and areas can be rescanned."
      : "Dock saved. The drone starts here from now on (its next scan should be the whole home).");
  } catch (error) {
    toast(`Could not save the dock: ${error.message}`, true);
  }
});

// ---------------------------------------------------------------------------
// Saving a layout

$("#saveLayout").addEventListener("click", () => {
  const c = counts();
  $("#saveWhat").textContent = [c.moved && `${c.moved} moved`, c.removed && `${c.removed} taken out`,
                                c.added && `${c.added} added`].filter(Boolean).join(" · ");
  $("#layoutName").value = "";
  $("#useNow").checked = true;
  $("#saveDialog").returnValue = "";
  $("#saveDialog").showModal();
});

$("#saveDialog").addEventListener("close", async () => {
  if ($("#saveDialog").returnValue !== "go") return;
  const name = $("#layoutName").value.trim();
  if (!name) return;
  $("#saveLayout").disabled = true;

  try {
    const made = await api("/api/save", { house: sim.house.id,
                                          edit: { base: sim.version, name, changes: counts(), objects: editList() } });
    if ($("#useNow").checked) await api("/api/current", { house: sim.house.id, version: made.id });
    await refresh();
    sim.house = sim.houses.find((h) => h.id === sim.house.id);
    await openLayout(made.id);
    toast($("#useNow").checked ? `Saved "${made.name}". DELTA Home's next scan flies in it.` : `Saved "${made.name}".`);
  } catch (error) {
    toast(`Could not save: ${error.message}`, true);
    $("#saveLayout").disabled = false;
  }
});

// ---------------------------------------------------------------------------
// The 3D view: the simulator window itself, the drone on its dock

$("#open3d").addEventListener("click", async () => {
  try {
    sendLive();
    await api("/api/open", { house: sim.house.id, version: sim.version });
    toast("The 3D view is opening (about 20 s). Fly the drone round with the keys; what you move here moves there.");
    setTimeout(poll, 1500);
  } catch (error) {
    toast(/already|DELTA run/.test(error.message) ? "The simulator is busy (a scan or the 3D view is running)."
                                                 : error.message, true);
  }
});

// ---------------------------------------------------------------------------
// Adding a house

$("#addHouse").addEventListener("click", async () => {
  $("#houseError").classList.add("hidden");
  const got = await api("/api/catalogue").catch(() => ({ scenes: [] }));
  $("#scenePick").innerHTML = got.scenes.map((s) => `<option>${s}</option>`).join("");
  $("#houseName").value = `House ${sim.houses.length + 2}`;
  $("#houseDialog").showModal();
});

$("#houseGo").addEventListener("click", async (event) => {
  event.preventDefault();
  try {
    await api("/api/addhouse", { scene: $("#scenePick").value, name: $("#houseName").value.trim() });
    $("#houseDialog").close();
    toast("Preparing the house: a few minutes. It appears in the list when it is ready.");
    poll();
  } catch (error) {
    $("#houseError").textContent = /already|DELTA run/.test(error.message)
      ? "The simulator is busy. Try again when it is free." : error.message;
    $("#houseError").classList.remove("hidden");
  }
});

$("#housePick").addEventListener("change", async (event) => {
  if (edited() && !confirm("Leave this house? Your changes are not saved.")) {
    event.target.value = sim.house.id;
    return;
  }
  await openHouse(event.target.value);
});

// ---------------------------------------------------------------------------
// What the drone is doing

function showDrone(got) {
  const r = got.running;
  const card = $("#droneCard");
  sim.running = r.alive ? r : null;
  const what = r.what || "";
  // Past its flight, a scan leaves the simulator free: the drone is back on
  // its dock and the map is being made, so the 3D view can open beside it.
  const landed = r.alive && what.startsWith("remapping") && LANDED.has(r.job?.step);
  const seeing = !!got.viewer?.alive;
  let state = "Drone at its dock";
  let more = "Ready to scan from DELTA Home";
  card.className = "droneCard";

  if (r.alive && what.startsWith("remapping")) {
    state = landed ? "Making the map" : "Scanning";
    more = seeing ? "3D view open beside it" : landed ? "Back on its dock · View in 3D is free" : "Started from DELTA Home";
    card.className = "droneCard busy";
  } else if (r.alive && what.startsWith("simulator window")) {
    state = "3D view open";
    more = "Close its window to scan";
    card.className = "droneCard sim";
  } else if (r.alive && what.startsWith("adding")) {
    state = "Preparing a house";
    more = r.job?.step ? `Step: ${r.job.step}` : "";
    card.className = "droneCard sim";
  } else if (got.elsewhere?.length) {
    state = "Simulator busy";
    more = "A DELTA run started elsewhere";
    card.className = "droneCard busy";
  }

  $("#droneState").textContent = state;
  $("#droneMore").textContent = more;
  $("#open3d").disabled = got.habitat === false || seeing || (!!r.alive && !landed) || !!got.elsewhere?.length;
  $("#open3d").title = got.habitat === false ? "The 3D view needs the Habitat simulator set up on this computer"
    : seeing ? "The 3D view is open: its window is on your screen"
    : r.alive && !landed ? "The drone is flying in it now: its own window shows it. Free again once it lands."
    : landed ? "The house in the simulator, in 3D, while the map is made (it builds a little slower meanwhile)"
    : "The house in the simulator, in 3D: fly the drone round by hand. What you move here moves there.";
}

const LANDED = new Set(["depth", "export", "set", "train", "web", "greydep", "objects", "splice", "maps", "tidy"]);

let polling = 0;
let lastKnown = "";
async function poll() {
  clearTimeout(polling);
  try {
    const got = await refresh();
    const known = sim.houses.map((h) => `${h.id}:${h.versions.length}:${h.current}`).join(",");
    if (known !== lastKnown) {
      lastKnown = known;
      sim.house = sim.houses.find((h) => h.id === sim.house?.id) || sim.house;
      fillHouses();
      if (sim.house) { fillLayouts(); showTitle(); }
    }
    polling = setTimeout(poll, got.running.alive ? 3000 : 8000);
  } catch {
    polling = setTimeout(poll, 8000);
  }
}

addEventListener("resize", fit);
addEventListener("beforeunload", (event) => { if (edited()) event.preventDefault(); });

(async () => {
  await refresh();
  fillHouses();
  const asked = new URLSearchParams(location.search).get("house") || localStorage.getItem("delta-sim-house");
  await openHouse(sim.houses.some((h) => h.id === asked) ? asked : sim.houses[0].id);
  lastKnown = sim.houses.map((h) => `${h.id}:${h.versions.length}:${h.current}`).join(",");
  poll();
})();
