// The House lab: change a house as the simulator has it, have the drone map
// it again (all of it, or one room), and see what changed between maps.
//
// The left side is the WORLD (the examiner's side): HSSD's own furniture,
// where it really stands, to move, take out or put in -- what a person does
// at home between two flights. The right side is the DRONE's: its maps of
// the house, each with the date it was made, and what changed between two.

import { COLOURS, NAMES } from "./things.js";

const $ = (q) => document.querySelector(q);
const canvas = $("#plan");
const ink = canvas.getContext("2d");

const lab = {
  houses: [],
  house: null,
  plan: null,            // plan.json
  picture: null,         // bare.png: Habitat's own picture from above, no furniture
  sprites: {},           // sprites.json: each piece's picture, as Habitat draws it
  images: {},            // ... loaded on first use
  boxes: false,          // the coloured boxes over the pictures
  catalogue: [],
  version: "",           // the version being edited from
  start: [],             // its objects as loaded
  objects: [],           // as edited
  undo: [],
  picked: null,
  placing: null,         // a catalogue piece waiting for a click
  scale: 1,
  at: [0, 0],
  ticked: [],
  running: null,
};

async function api(path, body) {
  const answer = await fetch(path, body ? { method: "POST", body: JSON.stringify(body) } : undefined);
  const got = await answer.json();
  if (!answer.ok) throw new Error(got.error || answer.statusText);
  return got;
}

// ---------------------------------------------------------------------------
// Houses

async function refresh() {
  const got = await api("/api/state");
  lab.houses = got.houses.houses;
  showStatus(got);
  return got;
}

function houseButtons() {
  const row = $("#houses");
  row.innerHTML = '<span class="label">House</span>';

  for (const house of lab.houses) {
    const button = document.createElement("button");
    button.textContent = house.name;
    button.classList.toggle("on", lab.house?.id === house.id);
    button.addEventListener("click", () => openHouse(house.id));
    row.appendChild(button);
  }
}

function image(src) {
  return new Promise((done, fail) => {
    const picture = new Image();
    picture.onload = () => done(picture);
    picture.onerror = fail;
    picture.src = src;
  });
}

// A piece's picture as pixels (house_lab.photos: colour on the left, height
// on the right), fetched the first time it is drawn. "none": the camera sees
// nothing of it from above (a ceiling light above the cut).
let redraw = 0;
function spriteOf(key) {
  const facts = lab.sprites[key];
  if (!facts) return null;
  if (facts.none) return "none";
  if (!lab.images[key]) {
    lab.images[key] = { ready: false };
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
      lab.images[key] = { ready: true, w, h, colour, high, k: facts.pixel / lab.plan.pixel };
      cancelAnimationFrame(redraw);
      redraw = requestAnimationFrame(draw);
    });
  }
  return lab.images[key].ready ? lab.images[key] : null;
}

// The house as Habitat's camera sees it from above, with every piece where it
// now stands: each pixel shows the highest surface there (a table top over
// the chair seats tucked under it), like the camera's own depth test.
const frame = { canvas: document.createElement("canvas"), bare: null };

function compose() {
  const [W, H] = lab.plan.size;
  if (frame.canvas.width !== W || frame.canvas.height !== H || frame.for !== lab.picture) {
    frame.canvas.width = W;
    frame.canvas.height = H;
    const pen = frame.canvas.getContext("2d");
    pen.drawImage(lab.picture, 0, 0);
    frame.bare = pen.getImageData(0, 0, W, H);
    frame.for = lab.picture;
  }

  const out = new ImageData(new Uint8ClampedArray(frame.bare.data), W, H);
  const px4 = out.data;
  const top = new Uint8Array(W * H);

  // At the same height (to the cm), what stands higher up wins: the hob set
  // into the counter, the rug's edge under the sofa's feet.
  const order = lab.objects.slice().sort((a, b) => (a.bottom ?? 0) - (b.bottom ?? 0));

  for (const o of order) {
    const s = spriteOf(o.sprite);
    o.shown = s === "none" ? "none" : s ? "picture" : "";
    if (!s || s === "none") continue;

    const [cx, cy] = px([o.x, o.y]);
    const a = (-((o.yaw || 0) + (o.turn || 0)) * Math.PI) / 180;   // canvas turn, y down
    const cos = Math.cos(a);
    const sin = Math.sin(a);
    const reach = (Math.hypot(s.w, s.h) / 2) * s.k + 1;
    const x0 = Math.max(0, Math.floor(cx - reach));
    const x1 = Math.min(W - 1, Math.ceil(cx + reach));
    const y0 = Math.max(0, Math.floor(cy - reach));
    const y1 = Math.min(H - 1, Math.ceil(cy + reach));
    const mu = s.w / 2 - 0.5;           // the origin's place in the sprite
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

async function openHouse(id) {
  lab.house = lab.houses.find((h) => h.id === id);
  history.replaceState(null, "", `?house=${id}`);
  houseButtons();
  $("#comparePane").classList.add("hidden");
  $("#editorPane").classList.remove("hidden");
  $("#compareOut").classList.add("hidden");
  $("#mapShow").classList.add("hidden");
  lab.shown = null;

  const scene = lab.house.scene;
  lab.plan = await (await fetch(`data/lab/${scene}/plan.json`)).json();
  lab.picture = await image(`data/lab/${scene}/bare.png`).catch(() => image(`data/lab/${scene}/plan.png`));

  if (!lab.catalogue.length) {
    lab.sprites = await (await fetch("data/lab/sprites/sprites.json")).json().catch(() => ({}));
    lab.catalogue = await (await fetch("data/lab/catalogue.json")).json();
    $("#addPick").innerHTML = lab.catalogue.map((c, n) =>
      `<option value="${n}">${NAMES[c.kind] || c.category} — ${c.name} (${c.size[0]} × ${c.size[1]} m)</option>`).join("");
  }

  fillVersions();
  lab.ticked = [];
  fillMaps();
  await openVersion("");
  fit();
}

function versionName(id) {
  const v = lab.house.versions.find((x) => x.id === id);
  return v ? v.name : id;
}

function fillVersions(keep) {
  const options = lab.house.versions.map((v) =>
    `<option value="${v.id}">${v.name}${v.saved ? " · " + v.saved.replace("T", " ").slice(0, 16) : ""}</option>`).join("");
  $("#versionPick").innerHTML = options;
  $("#remapVersion").innerHTML = options;
  $("#versionPick").value = keep ?? lab.version;
  $("#remapVersion").value = keep ?? lab.version;
}

async function openVersion(id) {
  const file = id ? `objects__${id}.json` : "objects.json";
  lab.version = id;
  lab.start = await (await fetch(`data/lab/${lab.house.scene}/${file}`)).json();
  lab.objects = lab.start.map((o) => ({ ...o, corners: o.corners.map((c) => c.slice()) }));
  lab.undo = [];
  lab.picked = null;
  lab.placing = null;
  $("#versionPick").value = id;
  $("#remapVersion").value = id;
  changed();
}

// ---------------------------------------------------------------------------
// The editor's picture

function fit() {
  const box = canvas.getBoundingClientRect();
  canvas.width = Math.round(box.width * devicePixelRatio);
  canvas.height = Math.round(box.height * devicePixelRatio);
  if (!lab.picture) return;
  lab.scale = Math.min(canvas.width / lab.picture.width, canvas.height / lab.picture.height) * 0.96;
  lab.at = [(canvas.width - lab.picture.width * lab.scale) / 2, (canvas.height - lab.picture.height * lab.scale) / 2];
  draw();
}

// Plan metres <-> the picture's pixels (house_lab.plan: +y up the picture).
function px([x, y]) {
  const p = lab.plan;
  return [(x - p.low[0]) / p.pixel, p.size[1] - 1 - (y - p.low[1]) / p.pixel];
}

function metres(clientX, clientY) {
  const box = canvas.getBoundingClientRect();
  const sx = ((clientX - box.left) * devicePixelRatio - lab.at[0]) / lab.scale;
  const sy = ((clientY - box.top) * devicePixelRatio - lab.at[1]) / lab.scale;
  const p = lab.plan;
  return [p.low[0] + sx * p.pixel, p.low[1] + (p.size[1] - 1 - sy) * p.pixel];
}

function colour(o, alpha) {
  const c = COLOURS[o.kind];
  return c ? `rgba(${c[0]}, ${c[1]}, ${c[2]}, ${alpha})` : `rgba(120, 126, 140, ${alpha * 0.8})`;
}

function draw() {
  ink.setTransform(1, 0, 0, 1, 0, 0);
  ink.fillStyle = "#121318";
  ink.fillRect(0, 0, canvas.width, canvas.height);
  if (!lab.picture) return;

  ink.setTransform(lab.scale, 0, 0, lab.scale, lab.at[0], lab.at[1]);
  ink.imageSmoothingEnabled = lab.scale < 2;
  ink.drawImage(compose(), 0, 0);
  const line = 1 / lab.scale;

  // Over the picture: the coloured boxes if asked for (or for a piece with
  // no picture yet), the picked one's outline, a dot on what was changed.
  for (const o of lab.objects) {
    const pts = o.corners.map(px);
    ink.beginPath();
    pts.forEach((q, n) => (n ? ink.lineTo(...q) : ink.moveTo(...q)));
    ink.closePath();

    if (lab.boxes || !o.shown) {
      const faint = o.small || hung(o);
      const drawn = o.shown === "picture";
      ink.fillStyle = colour(o, faint ? 0.12 : drawn ? 0.3 : 0.45);
      ink.fill();
      ink.lineWidth = line * devicePixelRatio;
      ink.strokeStyle = colour(o, faint ? 0.25 : 0.95);
      ink.stroke();
    }

    if (o === lab.picked) {
      ink.lineWidth = 2.5 * line * devicePixelRatio;
      ink.strokeStyle = "#fff";
      ink.stroke();
    }

    if (o.added || o.moved) {
      ink.fillStyle = o.added ? "#2eaa5a" : "#4f8cf0";
      const [cx, cy] = px([o.x, o.y]);
      ink.beginPath();
      ink.arc(cx, cy, 3.5 * line * devicePixelRatio, 0, Math.PI * 2);
      ink.fill();
    }
  }

  // The house's rooms, as HSSD outlines them (the world's own names), on top.
  ink.font = `${11 * line * devicePixelRatio}px Segoe UI, sans-serif`;
  ink.textAlign = "center";
  ink.textBaseline = "middle";
  for (const room of lab.plan.rooms) {
    const xs = room.outline.map(px);
    const mid = xs.reduce((m, q) => [m[0] + q[0] / xs.length, m[1] + q[1] / xs.length], [0, 0]);
    const wide = ink.measureText(room.name).width + 10 * line * devicePixelRatio;
    const tall = 16 * line * devicePixelRatio;
    ink.fillStyle = "rgba(16, 18, 23, 0.6)";
    ink.fillRect(mid[0] - wide / 2, mid[1] - tall / 2, wide, tall);
    ink.fillStyle = "rgba(255, 255, 255, 0.85)";
    ink.fillText(room.name, mid[0], mid[1]);
  }
  ink.textAlign = "start";
  ink.textBaseline = "alphabetic";
}


// ---------------------------------------------------------------------------
// Editing

function inside(corners, [x, y]) {
  let hit = false;
  for (let i = 0, j = corners.length - 1; i < corners.length; j = i++) {
    const [xi, yi] = corners[i];
    const [xj, yj] = corners[j];
    if ((yi > y) !== (yj > y) && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) hit = !hit;
  }
  return hit;
}

// Hung above the floor (ceiling lamps, wall cabinets, pictures): drawn faint.
function hung(o) {
  return (o.bottom ?? 0) > 0.9 ? 1 : 0;
}

function area(corners) {
  let a = 0;
  corners.forEach(([x1, y1], i) => { const [x2, y2] = corners[(i + 1) % corners.length]; a += x1 * y2 - x2 * y1; });
  return Math.abs(a) / 2;
}

function under(spot) {
  // The smallest footprint under the click: a chair at a table, not the table.
  // Things standing on the floor before lamps and shelves hung above them.
  const hits = lab.objects.filter((o) => inside(o.corners, spot));
  hits.sort((a, b) => hung(a) - hung(b) || a.small - b.small || area(a.corners) - area(b.corners));
  return hits[0] || null;
}

function remember() {
  lab.undo.push(JSON.stringify(lab.objects));
  if (lab.undo.length > 50) lab.undo.shift();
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

// The editor's list as house_lab.save takes it: kept pieces by their index
// in the version they came from, new ones by template.
function editList() {
  return lab.objects.map((o) => (o.added
    ? { template: o.template, x: o.x, y: o.y, turn: o.turn || 0 }
    : { i: o.i, x: o.x, y: o.y, turn: o.turn || 0 }));
}

// The live Habitat window (tools/lab_view.py) shows what the editor holds:
// sent on every change and pick, and every 120 ms while dragging.
let liveTimer = 0;
let liveLast = 0;
function sendLive() {
  if (!lab.house) return;
  clearTimeout(liveTimer);
  liveTimer = setTimeout(() => {
    liveLast = Date.now();
    const p = lab.picked;
    fetch("/api/live", {
      method: "POST",
      body: JSON.stringify({ scene: lab.house.scene, base: lab.version, changes: lab.changes, objects: editList(),
                             picked: p ? { name: p.name, corners: p.corners } : null }),
    }).catch(() => {});
  }, Math.max(0, 120 - (Date.now() - liveLast)));
}

function select(o) {
  sendLive();
  lab.picked = o;
  for (const id of ["#remove", "#turnLeft", "#turnRight"]) $(id).disabled = !o;
  $("#planNote").textContent = o
    ? `${o.name} · ${o.category.replace(/_/g, " ")}${o.kind ? " (" + (NAMES[o.kind] || o.kind) + ")" : ""} · `
      + `${o.top.toFixed(2)} m tall — drag to move, R to turn, Delete to take out`
    : lab.placing ? "" : "Click a piece to pick it · drag the plan to move · scroll to zoom";
  draw();
}

function changed() {
  const kept = lab.objects.filter((o) => o.i !== undefined);
  const removed = lab.start.length - kept.length;
  const moved = kept.filter((o) => o.moved).length;
  const added = lab.objects.filter((o) => o.added).length;
  lab.changes = { removed, moved, added };
  const any = removed + moved + added > 0;
  $("#changes").textContent = any ? `${removed} taken out · ${moved} moved or turned · ${added} put in` : "no changes yet";
  $("#saveVersion").disabled = !any;
  $("#undo").disabled = !lab.undo.length;
  select(lab.picked && lab.objects.includes(lab.picked) ? lab.picked : null);
}

let drag = null;

canvas.addEventListener("pointerdown", (event) => {
  canvas.setPointerCapture(event.pointerId);
  const spot = metres(event.clientX, event.clientY);

  if (lab.placing) {
    remember();
    const c = lab.placing;
    const [w, d] = c.size;
    const o = { template: c.template, name: c.name, category: c.category, kind: c.kind, x: spot[0], y: spot[1],
                corners: [[spot[0] - w / 2, spot[1] - d / 2], [spot[0] + w / 2, spot[1] - d / 2],
                          [spot[0] + w / 2, spot[1] + d / 2], [spot[0] - w / 2, spot[1] + d / 2]],
                top: c.height, bottom: 0, small: false, turn: 0, yaw: 0, sprite: c.sprite, added: true };
    lab.objects.push(o);
    lab.placing = null;
    $("#addGo").classList.remove("on");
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

  if (drag.o) {
    const spot = metres(event.clientX, event.clientY);
    if (!drag.moved) { remember(); drag.moved = true; }
    moveBy(drag.o, spot[0] - drag.spot[0], spot[1] - drag.spot[1]);
    drag.spot = spot;
    sendLive();
  } else {
    lab.at[0] += (event.clientX - drag.last[0]) * devicePixelRatio;
    lab.at[1] += (event.clientY - drag.last[1]) * devicePixelRatio;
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
  lab.at = [x - (x - lab.at[0]) * by, y - (y - lab.at[1]) * by];
  lab.scale *= by;
  draw();
}, { passive: false });

function removePicked() {
  if (!lab.picked) return;
  remember();
  lab.objects = lab.objects.filter((o) => o !== lab.picked);
  lab.picked = null;
  changed();
}

function turnPicked(degrees) {
  if (!lab.picked) return;
  remember();
  turnBy(lab.picked, degrees);
  changed();
}

addEventListener("keydown", (event) => {
  if (event.target.tagName === "INPUT") return;
  if (event.key === "Delete" || event.key === "Backspace") removePicked();
  if (event.key === "r" || event.key === "R") turnPicked(event.shiftKey ? -15 : 15);
  if (event.key === "Escape") { lab.placing = null; $("#addGo").classList.remove("on"); select(null); }
});

$("#remove").addEventListener("click", removePicked);
$("#turnLeft").addEventListener("click", () => turnPicked(15));
$("#turnRight").addEventListener("click", () => turnPicked(-15));
$("#undo").addEventListener("click", () => {
  if (!lab.undo.length) return;
  lab.objects = JSON.parse(lab.undo.pop());
  lab.picked = null;
  changed();
});
$("#addGo").addEventListener("click", () => {
  lab.placing = lab.catalogue[Number($("#addPick").value)];
  $("#addGo").classList.add("on");
  select(null);
  $("#planNote").textContent = `Click where to put the ${lab.placing.category.replace(/_/g, " ")} (Esc: never mind)`;
});
$("#versionPick").addEventListener("change", (event) => openVersion(event.target.value));
$("#boxes").addEventListener("click", () => {
  lab.boxes = !lab.boxes;
  $("#boxes").classList.toggle("on", lab.boxes);
  draw();
});

$("#saveVersion").addEventListener("click", async () => {
  const name = $("#versionName").value.trim() || `${lab.changes.removed} out, ${lab.changes.moved} moved, ${lab.changes.added} in`;
  const edit = {
    base: lab.version,
    name,
    changes: lab.changes,
    objects: editList(),
  };
  $("#saveVersion").disabled = true;

  try {
    const made = await api("/api/save", { house: lab.house.id, edit });
    await refresh();
    lab.house = lab.houses.find((h) => h.id === lab.house.id);
    fillVersions(made.id);
    $("#versionName").value = "";
    await openVersion(made.id);
    note(`Saved "${made.name}". Remap with the drone to see whether it notices.`);
  } catch (error) {
    note(`Could not save: ${error.message}`, true);
    $("#saveVersion").disabled = false;
  }
});

$("#openSim").addEventListener("click", async () => {
  try {
    sendLive();
    await api("/api/open", { house: lab.house.id, version: $("#versionPick").value });
    note("The simulator window is opening (about 20 s): the drone at its dock, fly it round as usual. "
      + "Move things here and they move there. Close it to free the simulator.");
    poll();
  } catch (error) {
    note(error.message, true);
  }
});

// ---------------------------------------------------------------------------
// The drone's maps

function when(text) {
  return text.replace("T", " ").slice(0, 16);
}

function sortedMaps() {
  return lab.house.maps.slice().sort((a, b) => b.when.localeCompare(a.when));
}

function fillMaps() {
  const maps = sortedMaps();
  const table = $("#mapTable");

  table.innerHTML = maps.length ? "" : '<tr><td class="dim">No maps yet.</td></tr>';

  for (const m of maps) {
    const row = document.createElement("tr");
    row.innerHTML = `<td><input type="checkbox" ${lab.ticked.includes(m.id) ? "checked" : ""}></td>`
      + `<td class="when">${when(m.when)}</td><td>${m.scope}<br><span class="dim">house as: ${versionName(m.version)}</span></td>`
      + `<td><a href="index.html?house=${lab.house.id}&map=${encodeURIComponent(m.id)}" target="_blank">open</a></td>`;
    row.classList.toggle("on", lab.shown === m.id);
    row.querySelector("td.when").title = "show what this map holds";
    row.querySelector("td.when").addEventListener("click", () => showMap(m));
    row.querySelector("input").addEventListener("change", (event) => {
      lab.ticked = event.target.checked ? [...lab.ticked, m.id].slice(-2) : lab.ticked.filter((t) => t !== m.id);
      fillMaps();
    });
    table.appendChild(row);
  }

  $("#compareGo").disabled = lab.ticked.length !== 2;
  fillRooms();
}

// One map, shown: its floor plan, and for a room remap the room that was
// flown again (the rest of that map is the older map it was laid into).
async function showMap(m) {
  lab.shown = m.id;
  fillMaps();
  const details = await (await fetch(`data/${m.folder}/map.json`)).json();
  const img = $("#mapShowImg");
  const base = m.base && lab.house.maps.find((b) => b.id === m.base);

  $("#mapShow").classList.remove("hidden");
  $("#mapShowTitle").textContent = `Map of ${when(m.when)}`;
  $("#mapShowFacts").innerHTML = (m.area
    ? `<div><span class="sw o"></span><b>${m.scope.replace("room: ", "")}</b> flown again, with the house as `
      + `${versionName(m.version)}; the dimmed rest was not flown this time (it is the map of ${base ? when(base.when) : m.base}).</div>`
    : `<div>${m.scope}, with the house as ${versionName(m.version)}.</div>`)
    + `<div><a href="index.html?house=${lab.house.id}&map=${encodeURIComponent(m.id)}" target="_blank">`
    + "open it in the viewer (3D, rooms, things)</a></div>";

  img.onload = () => {
    const canvas = $("#mapShowArea");
    canvas.width = img.naturalWidth;
    canvas.height = img.naturalHeight;
    const ink = canvas.getContext("2d");
    ink.clearRect(0, 0, canvas.width, canvas.height);
    if (!m.area || lab.shown !== m.id) return;

    const low = details.bounds[0];
    const pixel = details.pixel ?? 0.0125;
    ink.beginPath();
    ink.rect(0, 0, canvas.width, canvas.height);
    m.area.forEach(([x, y], i) => {
      const px = (x - low[0]) / pixel;
      const py = img.naturalHeight - (y - low[1]) / pixel;
      if (i) ink.lineTo(px, py); else ink.moveTo(px, py);
    });
    ink.closePath();
    ink.fillStyle = "rgba(16, 18, 23, 0.8)";     // the rest of the house: not flown this time
    ink.fill("evenodd");
    ink.setLineDash([18, 10]);
    ink.lineWidth = 6;
    ink.strokeStyle = "#ff8c00";
    ink.stroke();
  };
  img.src = `data/${m.folder}/4_topdown_photo.png?${m.id}`;
}

function baseMap() {
  const maps = sortedMaps();
  return (lab.ticked.length === 1 && maps.find((m) => m.id === lab.ticked[0])) || maps[0];
}

async function fillRooms() {
  const base = baseMap();
  const pick = $("#roomPick");

  if (!base) {
    pick.innerHTML = "<option>no map yet: remap the whole house first</option>";
    $("#remapRoom").disabled = true;
    return;
  }

  const details = await (await fetch(`data/${base.folder}/map.json`)).json();
  const rooms = (details.rooms || []).filter((r) => r.name && r.outline);
  pick.innerHTML = rooms.map((r) => `<option>${r.name}</option>`).join("");
  pick.title = `rooms of the map of ${when(base.when)}`;
  $("#remapRoom").disabled = !rooms.length || !!lab.running;
}

async function remap(scope) {
  const version = $("#remapVersion").value;
  const base = baseMap();
  const room = $("#roomPick").value;
  const what = scope === "house" ? "the whole house (about 40 minutes)" : `${room} (15–20 minutes)`;

  if (!confirm(`Fly the drone over ${what}, with the house as "${versionName(version)}"?\n\n`
    + "The simulator and GPU are busy until it ends: don't start DELTA meanwhile.")) return;

  try {
    await api("/api/remap", { house: lab.house.id, version, scope, base: base?.id, room });
    poll();
  } catch (error) {
    note(error.message, true);
  }
}

$("#remapHouse").addEventListener("click", () => remap("house"));
$("#remapRoom").addEventListener("click", () => remap("room"));

$("#compareGo").addEventListener("click", async () => {
  const maps = sortedMaps().filter((m) => lab.ticked.includes(m.id)).reverse();   // older first
  $("#compareGo").disabled = true;
  $("#compareGo").textContent = "Comparing…";

  try {
    const got = await api("/api/compare", { house: lab.house.id, a: maps[0].id, b: maps[1].id,
      least: Number($("#least").value) });
    const c = await (await fetch(`data/${got.folder}/compare.json`)).json();
    showCompare(c, got.folder, maps);
  } catch (error) {
    note(`Could not compare: ${error.message}`, true);
  }

  $("#compareGo").textContent = "Compare the two ticked";
  $("#compareGo").disabled = lab.ticked.length !== 2;
});

// ---------------------------------------------------------------------------
// The compare, big, in the main view: the newer map's scan from above (or its
// floor plan), the changes over it; for a room remap, the rest of the house
// (not flown again) dimmed.

const look = { canvas: $("#compareCanvas"), under: null, marks: null, area: null, details: null,
               folder: null, c: null, scale: 1, at: [0, 0] };
look.ink = look.canvas.getContext("2d");

function showMain(comparing) {
  $("#comparePane").classList.toggle("hidden", !comparing);
  $("#editorPane").classList.toggle("hidden", comparing);
  if (comparing) fitLook(); else fit();
}

async function openLook(c, folder, before, after) {
  look.c = c;
  look.folder = folder;
  look.area = after.area || null;
  look.details = await (await fetch(`data/${c.after_folder}/map.json`)).json();
  look.marks = await image(`data/${folder}/${c.marks}?${Date.now()}`);
  await loadUnder();
  $("#compareTitle").innerHTML = `<b>${when(before.when)}</b> (${versionName(before.version)}) → `
    + `<b>${when(after.when)}</b> (${versionName(after.version)})`;
  const t = c.totals_m2;
  $("#compareNote").textContent = `missing ${t.gone} m² · new ${t.appeared} m² · changed height `
    + `${t["changed height"]} m² — differences under ${Math.round(c.ignored_under_m * 100)} cm not shown`
    + (look.area ? ` · dimmed: not flown again in ${after.scope.replace("room: ", "")}'s remap` : "");
  showMain(true);
}

async function loadUnder() {
  look.under = await image(`data/${look.c.after_folder}/${$("#compareUnder").value}`);
}

function fitLook() {
  const box = look.canvas.getBoundingClientRect();
  look.canvas.width = Math.round(box.width * devicePixelRatio);
  look.canvas.height = Math.round(box.height * devicePixelRatio);
  if (!look.under) return;
  look.scale = Math.min(look.canvas.width / look.under.width, look.canvas.height / look.under.height) * 0.97;
  look.at = [(look.canvas.width - look.under.width * look.scale) / 2,
             (look.canvas.height - look.under.height * look.scale) / 2];
  drawLook();
}

function drawLook() {
  const { ink: pen, canvas: sheet, under } = look;
  pen.setTransform(1, 0, 0, 1, 0, 0);
  pen.clearRect(0, 0, sheet.width, sheet.height);
  if (!under) return;

  pen.setTransform(look.scale, 0, 0, look.scale, look.at[0], look.at[1]);
  pen.imageSmoothingEnabled = look.scale < 2;
  pen.drawImage(under, 0, 0);

  if (look.area) {
    const low = look.details.bounds[0];
    const pixel = look.details.pixel ?? 0.0125;
    pen.beginPath();
    pen.rect(0, 0, under.width, under.height);
    look.area.forEach(([x, y], i) => {
      const px = (x - low[0]) / pixel;
      const py = under.height - (y - low[1]) / pixel;
      if (i) pen.lineTo(px, py); else pen.moveTo(px, py);
    });
    pen.closePath();
    pen.fillStyle = "rgba(16, 18, 23, 0.85)";
    pen.fill("evenodd");
  }

  pen.drawImage(look.marks, 0, 0);
}

look.canvas.addEventListener("wheel", (event) => {
  event.preventDefault();
  const box = look.canvas.getBoundingClientRect();
  const px = (event.clientX - box.left) * devicePixelRatio;
  const py = (event.clientY - box.top) * devicePixelRatio;
  const k = event.deltaY < 0 ? 1.2 : 1 / 1.2;
  look.at = [px - (px - look.at[0]) * k, py - (py - look.at[1]) * k];
  look.scale *= k;
  drawLook();
}, { passive: false });

look.canvas.addEventListener("pointerdown", (event) => {
  const start = [event.clientX, event.clientY];
  const from = look.at.slice();
  look.canvas.setPointerCapture(event.pointerId);
  const move = (e) => {
    look.at = [from[0] + (e.clientX - start[0]) * devicePixelRatio, from[1] + (e.clientY - start[1]) * devicePixelRatio];
    drawLook();
  };
  const stop = () => {
    look.canvas.removeEventListener("pointermove", move);
    look.canvas.removeEventListener("pointerup", stop);
  };
  look.canvas.addEventListener("pointermove", move);
  look.canvas.addEventListener("pointerup", stop);
});

look.canvas.addEventListener("dblclick", fitLook);
$("#compareBack").addEventListener("click", () => showMain(false));
$("#compareUnder").addEventListener("change", async () => { await loadUnder(); drawLook(); });
addEventListener("resize", () => { if (!$("#comparePane").classList.contains("hidden")) fitLook(); });

function showCompare(c, folder, [before, after]) {
  openLook(c, folder, before, after);
  $("#compareOut").classList.remove("hidden");
  $("#compareImg").src = `data/${folder}/${c.picture}?${Date.now()}`;
  $("#compareImg").title = "click: open it full size";
  $("#compareImg").onclick = () => window.open(`data/${folder}/${c.picture}`, "_blank");
  const t = c.totals_m2;
  const fit = c.lined_up;
  $("#compareFacts").innerHTML =
    `<div><b>${when(before.when)}</b> (${versionName(before.version)}) → <b>${when(after.when)}</b> (${versionName(after.version)})</div>`
    + `<div>Appeared ${t.appeared} m² · gone ${t.gone} m² · changed height ${t["changed height"]} m², `
    + `over ${c.seen_by_both_m2} m² both maps saw</div>`
    + (c.tolerances ? `<div class="dim">Taken as scan noise, not shown: anything under ${Math.round(c.ignored_under_m * 100)} cm `
      + `(patches under ${c.tolerances.smallest_patch_m2} m², edges within ${Math.round(c.tolerances.slack_m * 100)} cm, `
      + `heights within ${Math.round(c.tolerances.height_m * 100)} cm, things within `
      + `${Math.round(c.tolerances.thing_same_m * 100)} cm of where they were)</div>` : "")
    + `<div class="dim">Lined up by their walls: moved ${fit.cm[0]}, ${fit.cm[1]} cm, turned ${fit.degrees}°; `
    + `walls then ${fit.wall_gap_cm} cm apart on average</div>`;

  const th = c.things;
  const name = (x) => NAMES[x.kind] || x.kind;
  const list = (items, say) => (items.length ? `<ul>${items.map(say).join("")}</ul>` : '<div class="dim">none</div>');
  $("#compareThings").innerHTML =
    `<div><b>Things YOLOE found</b>: ${th.same} the same</div>`
    + `<div>Moved</div>${list(th.moved, (m) => `<li>${name(m)} moved ${m.metres} m</li>`)}`
    + `<div>New</div>${list(th.added, (m) => `<li>${name(m)}, ${m.size[0]} × ${m.size[1]} m</li>`)}`
    + `<div>Gone</div>${list(th.removed, (m) => `<li>${name(m)}, ${m.size[0]} × ${m.size[1]} m</li>`)}`
    + `<div class="dim">Big patches: ${c.changes.slice(0, 6).map((p) => `${p.change} ${p.area} m²`).join(" · ") || "none"}</div>`;
}

// ---------------------------------------------------------------------------
// What is running

function note(text, bad) {
  const bar = $("#status");
  bar.className = "status" + (bad ? " failed" : "");
  bar.textContent = text;
  setTimeout(poll, 6000);
}

function showStatus(got) {
  const bar = $("#status");
  const r = got.running;
  lab.running = r.alive ? r : null;

  for (const id of ["#remapHouse", "#remapRoom", "#openSim"]) $(id).disabled = !!lab.running || got.elsewhere.length > 0;

  if (r.alive) {
    const minutes = Math.round((Date.now() / 1000 - r.since) / 60);
    const job = r.job;
    bar.className = "status busy";
    bar.innerHTML = `<span>⏳ ${r.what} — ${job ? "step: " + job.step + " · " : ""}${minutes} min so far`
      + `${job?.lines?.length ? " · " + job.lines[job.lines.length - 1] : ""}</span><button id="stop">Stop</button>`;
    $("#stop").addEventListener("click", async () => {
      if (confirm("Stop it? A half-made map is not kept.")) { await api("/api/stop", {}); poll(); }
    });
  } else if (got.elsewhere.length) {
    bar.className = "status busy";
    bar.textContent = "⏳ A DELTA run is going on this computer (not started here) — remapping waits until it ends.";
  } else if (r.job?.state === "failed") {
    bar.className = "status failed";
    bar.textContent = `The last job failed: ${r.job.lines[r.job.lines.length - 1]}`;
  } else if (r.job?.state === "done") {
    bar.className = "status";
    bar.textContent = `Done: ${r.what}. The new map is in the list.`;
  } else {
    bar.className = "status";
    bar.textContent = "Nothing running.";
  }
}

let polling = null;

async function poll() {
  clearTimeout(polling);
  const got = await refresh();
  if (lab.house) {
    const before = lab.house.maps.length;
    lab.house = lab.houses.find((h) => h.id === lab.house.id);
    if (lab.house.maps.length !== before) fillMaps();
  }
  polling = setTimeout(poll, got.running.alive || got.elsewhere.length ? 5000 : 20000);
}

addEventListener("resize", fit);
window.houseLab = { lab, compose };   // for checking from the console

(async () => {
  await refresh();
  const asked = new URLSearchParams(location.search).get("house");
  await openHouse(lab.houses.some((h) => h.id === asked) ? asked : lab.houses[0].id);
  poll();
})();
