// The viewer: pick a map, pick a form, look at it.

import { context, multiply } from "./gl.js";
import { Shapes, fetchShape } from "./mesh.js";
import { Splat } from "./splat.js";
import { Camera } from "./camera.js";
import { Flat } from "./flat.js";
import { Eyes, onFloor } from "./eyes.js";
import * as T from "./things.js";

// Scan: the scan itself. Grey: one surface through the scan, in one colour.
const SCAN = { splat: 0 };
const SOLID = { grey: { file: "grey.bin", grey: 1 } };

const FLAT = {
  photo: "4_topdown_photo.png",
  plan: "5_floor_plan.png",
  occupancy: "6_occupancy.png",
  height: "7_height.png",
  semantic: "8_semantic.png",
};

const canvas3d = document.querySelector("#scene");
const canvas2d = document.querySelector("#sheet");
const note = document.querySelector("#note");
const facts = document.querySelector("#facts");
const seen = document.querySelector("#seen");
const seenPic = document.querySelector("#seenPic");
const seenNote = document.querySelector("#seenNote");
const houseFacts = document.querySelector("#houseFacts");
const rulerOut = document.querySelector("#rulerOut");
const roomList = document.querySelector("#roomList");
const thingList = document.querySelector("#thingList");

const gl = context(canvas3d);
const shapes = new Shapes(gl);
const splat = new Splat(gl);
const flat = new Flat(canvas2d);
const eyes = new Eyes();

// Houses 2 and 3, each shown only as the drone scanned it (drone2, drone3).
// The house plan is not shown: the maps are the drone's own.
const state = {
  side: "drone",
  house: "2",
  map: "drone2",
  form: "splat",
  ceiling: false,
  asking: false,
  trail: null,
  standing: null,
  at: null,                 // which picture is on screen, to step from
  loaded: {},
  splatFor: null,
  details: null,
  things: [],               // what the drone found (things.json)
  showThings: true,
  picked: null,             // the thing chosen, drawn whole
  open: null,               // the kind whose list is open
  room: null,               // the room chosen, its rectangle drawn
  area: null,               // a room remap's room ({loop, words}): the part of this map flown again
  ruling: false,
  ends: [],                 // the ruler's ends, metres
};

let camera = null;

function size() {
  let changed = false;

  for (const canvas of [canvas3d, canvas2d]) {
    const ratio = Math.min(devicePixelRatio || 1, 2);
    const wide = Math.round(canvas.clientWidth * ratio);
    const tall = Math.round(canvas.clientHeight * ratio);

    // Setting either of these clears the canvas even when nothing moved,
    // so they are only touched when the shape really changed.
    if (canvas.width !== wide || canvas.height !== tall) {
      canvas.width = wide;
      canvas.height = tall;
      changed = true;
    }
  }

  // A picture placed on a canvas of one size is in the wrong place on a
  // canvas of another, so a changed window gets the picture fitted afresh.
  if (changed) flat.fit();
  else flat.paint();
}

async function openMap(name) {
  state.map = name;
  state.loaded = {};
  state.splatFor = null;
  seen.classList.add("hidden");

  // The pictures belong to the map, so asking stops until it is told to
  // start again against the new one.
  if (state.asking) await startAsking(false);

  const details = await (await fetch(`data/${name}/map.json`)).json();
  state.details = details;

  const [low, high] = details.bounds;
  const span = Math.max(high[0] - low[0], high[1] - low[1]);

  camera = new Camera(canvas3d, details.middle, span);

  // Everything here is read straight off the drone's scan: no house plan,
  // no simulated scene, nothing drawn in.
  const named = details.rooms.filter((room) => room.name).length;
  facts.textContent = `${details.name} — straight from the drone's scan: `
    + `${named} rooms (walled 75% or more)`;

  state.things = [];
  state.everyThing = [];
  state.picked = null;
  state.open = null;
  state.room = null;
  state.ends = [];

  if (details.things?.file) {
    const answer = await fetch(`data/${name}/${details.things.file}`);
    if (answer.ok) state.everyThing = (await answer.json()).things;
  }

  keepFlownThings();

  if (state.things.length) {
    facts.textContent += ` · ${state.things.length} things found by YOLOE`;
  }

  // Frames kept drawing while this map loaded, and may have built the dock
  // and the dots from the map before: built again from this one.
  state.loaded = {};
  fillSide();
  await offerForms(details, name);
  await showForm(state.form);
}

// ---------------------------------------------------------------------------
// The side panel: how big the house is, its rooms, what was found, the ruler.

function fillSide() {
  const details = state.details;
  const house = details.house;

  houseFacts.innerHTML = house
    ? `<h2>The whole house</h2><div class="big">${house.floor_m2.toFixed(0)} m²</div>`
      + `<div class="dim">of floor inside the walls · ${house.outline_m2.toFixed(0)} m² with them · `
      + `${house.size[0].toFixed(1)} × ${house.size[1].toFixed(1)} m overall</div>`
    : "";

  const rooms = (details.rooms || []).filter((room) => room.name
    && (!onlyFlown() || inLoop(state.area.loop, room.middle ?? middleOf(edgeOf(room)))));

  if (onlyFlown()) {
    houseFacts.innerHTML = `<h2>This flight: ${state.area.room}</h2>`
      + `<div class="dim">Only the room flown again is shown (the rest of the house is the older map's: `
      + `"Rest of house" shows it).</div>`;
  }

  roomList.innerHTML = rooms.length ? "<h2>Rooms</h2>" : "";

  rooms.forEach((room) => {
    const row = document.createElement("div");
    row.className = "row" + (state.room === room ? " on" : "");
    const size = room.size ? ` · ${room.size[0].toFixed(1)} × ${room.size[1].toFixed(1)} m` : "";
    row.innerHTML = `<span>${room.name}</span><span class="n">${room.area.toFixed(0)} m²${size}</span>`;
    row.title = room.things?.length ? `Named from: ${[...new Set(room.things)].join(", ")}` : "";
    row.addEventListener("click", () => {
      state.room = state.room === room ? null : room;
      state.loaded.room = null;
      fillSide();
      flat.paint();
    });
    roomList.appendChild(row);
  });

  thingList.innerHTML = "";

  if (!state.details.things) return;

  const head = document.createElement("h2");
  head.textContent = `Found by YOLOE: ${state.things.length}`;
  thingList.appendChild(head);

  for (const kind of T.KINDS) {
    const mine = state.things.filter((thing) => thing.kind === kind);
    const row = document.createElement("div");
    row.className = "row" + (state.open === kind ? " on" : "");
    row.innerHTML = `<span class="swatch" style="background:${T.css(T.COLOURS[kind])}"></span>`
      + `<span>${T.NAMES[kind] || kind}</span><span class="n">${mine.length}</span>`;
    row.addEventListener("click", () => {
      state.open = state.open === kind ? null : kind;
      state.picked = null;
      state.loaded.dots = null;
      state.loaded.picked = null;
      note.textContent = "";
      fillSide();
      flat.paint();
    });
    thingList.appendChild(row);

    if (state.open !== kind) continue;

    const items = document.createElement("div");
    items.className = "items";

    mine.forEach((thing, n) => {
      const item = document.createElement("div");
      item.className = "row" + (state.picked === thing ? " on" : "");
      item.innerHTML = `<span>${T.NAMES[kind] || kind} ${n + 1}</span>`
        + `<span class="n">${thing.size[0].toFixed(1)} × ${thing.size[1].toFixed(1)} m</span>`;
      item.addEventListener("click", () => pick(state.picked === thing ? null : thing));
      items.appendChild(item);

      if (state.picked === thing) {
        const more = document.createElement("div");
        more.className = "detail";
        more.textContent = `${T.sizeText(thing)} · seen in ${thing.pictures} pictures`
          + (thing.words.length > 1 ? ` (as ${thing.words.join(", ")})` : "");
        items.appendChild(more);
      }
    });

    if (!mine.length) items.innerHTML = '<div class="detail dim">none found</div>';

    thingList.appendChild(items);
  }
}

// Which things show: the one chosen, alone; else the kind opened in the
// side panel; else every one.
function shownThings() {
  if (state.picked) return [state.picked];
  if (state.open) return state.things.filter((thing) => thing.kind === state.open);

  return state.things;
}

function pick(thing) {
  state.picked = thing;
  state.loaded.picked = null;
  state.loaded.dots = null;

  if (thing) {
    state.open = thing.kind;
    state.showThings = true;
    document.querySelector("#objects").classList.add("on");

    if (!FLAT[state.form] && camera.mode !== "walk") {
      camera.frameOn([thing.xy[0], thing.xy[1], thing.height / 2], 5.5);
    }

    note.textContent = `${T.NAMES[thing.kind] || thing.kind}: ${T.sizeText(thing)}, `
      + `seen in ${thing.pictures} pictures`;
  }

  fillSide();
  flat.paint();
}

function showRuler() {
  rulerOut.classList.toggle("hidden", !state.ruling);

  if (!state.ruling) return;

  const [a, b] = state.ends;
  rulerOut.innerHTML = "<h2>Ruler</h2>"
    + (b ? `<div class="big">${T.distance(a, b).toFixed(2)} m</div>`
         + '<div class="dim">click again to measure something else</div>'
         : `<div class="dim">${a ? "now click the other end" : "click where to measure from"}`
           + `${FLAT[state.form] ? "" : " (on the floor)"}</div>`);
}

function addEnd(spot) {
  if (state.ends.length === 2) state.ends = [];
  state.ends.push(spot);
  state.loaded.ruler = null;
  showRuler();
  flat.paint();
}

// Everything over the 3D: the things' dots, the chosen thing whole, the
// chosen room's rectangle, the ruler.
function drawExtras(viewProj, width, height) {
  const lens = camera.focal(width, height)[0];

  if (state.compare) {
    if (!state.loaded.changes) state.loaded.changes = shapes.load(T.changeShape(changeLoops()));
    shapes.drawGlass(state.loaded.changes, viewProj, { alpha: 0.38, cut: 99 });
  }

  if (state.showThings && state.things.length) {
    if (!state.loaded.dots) state.loaded.dots = shapes.load(T.dotsShape(shownThings()));
    shapes.draw(state.loaded.dots, viewProj, { asPoints: true, size: 0.16 * lens, cut: 99 });
  }

  if (state.picked) {
    if (!state.loaded.picked) state.loaded.picked = shapes.load(T.thingShape(state.picked));
    shapes.draw(state.loaded.picked, viewProj, { asPoints: true, size: 0.05 * lens, cut: 99 });
  }

  if (state.room) {
    if (!state.loaded.room) state.loaded.room = shapes.load(T.roomShape(edgeOf(state.room)));
    shapes.draw(state.loaded.room, viewProj, { asPoints: true, size: 0.05 * lens, cut: 99 });
  }

  if (state.ruling && state.ends.length) {
    if (!state.loaded.ruler) state.loaded.ruler = shapes.load(T.rulerShape(state.ends));
    shapes.draw(state.loaded.ruler, viewProj, { asPoints: true, size: 0.04 * lens, cut: 99 });
  }
}

// The same over the flat maps, in the picture's pixels.
function toPixel(xy) {
  const low = state.details.bounds[0];
  const pixel = state.details.pixel ?? 0.0125;

  return [(xy[0] - low[0]) / pixel, flat.picture.height - (xy[1] - low[1]) / pixel];
}

function toMetres([px, py]) {
  const low = state.details.bounds[0];
  const pixel = state.details.pixel ?? 0.0125;

  return [low[0] + px * pixel, low[1] + (flat.picture.height - py) * pixel, 0];
}

function outline(ink, corners, colour, width) {
  ink.beginPath();
  corners.forEach((corner, i) => {
    const [x, y] = toPixel(corner);
    if (i) ink.lineTo(x, y); else ink.moveTo(x, y);
  });
  ink.closePath();
  ink.strokeStyle = colour;
  ink.lineWidth = width;
  ink.stroke();
}

function label(ink, words, [x, y], scale) {
  ink.font = `${Math.max(13 / scale, 6)}px Segoe UI, sans-serif`;
  ink.lineWidth = 3 / scale;
  ink.strokeStyle = "rgba(255,255,255,0.9)";
  ink.strokeText(words, x, y);
  ink.fillStyle = "#111";
  ink.fillText(words, x, y);
}

flat.overlay = (ink, view) => {
  if (!state.details?.bounds) return;

  const scale = view.scale;

  if (onlyFlown()) {
    // The rest of the house was not flown this time: hidden.
    const w = flat.picture.width;
    const h = flat.picture.height;
    ink.beginPath();
    ink.rect(0, 0, w, h);
    state.area.loop.forEach((corner, i) => {
      const [x, y] = toPixel(corner);
      if (i) ink.lineTo(x, y); else ink.moveTo(x, y);
    });
    ink.closePath();
    ink.fillStyle = "rgba(16, 18, 23, 0.9)";
    ink.fill("evenodd");
  }

  for (const { loop, tint } of changeLoops()) {
    ink.beginPath();
    loop.forEach((corner, i) => {
      const [x, y] = toPixel(corner);
      if (i) ink.lineTo(x, y); else ink.moveTo(x, y);
    });
    ink.closePath();
    ink.fillStyle = `rgba(${tint[0]}, ${tint[1]}, ${tint[2]}, 0.45)`;
    ink.fill();
    ink.strokeStyle = T.css(tint);
    ink.lineWidth = 3 / scale;
    ink.stroke();
  }

  if (state.area) {
    ink.save();
    ink.setLineDash([12 / scale, 7 / scale]);
    ink.beginPath();
    state.area.loop.forEach((corner, i) => {
      const [x, y] = toPixel(corner);
      if (i) ink.lineTo(x, y); else ink.moveTo(x, y);
    });
    ink.closePath();
    ink.fillStyle = "rgba(255, 140, 0, 0.10)";
    ink.fill();
    outline(ink, state.area.loop, "#ff8c00", 4 / scale);
    ink.restore();
    const top = state.area.loop.reduce((best, q) => (q[1] > best[1] ? q : best));
    const [x, y] = toPixel(top);
    label(ink, state.area.words, [x, y - 8 / scale], scale);
  }

  if (state.showThings) {
    for (const thing of shownThings()) {
      outline(ink, thing.corners, T.css(T.COLOURS[thing.kind]), (thing === state.picked ? 4 : 2) / scale);
    }
  }

  if (state.picked) {
    const [x, y] = toPixel(state.picked.corners[1]);
    label(ink, `${T.NAMES[state.picked.kind] || state.picked.kind}: ${T.sizeText(state.picked)}`,
          [x, y - 6 / scale], scale);
  }

  if (state.room) {
    const edge = edgeOf(state.room);
    outline(ink, edge, "#4f8cf0", 3 / scale);

    // Each side a metre or longer gets its length, just inside the room.
    const mid = edge.reduce((m, q) => [m[0] + q[0] / edge.length, m[1] + q[1] / edge.length], [0, 0]);

    edge.forEach((a, i) => {
      const b = edge[(i + 1) % edge.length];
      const long = Math.hypot(b[0] - a[0], b[1] - a[1]);

      if (long < 1) return;

      const at = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
      const pull = Math.hypot(mid[0] - at[0], mid[1] - at[1]) || 1;
      const [x, y] = toPixel([at[0] + (mid[0] - at[0]) / pull * 0.35, at[1] + (mid[1] - at[1]) / pull * 0.35]);
      label(ink, `${long.toFixed(1)} m`, [x - 14 / scale, y + 4 / scale], scale);
    });

    const top = edge.reduce((best, q) => (q[1] > best[1] ? q : best));
    const [x, y] = toPixel(top);
    label(ink, `${state.room.name}: ${state.room.area.toFixed(0)} m² of floor, `
          + `${state.room.size[0].toFixed(1)} × ${state.room.size[1].toFixed(1)} m across`, [x, y - 8 / scale], scale);
  }

  if (state.ruling && state.ends.length) {
    const [a, b] = state.ends.map(toPixel);
    ink.fillStyle = "#e33";
    for (const [x, y] of [a, b].filter(Boolean)) {
      ink.beginPath();
      ink.arc(x, y, 4 / scale, 0, Math.PI * 2);
      ink.fill();
    }
    if (b) {
      ink.beginPath();
      ink.moveTo(...a);
      ink.lineTo(...b);
      ink.strokeStyle = "#e33";
      ink.lineWidth = 2.5 / scale;
      ink.stroke();
      label(ink, `${T.distance(state.ends[0], state.ends[1]).toFixed(2)} m`,
            [(a[0] + b[0]) / 2 + 6 / scale, (a[1] + b[1]) / 2 - 6 / scale], scale);
    }
  }
};

// A room's edge: its own outline (as the floor plan colours it), or, from an
// older map, its rectangle.
function edgeOf(room) {
  return room.outline?.length >= 3 ? room.outline : room.corners;
}

// A room remap's map, as that flight made it: only the room flown again (the
// rest is the older map it was laid into), unless "Rest of house" is on.
function onlyFlown() {
  return !!state.area && !state.rest;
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

function middleOf(loop) {
  return loop.reduce((m, q) => [m[0] + q[0] / loop.length, m[1] + q[1] / loop.length], [0, 0]);
}

function keepFlownThings() {
  state.things = onlyFlown()
    ? state.everyThing.filter((thing) => inLoop(state.area.loop, thing.xy))
    : state.everyThing;
}

function keepFlown(bytes) {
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

// Is a point (metres) inside a thing's footprint?
function inside(corners, [x, y]) {
  let hit = false;

  for (let i = 0, j = 3; i < 4; j = i++) {
    const [xi, yi] = corners[i];
    const [xj, yj] = corners[j];
    if ((yi > y) !== (yj > y) && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) hit = !hit;
  }

  return hit;
}

// A button for a form this map has not got is worse than no button: it
// invites a click that can only disappoint, and a map that quietly borrows
// another map's file to keep its buttons full is lying. So the row shows
// what this map actually holds, and nothing else.
async function offerForms(details, name) {
  const has = new Set(details.flat || []);
  const scanned = await fetch(`data/${name}.splat`, { method: "HEAD" })
    .then((answer) => answer.ok).catch(() => false);

  let lost = false;

  document.querySelectorAll("[data-form]").forEach((button) => {
    const form = button.dataset.form;
    let here = true;

    if (FLAT[form]) here = has.has(FLAT[form]);
    else if (form in SCAN) here = scanned;
    else if (form === "grey") here = !!details.counts?.grey;

    button.classList.toggle("hidden", !here);

    if (!here && state.form === form) lost = true;
  });

  if (lost) state.form = "photo";
}

// What was the camera looking at here? The click is turned back into a ray
// and dropped onto the floor; the floor is the one height known everywhere
// without reading the depth buffer, and a point at a room means the floor
// of it anyway.
function askHere(event) {
  if (!state.asking || !camera || FLAT[state.form]) return;

  const box = canvas3d.getBoundingClientRect();
  const fx = ((event.clientX - box.left) / box.width) * 2 - 1;
  const fy = 1 - ((event.clientY - box.top) / box.height) * 2;

  const view = camera.view();
  const viewProj = multiply(camera.projection(canvas3d.width, canvas3d.height), view);

  // On a blue dot: the picture taken right there, looking the way you are.
  const ratio = canvas3d.width / box.width;
  const dot = eyes.dotAt(viewProj, (event.clientX - box.left) * ratio,
                         (event.clientY - box.top) * ratio, canvas3d.width, canvas3d.height,
                         0.07 * camera.focal(canvas3d.width, canvas3d.height)[0], 8 * ratio);

  if (dot >= 0) {
    showShot(eyes.tell(eyes.facing(dot, [-view[2], -view[6], -view[10]])));

    return;
  }

  // Anywhere else: the picture that had the best look at that bit of floor.
  const spot = onFloor(viewProj, fx, fy);

  if (!spot) return;

  const shot = eyes.best(spot);

  if (!shot) {
    seenNote.textContent = "No picture was taken anywhere near there.";
    seen.classList.remove("hidden");
    seenPic.removeAttribute("src");

    return;
  }

  showShot(shot);
}

// One picture on screen, however it was reached -- clicked for, or stepped
// to with the arrow keys.
function showShot(shot) {
  seenPic.src = shot.url;
  seen.classList.remove("hidden");
  state.at = shot.index;
  state.standing = shapes.load(eyes.trail([255, 196, 92], shot.index));

  const where = shot.away === null
    ? `lens ${shot.height.toFixed(2)} m up`
    : `${shot.away.toFixed(1)} m away, lens ${shot.height.toFixed(2)} m up`;

  seenNote.textContent = shot.facing
    ? `Nothing was looking at that spot. The nearest camera is ${where} `
      + `— facing elsewhere, which is why the map is thin here.`
    : `Picture ${shot.index + 1} of ${eyes.count.toLocaleString()}, taken ${where}. `
      + (state.side === "house"
         ? "From the survey flight."
         : "This is what the drone itself had to work from.");

  note.textContent = eyes.lifted(shot.index) ? ALOFT : ARROWS;
}

// Riding the line the drone flew, a picture at a time. Clicking answers
// "what did it see here"; the arrows answer "and then what" -- which is
// the question that tells you whether a gap in the map is a place it
// never went or a place it went and could not make out.
const ARROWS = "Arrow keys: left and right along the line it flew, "
  + "up and down to the pictures above and below.";

// Up in the air there is no line to walk -- the drone rose to look round,
// so that is what the same two keys do there.
const ALOFT = "Up in the air: left and right turn on the spot, "
  + "down comes back to the floor.";

const WAYS = {
  ArrowLeft: ["back", "That is the start of the line."],
  ArrowRight: ["on", "That is the end of the line."],
  ArrowUp: ["up", "Nothing was taken any higher at that spot."],
  ArrowDown: ["down", "Nothing was taken any lower at that spot."],
};

function stepTo(key) {
  const [way, wall] = WAYS[key];
  const turning = (way === "on" || way === "back") && eyes.lifted(state.at);
  const next = turning ? eyes.spin(state.at, way) : eyes.step(state.at, way);

  if (next === null) {
    note.textContent = turning
      ? "It only looked one way from up there."
      : wall;

    return;
  }

  showShot(eyes.tell(next));
}

async function startAsking(on) {
  state.asking = on;

  const button = document.querySelector("#eyes");

  button.classList.toggle("on", on);

  if (!on) {
    seen.classList.add("hidden");
    state.trail = null;
    state.standing = null;
    state.at = null;
    note.textContent = "";

    return;
  }

  const got = await eyes.load(state.map);

  if (!got) {
    state.asking = false;
    button.classList.remove("on");
    note.textContent = "No pictures were kept for this map.";

    return;
  }

  // The route is drawn as well as the pictures being available, because a
  // place with no picture looks no different from a place with twenty.
  state.trail = shapes.load(eyes.trail());
  state.standing = null;
  state.at = null;

  note.textContent = `The blue dots are where a picture was taken: click one `
    + `to see the picture taken there, looking the way you are looking. Click `
    + `the floor anywhere else for the picture with the best look at it `
    + `— ${eyes.count.toLocaleString()} to choose from.`;
}

// The dock: where the drone was switched on, and the way it faced. A pad
// of points on the floor.
function dockShape(dock) {
  const places = [];
  const tints = [];
  const [x0, y0] = dock.xy;
  const [fx, fy] = dock.facing;
  const half = dock.size / 2;

  for (let a = -half; a <= half + 1e-6; a += 0.03) {
    for (let b = -half; b <= half + 1e-6; b += 0.03) {
      const edge = Math.abs(a) > half - 0.05 || Math.abs(b) > half - 0.05;
      places.push(x0 + a * fx - b * fy, y0 + a * fy + b * fx, 0.1);
      tints.push(...(edge ? [20, 120, 70] : [70, 210, 130]));
    }
  }

  const n = places.length / 3;
  const bytes = new ArrayBuffer(n * 15);
  new Float32Array(bytes, 0, n * 3).set(places);
  new Uint8Array(bytes, n * 12, n * 3).set(tints);

  return bytes;
}

function drawDock(viewProj, width, height) {
  const dock = state.details?.dock;

  if (!dock) return;

  if (!state.loaded.dock) state.loaded.dock = shapes.load(dockShape(dock));

  shapes.draw(state.loaded.dock, viewProj,
              { asPoints: true, size: 0.035 * camera.focal(width, height)[0], cut: 99 });
}

// Where the camera went, and where the picture on screen was taken from.
function drawTrail(viewProj, width, height) {
  const lens = camera.focal(width, height)[0];

  if (state.trail) {
    shapes.draw(state.trail, viewProj,
                { asPoints: true, size: 0.07 * lens, cut: 99 });
  }

  if (state.standing) {
    shapes.draw(state.standing, viewProj,
                { asPoints: true, size: 0.4 * lens, cut: 99 });
  }
}

async function need(kind) {
  if (state.loaded[kind] !== undefined) return state.loaded[kind];

  const shape = await fetchShape(shapes, `data/${state.map}/${SOLID[kind].file}`);
  state.loaded[kind] = shape;

  return shape;
}

async function needCeiling() {
  if (state.loaded.ceiling !== undefined) return state.loaded.ceiling;

  state.loaded.ceiling = await fetchShape(shapes, `data/${state.map}/ceiling.bin`);

  return state.loaded.ceiling;
}

async function needSplat() {
  const want = state.map + (onlyFlown() ? "#flown" : "");

  if (state.splatFor === want) return true;

  note.textContent = "Loading the scan…";

  const answer = await fetch(`data/${state.map}.splat`);

  if (!answer.ok) {
    note.textContent = "No scan for this map.";

    return false;
  }

  const blobs = splat.load(keepFlown(await answer.arrayBuffer()));
  state.splatFor = want;
  camera.frameOn(splat.middle, splat.span);
  note.textContent = `Scan: ${blobs.toLocaleString()} blobs — `
    + (onlyFlown()
       ? `only ${state.area.room}, as this flight saw it`
       : "only where the drone went, as it saw it");

  return true;
}

async function showForm(form) {
  state.form = form;

  for (const button of document.querySelectorAll("[data-form]")) {
    button.classList.toggle("on", button.dataset.form === form);
  }

  const flatName = FLAT[form];

  canvas2d.classList.toggle("hidden", !flatName);
  canvas3d.classList.toggle("hidden", !!flatName);
  document.querySelector("#walkRow").classList.toggle("hidden", !!flatName);

  // A hidden canvas has no width, so it must be measured once it is shown.
  size();

  if (flatName) {
    note.textContent = "Drag or wheel-drag to move, scroll to zoom";
    await flat.show(`data/${state.map}/${flatName}`);

    return;
  }

  if (form in SCAN) {
    await needSplat();

    return;
  }

  const shape = await need(form);

  if (!shape) {
    note.textContent = "That form is not in this map.";

    return;
  }

  // A filled point is a guess from its neighbours, not something the drone
  // saw, so the map says how many of them there are.
  const share = SOLID[form].points ? (state.details?.filled ?? 0) : 0;
  const owned = share > 0.005
    ? ` — ${Math.round((1 - share) * 100)}% measured, `
      + `${Math.round(share * 100)}% filled in from their neighbours`
    : "";

  note.textContent = `${shape.count.toLocaleString()} `
    + `${SOLID[form].points ? "points" : "corners"}${owned}`;
}

function frame(now) {
  requestAnimationFrame(frame);

  if (!camera || !canvas3d.clientWidth) return;

  const seconds = Math.min((now - (frame.last || now)) / 1000, 0.1);
  frame.last = now;
  camera.move(seconds);

  if (!FLAT[state.form]) draw();
}

function draw() {
  const width = canvas3d.width;
  const height = canvas3d.height;

  gl.viewport(0, 0, width, height);
  gl.clearColor(0.07, 0.075, 0.09, 1);
  gl.enable(gl.DEPTH_TEST);
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

  const view = camera.view();
  const proj = camera.projection(width, height);
  const viewProj = multiply(proj, view);

  // One height for every form: with the roof off, nothing above it is
  // drawn, whether it is a triangle, a point or a blob.
  const cut = state.ceiling ? 99 : (state.details?.ceiling ?? 2.6) - 0.15;

  if (state.form in SCAN) {
    splat.draw(view, proj, new Float32Array([width, height]),
               camera.focal(width, height), cut, camera.eye(), SCAN[state.form]);
    drawDock(viewProj, width, height);
    drawExtras(viewProj, width, height);

    if (state.asking) drawTrail(viewProj, width, height);

    return;
  }

  const shape = state.loaded[state.form];

  if (!shape) return;

  drawDock(viewProj, width, height);
  shapes.draw(shape, viewProj, {
    grey: SOLID[state.form].grey,
    asPoints: !!SOLID[state.form].points,
    // A point is a patch of surface, so it shrinks with distance like
    // everything else: metres across times the lens, over the depth.
    size: (state.details?.point ?? 0.05) * camera.focal(width, height)[0],
    cut,
  });

  // The ceiling is the scan's own: "Ceiling: on" lifts the cut, nothing is
  // drawn in over it.
  drawExtras(viewProj, width, height);

  if (state.asking) drawTrail(viewProj, width, height);
}

// ---------------------------------------------------------------------------

document.querySelectorAll("[data-form]").forEach((button) => {
  button.addEventListener("click", () => showForm(button.dataset.form));
});

document.querySelectorAll("[data-map]").forEach((button) => {
  button.addEventListener("click", async () => {
    document.querySelectorAll("[data-map]").forEach(
      (other) => other.classList.toggle("on", other === button));

    state.side = button.dataset.map;
    await openMap(state.side + state.house);
  });
});

// The houses and every map of each, newest first (data/houses.json, kept by
// the House lab): a button per house, and the map to show by its date.
const mapPick = document.querySelector("#mapPick");
let houses = [];

function mapsOf(house) {
  return house.maps.slice().sort((a, b) => b.when.localeCompare(a.when));
}

function versionOf(house, id) {
  return house.versions.find((v) => v.id === id)?.name || id || "original";
}

async function openHouse(id, mapId) {
  const house = houses.find((h) => h.id === id) || houses.find((h) => h.maps.length);
  const maps = mapsOf(house);
  const chosen = maps.find((m) => m.id === mapId) || maps[0];

  state.house = house.id;
  document.querySelectorAll("#houseRow button").forEach(
    (button) => button.classList.toggle("on", button.dataset.house === house.id));
  mapPick.innerHTML = maps.map((m) => `<option value="${m.id}">${m.when.replace("T", " ").slice(0, 16)} · `
    + `${m.scope} · house as ${versionOf(house, m.version)}</option>`).join("");

  if (!chosen) return;

  mapPick.value = chosen.id;
  const base = chosen.base && house.maps.find((m) => m.id === chosen.base);
  state.rest = false;
  restButton.classList.toggle("hidden", !chosen.area);
  restButton.classList.remove("on");
  restButton.textContent = "Rest of house: hidden";
  state.area = chosen.area ? {
    loop: chosen.area,
    room: chosen.scope.replace("room: ", ""),
    words: `${chosen.scope.replace("room: ", "")}: flown again ${chosen.when.replace("T", " ").slice(0, 16)}; `
      + `the rest is the map of ${base ? base.when.replace("T", " ").slice(0, 16) : chosen.base}`,
  } : null;
  history.replaceState(null, "", `?house=${house.id}&map=${encodeURIComponent(chosen.id)}`);
  await openMap(chosen.folder);
}

async function loadHouses() {
  houses = (await (await fetch("data/houses.json")).json()).houses;
  const row = document.querySelector("#houseRow");

  for (const house of houses) {
    const button = document.createElement("button");
    button.dataset.house = house.id;
    button.textContent = house.name;
    button.disabled = !house.maps.length;
    button.title = house.maps.length ? `${house.maps.length} map(s)` : "no map yet";
    button.addEventListener("click", () => {
      if (state.compare) stopCompare();
      openHouse(house.id).then(() => { if (!byId("scans").classList.contains("hidden")) fillScans(); });
    });
    row.appendChild(button);
  }

  const asked = new URLSearchParams(location.search);
  await openHouse(asked.get("house") || "h2", asked.get("map"));
}

mapPick.addEventListener("change", () => {
  const cmp = state.compare;
  if (cmp && mapPick.value === cmp.base.id) return showScan("base");
  if (cmp && mapPick.value === cmp.other.id) return showScan("other");
  if (cmp) stopCompare();
  return openHouse(state.house, mapPick.value);
});

// ---------------------------------------------------------------------------
// Previous scans: two maps of this house, a base (before) and one to compare
// with it (tools/map_compare.py, through the House lab's server). What
// changed is drawn over every view -- the scan, grey, photo, floor plan,
// occupancy, height, semantic -- of whichever of the two is shown: new in
// green, removed in red, changed height in amber. The outlines are in the
// compared map's metres; to_base turns them into the base's.

const CHANGE = { appeared: [46, 170, 90], gone: [220, 60, 60], "changed height": [235, 160, 30] };
const byId = (id) => document.getElementById(id);
const stamp = (m) => m.when.replace("T", " ").slice(0, 16);

function fillScans() {
  const house = houses.find((h) => h.id === state.house);
  const maps = mapsOf(house);
  const options = maps.map((m) => `<option value="${m.id}">${stamp(m)} · ${m.scope} · `
    + `${versionOf(house, m.version)}</option>`).join("");
  byId("scanBase").innerHTML = options;
  byId("scanOther").innerHTML = options;
  byId("scanBase").value = (maps[1] || maps[0])?.id;
  byId("scanOther").value = maps[0]?.id;
  byId("scanGo").disabled = maps.length < 2;
}

function changeLoops() {
  const cmp = state.compare;
  if (!cmp) return [];
  const [[a, b, c], [d, e, f]] = cmp.data.to_base;
  const onBase = cmp.showing === "base";

  const move = onBase ? ([x, y]) => [a * x + b * y + c, d * x + e * y + f] : (xy) => xy;

  return cmp.data.changes.filter((p) => p.outline?.length >= 3).map((p) => ({
    change: p.change,
    height: p.height,
    tint: CHANGE[p.change],
    loop: p.outline.map(move),
    runs: p.runs,
    move,
  }));
}

async function showScan(which) {
  const cmp = state.compare;
  cmp.showing = which;
  byId("showOther").classList.toggle("on", which === "other");
  byId("showBase").classList.toggle("on", which === "base");
  await openHouse(state.house, (which === "base" ? cmp.base : cmp.other).id);
  flat.paint();
}

function stopCompare() {
  state.compare = null;
  byId("scanOut").classList.add("hidden");
  byId("scanStop").classList.add("hidden");
  state.loaded = {};
  flat.paint();
}

function scanFacts(cmp) {
  const c = cmp.data;
  const t = c.totals_m2;
  const th = c.things;
  const name = (x) => T.NAMES[x.kind] || x.kind;
  const list = (items, say) => (items.length ? `<ul>${items.map(say).join("")}</ul>` : '<div class="dim">none</div>');

  byId("showOther").textContent = `Compared: ${stamp(cmp.other)}`;
  byId("showBase").textContent = `Base: ${stamp(cmp.base)}`;
  byId("scanFacts").innerHTML =
    `<div>New <b>${t.appeared} m²</b> · removed <b>${t.gone} m²</b> · changed height <b>${t["changed height"]} m²</b>`
    + ` <span class="dim">(of ${c.seen_by_both_m2} m² both scans saw)</span></div>`
    + `<div class="dim">Changes under ${Math.round(c.ignored_under_m * 100)} cm left out as scan noise. `
    + `Scans lined up by their walls: ${c.lined_up.cm[0]}, ${c.lined_up.cm[1]} cm, ${c.lined_up.degrees}°.</div>`
    + `<div><b>Things YOLOE found</b>: ${th.same} the same</div>`
    + `<div>Moved</div>${list(th.moved, (m) => `<li>${name(m)}, ${m.metres} m</li>`)}`
    + `<div>New</div>${list(th.added, (m) => `<li>${name(m)}, ${m.size[0]} × ${m.size[1]} m</li>`)}`
    + `<div>Removed</div>${list(th.removed, (m) => `<li>${name(m)}, ${m.size[0]} × ${m.size[1]} m</li>`)}`;
}

byId("scansButton").addEventListener("click", (event) => {
  const open = byId("scans").classList.toggle("hidden") === false;
  event.target.classList.toggle("on", open);
  if (open && !state.compare) fillScans();
});

byId("scanGo").addEventListener("click", async () => {
  const house = houses.find((h) => h.id === state.house);
  const base = house.maps.find((m) => m.id === byId("scanBase").value);
  const other = house.maps.find((m) => m.id === byId("scanOther").value);

  if (base.id === other.id) {
    note.textContent = "Pick two different scans.";
    return;
  }

  byId("scanGo").disabled = true;
  byId("scanGo").textContent = "Comparing…";

  try {
    const asked = await fetch("/api/compare", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ house: house.id, a: base.id, b: other.id, least: Number(byId("scanLeast").value) }),
    });
    const got = await asked.json();
    if (!asked.ok || got.error) throw new Error(got.error || asked.statusText);
    const data = await (await fetch(`data/${got.folder}/compare.json?${Date.now()}`)).json();
    state.compare = { data, base, other, showing: "other" };
    scanFacts(state.compare);
    byId("scanOut").classList.remove("hidden");
    byId("scanStop").classList.remove("hidden");
    await showScan("other");
  } catch (error) {
    note.textContent = `Could not compare: ${error.message} (the House lab's server, web/serve.py, does it)`;
  }

  byId("scanGo").disabled = false;
  byId("scanGo").textContent = "Compare";
});

byId("scanStop").addEventListener("click", stopCompare);
byId("showOther").addEventListener("click", () => showScan("other"));
byId("showBase").addEventListener("click", () => showScan("base"));

// A room remap's map: only the room flown again, or with the rest of the
// house (the older map's) round it.
const restButton = document.querySelector("#rest");

restButton.addEventListener("click", async () => {
  state.rest = !state.rest;
  restButton.classList.toggle("on", state.rest);
  restButton.textContent = state.rest ? "Rest of house: shown" : "Rest of house: hidden";
  state.picked = null;
  state.open = null;
  state.room = null;
  keepFlownThings();
  state.loaded = {};
  fillSide();
  await showForm(state.form);
  flat.paint();
});

document.querySelector("#ceiling").addEventListener("click", async (event) => {
  state.ceiling = !state.ceiling;
  event.target.classList.toggle("on", state.ceiling);
  event.target.textContent = state.ceiling ? "Ceiling: on" : "Ceiling: off";
});

document.querySelector("#walk").addEventListener("click", (event) => {
  const walking = camera.mode === "walk";

  if (walking) camera.circle();
  else camera.stand();

  event.target.classList.toggle("on", !walking);
  event.target.textContent = walking ? "Walk" : "Stop walking";
  note.textContent = walking
    ? "Drag to turn, scroll to zoom"
    : "W A S D to walk, Q E to turn, 1 and 0 to float up and down, "
      + "drag to look, wheel-drag to slide, shift to hurry";
});

document.querySelector("#eyes").addEventListener("click", () => {
  startAsking(!state.asking);
});

// The arrows belong to the pictures only while a picture is up, so the
// page still scrolls and the buttons still take focus the rest of the time.
window.addEventListener("keydown", (event) => {
  if (!state.asking || state.at === null) return;
  if (event.metaKey || event.ctrlKey || event.altKey) return;
  if (!WAYS[event.key]) return;
  if (seen.classList.contains("hidden")) return;

  event.preventDefault();
  stepTo(event.key);
});

document.querySelector("#seenShut").addEventListener("click", () => {
  seen.classList.add("hidden");
});

// A drag is the camera moving, not a question. Only a press that stays put
// counts as pointing at something.
let pressed = null;

canvas3d.addEventListener("pointerdown", (event) => {
  pressed = [event.clientX, event.clientY];
});

canvas3d.addEventListener("pointerup", (event) => {
  if (!pressed) return;

  const moved = Math.hypot(event.clientX - pressed[0], event.clientY - pressed[1]);
  pressed = null;

  if (moved < 5) clickIn3d(event);
});

function clickIn3d(event) {
  const box = canvas3d.getBoundingClientRect();
  const ratio = canvas3d.width / box.width;
  const viewProj = multiply(camera.projection(canvas3d.width, canvas3d.height), camera.view());

  if (state.ruling) {
    const spot = onFloor(viewProj, ((event.clientX - box.left) / box.width) * 2 - 1,
                         1 - ((event.clientY - box.top) / box.height) * 2);
    if (spot) addEnd(spot);

    return;
  }

  if (state.showThings && state.things.length) {
    const thing = T.dotAt(shownThings(), viewProj, (event.clientX - box.left) * ratio,
                          (event.clientY - box.top) * ratio, canvas3d.width, canvas3d.height, 14 * ratio);

    if (thing) {
      pick(thing === state.picked ? null : thing);

      return;
    }
  }

  // A click beside the chosen thing shows them all again.
  if (state.picked) pick(null);

  askHere(event);
}

// Clicks on a flat map: the ruler, or the thing under the click.
let pressedFlat = null;

canvas2d.addEventListener("pointerdown", (event) => {
  pressedFlat = [event.clientX, event.clientY];
});

canvas2d.addEventListener("pointerup", (event) => {
  if (!pressedFlat || !flat.picture || !state.details?.bounds) return;

  const moved = Math.hypot(event.clientX - pressedFlat[0], event.clientY - pressedFlat[1]);
  pressedFlat = null;

  if (moved >= 5) return;

  const spot = toMetres(flat.toPicture(event.clientX, event.clientY));

  if (state.ruling) {
    addEnd(spot);

    return;
  }

  if (state.showThings) {
    const thing = shownThings().find((t) => inside(t.corners, spot));

    // On a thing: it alone. Beside the chosen one: all of them again.
    if (thing) pick(thing === state.picked ? null : thing);
    else if (state.picked) pick(null);
  }
});

document.querySelector("#objects").addEventListener("click", (event) => {
  state.showThings = !state.showThings;
  event.target.classList.toggle("on", state.showThings);
  if (!state.showThings) pick(null);
  flat.paint();
});

document.querySelector("#ruler").addEventListener("click", (event) => {
  state.ruling = !state.ruling;
  state.ends = [];
  state.loaded.ruler = null;
  event.target.classList.toggle("on", state.ruling);
  showRuler();
  flat.paint();
});

document.querySelector("#objects").classList.toggle("on", state.showThings);

document.querySelector("#closer").addEventListener("click", () => {
  if (FLAT[state.form]) flat.zoom(1.3);
  else camera.distance = Math.max(1.5, camera.distance / 1.3);
});

document.querySelector("#further").addEventListener("click", () => {
  if (FLAT[state.form]) flat.zoom(1 / 1.3);
  else camera.distance = Math.min(120, camera.distance * 1.3);
});

document.querySelector("#reset").addEventListener("click", () => {
  if (FLAT[state.form]) flat.fit();
  else openMap(state.map);
});

addEventListener("resize", size);

size();
requestAnimationFrame(frame);
loadHouses();
