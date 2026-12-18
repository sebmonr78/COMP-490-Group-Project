// What the drone found in the house, and how big things are.
//
// Things: YOLOE on the drone's own pictures, each outline turned into points
// with the scan's depth and placed with the drone's own pose, kept where
// several pictures agree (tools/scan_objects.py, tools/scan_flat.py). Rooms
// and the house: their smallest turned rectangle round the floor the scan
// has. The ruler: two clicks, the straight distance between them.
//
// Everything here is drawn as points, in the shapes' "places then colours"
// layout, so the same point shader draws it over the scan and the grey.

// One fixed colour per kind, in the order the side panel lists them.
export const KINDS = ["bed", "sofa", "chair", "table", "television", "refrigerator",
                      "toilet", "bath", "sink", "door"];

export const COLOURS = {
  bed: [225, 87, 89],
  sofa: [242, 142, 43],
  chair: [237, 201, 72],
  table: [89, 161, 79],
  television: [118, 183, 178],
  refrigerator: [78, 121, 167],
  toilet: [176, 122, 161],
  bath: [156, 117, 95],
  sink: [255, 157, 167],
  door: [186, 176, 172],
};

export const NAMES = {
  television: "TV", refrigerator: "fridge", bath: "bath / shower", table: "table / desk",
  chair: "chair / stool",
};

export function css([r, g, b]) {
  return `rgb(${r}, ${g}, ${b})`;
}

function bytes(places, tints) {
  const n = places.length / 3;
  const out = new ArrayBuffer(n * 15);
  new Float32Array(out, 0, n * 3).set(places);
  new Uint8Array(out, n * 12, n * 3).set(tints);

  return out;
}

// A straight run of points from a to b (3D), every `step` metres.
function run(places, tints, a, b, tint, step = 0.025) {
  const length = Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
  const n = Math.max(1, Math.ceil(length / step));

  for (let i = 0; i <= n; i++) {
    const t = i / n;
    places.push(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t);
    tints.push(...tint);
  }
}

// A box's edges: its footprint's four corners, from `low` up to `high`.
function boxEdges(places, tints, corners, low, high, tint) {
  for (let i = 0; i < 4; i++) {
    const a = corners[i];
    const b = corners[(i + 1) % 4];
    run(places, tints, [a[0], a[1], low], [b[0], b[1], low], tint);
    run(places, tints, [a[0], a[1], high], [b[0], b[1], high], tint);
    run(places, tints, [a[0], a[1], low], [a[0], a[1], high], tint);
  }
}

// One dot over each thing, in its kind's colour.
export function dotsShape(things) {
  const places = [];
  const tints = [];

  for (const thing of things) {
    places.push(thing.xy[0], thing.xy[1], thing.height + 0.15);
    tints.push(...(COLOURS[thing.kind] || [255, 255, 255]));
  }

  return bytes(places, tints);
}

// The chosen thing whole: its body as the scan fills it (the scan's surface
// over every cell of it, so a bed is a bed and not two ends with air
// between), the cubes its sightings agreed on, and the box round it.
export function thingShape(thing) {
  const fill = thing.fill || [];
  const places = fill.concat(thing.cubes);
  const tints = [];
  const tint = COLOURS[thing.kind] || [255, 255, 255];
  const soft = tint.map((v) => Math.round(v * 0.75 + 255 * 0.25));

  for (let i = 0; i < fill.length / 3; i++) tints.push(...soft);
  for (let i = 0; i < thing.cubes.length / 3; i++) tints.push(...tint);

  boxEdges(places, tints, thing.corners, 0.02, thing.height, [255, 255, 255]);

  return bytes(places, tints);
}

// What changed between two scans, as a highlighter would mark it: each patch
// a see-through block (triangles, drawn with Shapes' glass), its top over
// every cell of it and its sides down its outline, a little proud of the
// thing it marks so the thing shows through and is not cut by it.
export function changeShape(patches) {
  const places = [];
  const tints = [];
  const quad = (a, b, c, d, tint) => {
    places.push(...a, ...b, ...c, ...a, ...c, ...d);
    for (let i = 0; i < 6; i++) tints.push(...tint);
  };

  for (const { loop, runs, height, tint, move } of patches) {
    const top = Math.max(height, 0.1) + 0.05;

    for (const [x0, x1, y0, y1] of runs || []) {
      const [a, b, c, d] = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]].map(move);
      quad([...a, top], [...b, top], [...c, top], [...d, top], tint);
    }

    for (let i = 0; i < loop.length; i++) {
      const a = loop[i];
      const b = loop[(i + 1) % loop.length];
      quad([a[0], a[1], 0.02], [b[0], b[1], 0.02], [b[0], b[1], top], [a[0], a[1], top], tint);
    }
  }

  return bytes(places, tints);
}

// A room's own outline (or the house's rectangle) on the floor.
export function roomShape(corners) {
  const places = [];
  const tints = [];

  for (let i = 0; i < corners.length; i++) {
    const a = corners[i];
    const b = corners[(i + 1) % corners.length];
    run(places, tints, [a[0], a[1], 0.06], [b[0], b[1], 0.06], [79, 140, 240], 0.03);
  }

  return bytes(places, tints);
}

// The ruler: a line between its ends, a little above where they were put.
export function rulerShape(ends) {
  const places = [];
  const tints = [];
  const lift = (p) => [p[0], p[1], p[2] + 0.04];

  if (ends.length === 2) run(places, tints, lift(ends[0]), lift(ends[1]), [255, 255, 255], 0.02);

  for (const end of ends) {
    for (let k = 0; k < 6; k++) {
      places.push(...lift(end));
      tints.push(255, 80, 80);
    }
  }

  return bytes(places, tints);
}

export function distance(a, b) {
  return Math.hypot(b[0] - a[0], b[1] - a[1], (b[2] ?? 0) - (a[2] ?? 0));
}

// The thing whose dot a click landed on (within `slack` device pixels).
export function dotAt(things, viewProj, px, py, width, height, slack) {
  let pick = null;
  let least = slack;
  const m = viewProj;

  for (const thing of things) {
    const x = thing.xy[0];
    const y = thing.xy[1];
    const z = thing.height + 0.15;
    const w = m[3] * x + m[7] * y + m[11] * z + m[15];

    if (w <= 0.05) continue;

    const sx = ((m[0] * x + m[4] * y + m[8] * z + m[12]) / w * 0.5 + 0.5) * width;
    const sy = (1 - ((m[1] * x + m[5] * y + m[9] * z + m[13]) / w * 0.5 + 0.5)) * height;
    const off = Math.hypot(sx - px, sy - py);

    if (off < least) { least = off; pick = thing; }
  }

  return pick;
}

export function sizeText(thing) {
  const solid = thing.solid != null ? `, ${Math.round(thing.solid * 100)}% of its box filled` : "";

  return `${thing.size[0].toFixed(2)} × ${thing.size[1].toFixed(2)} m, ${thing.height.toFixed(2)} m tall${solid}`;
}
