// What the drone actually saw at a spot.
//
// The maps are conclusions. This is the evidence. Point at anywhere on the
// floor and it finds the picture that had the best look at that spot --
// not merely the nearest camera, because a camera standing on top of
// something while facing away from it saw nothing of it. The one that was
// LOOKING at the place, from close enough to make it out, is the one that
// answers "why does this bit of the map look like that".

const FURTHEST = 9.0;      // metres: beyond this a thing is too small to judge
const NEAREST = 0.30;      // and closer than this the camera is inside it
const FACING = 0.35;       // cosine: less than this and it is out of frame
const WALK = 0.055;        // how much a metre of distance costs, against facing

// Two pictures taken closer together than this across the floor were taken
// at the same place -- the drone stops and looks several ways before it
// moves on, and a step along its line should pass all of those in one go.
const SAME_SPOT = 0.35;
const RISE = 0.05;         // and a height has to differ by this to be another one

// Column-major 4x4 inverse, for turning a click back into a ray.
export function invert(m) {
  const t = new Float64Array(16);

  t[0] = m[5] * m[10] * m[15] - m[5] * m[11] * m[14] - m[9] * m[6] * m[15]
       + m[9] * m[7] * m[14] + m[13] * m[6] * m[11] - m[13] * m[7] * m[10];
  t[4] = -m[4] * m[10] * m[15] + m[4] * m[11] * m[14] + m[8] * m[6] * m[15]
       - m[8] * m[7] * m[14] - m[12] * m[6] * m[11] + m[12] * m[7] * m[10];
  t[8] = m[4] * m[9] * m[15] - m[4] * m[11] * m[13] - m[8] * m[5] * m[15]
       + m[8] * m[7] * m[13] + m[12] * m[5] * m[11] - m[12] * m[7] * m[9];
  t[12] = -m[4] * m[9] * m[14] + m[4] * m[10] * m[13] + m[8] * m[5] * m[14]
        - m[8] * m[6] * m[13] - m[12] * m[5] * m[10] + m[12] * m[6] * m[9];
  t[1] = -m[1] * m[10] * m[15] + m[1] * m[11] * m[14] + m[9] * m[2] * m[15]
       - m[9] * m[3] * m[14] - m[13] * m[2] * m[11] + m[13] * m[3] * m[10];
  t[5] = m[0] * m[10] * m[15] - m[0] * m[11] * m[14] - m[8] * m[2] * m[15]
       + m[8] * m[3] * m[14] + m[12] * m[2] * m[11] - m[12] * m[3] * m[10];
  t[9] = -m[0] * m[9] * m[15] + m[0] * m[11] * m[13] + m[8] * m[1] * m[15]
       - m[8] * m[3] * m[13] - m[12] * m[1] * m[11] + m[12] * m[3] * m[9];
  t[13] = m[0] * m[9] * m[14] - m[0] * m[10] * m[13] - m[8] * m[1] * m[14]
        + m[8] * m[2] * m[13] + m[12] * m[1] * m[10] - m[12] * m[2] * m[9];
  t[2] = m[1] * m[6] * m[15] - m[1] * m[7] * m[14] - m[5] * m[2] * m[15]
       + m[5] * m[3] * m[14] + m[13] * m[2] * m[7] - m[13] * m[3] * m[6];
  t[6] = -m[0] * m[6] * m[15] + m[0] * m[7] * m[14] + m[4] * m[2] * m[15]
       - m[4] * m[3] * m[14] - m[12] * m[2] * m[7] + m[12] * m[3] * m[6];
  t[10] = m[0] * m[5] * m[15] - m[0] * m[7] * m[13] - m[4] * m[1] * m[15]
        + m[4] * m[3] * m[13] + m[12] * m[1] * m[7] - m[12] * m[3] * m[5];
  t[14] = -m[0] * m[5] * m[14] + m[0] * m[6] * m[13] + m[4] * m[1] * m[14]
        - m[4] * m[2] * m[13] - m[12] * m[1] * m[6] + m[12] * m[2] * m[5];
  t[3] = -m[1] * m[6] * m[11] + m[1] * m[7] * m[10] + m[5] * m[2] * m[11]
       - m[5] * m[3] * m[10] - m[9] * m[2] * m[7] + m[9] * m[3] * m[6];
  t[7] = m[0] * m[6] * m[11] - m[0] * m[7] * m[10] - m[4] * m[2] * m[11]
       + m[4] * m[3] * m[10] + m[8] * m[2] * m[7] - m[8] * m[3] * m[6];
  t[11] = -m[0] * m[5] * m[11] + m[0] * m[7] * m[9] + m[4] * m[1] * m[11]
        - m[4] * m[3] * m[9] - m[8] * m[1] * m[7] + m[8] * m[3] * m[5];
  t[15] = m[0] * m[5] * m[10] - m[0] * m[6] * m[9] - m[4] * m[1] * m[10]
        + m[4] * m[2] * m[9] + m[8] * m[1] * m[6] - m[8] * m[2] * m[5];

  const det = m[0] * t[0] + m[1] * t[4] + m[2] * t[8] + m[3] * t[12];

  if (!det) return null;

  for (let i = 0; i < 16; i++) t[i] /= det;

  return t;
}

function through(inverse, x, y, z) {
  const w = inverse[3] * x + inverse[7] * y + inverse[11] * z + inverse[15];

  return [
    (inverse[0] * x + inverse[4] * y + inverse[8] * z + inverse[12]) / w,
    (inverse[1] * x + inverse[5] * y + inverse[9] * z + inverse[13]) / w,
    (inverse[2] * x + inverse[6] * y + inverse[10] * z + inverse[14]) / w,
  ];
}

// Where a click lands on the floor. The floor is the one surface whose
// height is known everywhere without reading the depth buffer, and it is
// also what a person means when they point at a room.
export function onFloor(viewProj, fx, fy, standing) {
  const inverse = invert(viewProj);

  if (!inverse) return null;

  const near = through(inverse, fx, fy, -1);
  const far = through(inverse, fx, fy, 1);
  const ray = [far[0] - near[0], far[1] - near[1], far[2] - near[2]];

  if (Math.abs(ray[2]) < 1e-6) return null;

  const t = -near[2] / ray[2];

  // Behind the eye, or so far off that the ray is skimming the floor: take
  // a few metres straight ahead instead of a point in the next county.
  if (t < 0 || t > 1.4) {
    const far2 = 5.0 / Math.hypot(ray[0], ray[1], ray[2]);

    return [near[0] + ray[0] * far2, near[1] + ray[1] * far2,
            Math.max(0, near[2] + ray[2] * far2)];
  }

  return [near[0] + ray[0] * t, near[1] + ray[1] * t, 0];
}

export class Eyes {
  constructor() {
    this.map = null;
    this.eye = null;
    this.look = null;
    this.count = 0;
  }

  async load(map) {
    if (this.map === map) return this.count > 0;

    this.map = map;
    this.eye = null;
    this.count = 0;

    const answer = await fetch(`data/${map}/views.json`);

    if (!answer.ok) return false;

    const got = await answer.json();
    this.eye = Float32Array.from(got.eye);
    this.look = Float32Array.from(got.look);
    this.frame = got.frame || [];
    this.count = got.count;

    return this.count > 0;
  }

  // Where the camera stood, in the viewer's own "places then colours"
  // shape, so the route can be drawn with the same shader as everything
  // else. Without it you are clicking blind: a spot with no picture looks
  // exactly like a spot with twenty.
  trail(tint = [86, 182, 255], only = -1) {
    const many = only >= 0 ? 1 : this.count;
    const bytes = new ArrayBuffer(many * 15);
    const places = new Float32Array(bytes, 0, many * 3);
    const tints = new Uint8Array(bytes, many * 12, many * 3);

    if (only >= 0) places.set(this.eye.subarray(only * 3, only * 3 + 3));
    else places.set(this.eye.subarray(0, many * 3));

    for (let i = 0; i < many; i++) {
      tints[i * 3] = tint[0];
      tints[i * 3 + 1] = tint[1];
      tints[i * 3 + 2] = tint[2];
    }

    return bytes;
  }

  // One picture, described. `spot` is only there to say how far away the
  // camera was from the place that was asked about; stepping along the
  // line asks about no place, so it has none.
  tell(index, spot = null, facing = false) {
    let away = null;

    if (spot) {
      away = Math.hypot(spot[0] - this.eye[index * 3],
                        spot[1] - this.eye[index * 3 + 1],
                        spot[2] - this.eye[index * 3 + 2]);
    }

    return {
      index,
      frame: this.frame[index],
      away,
      facing,
      height: this.eye[index * 3 + 2],
      url: `data/${this.map}/views/${String(index).padStart(5, "0")}.jpg`,
    };
  }

  // Is this picture one the drone had risen for -- is there another below
  // it at the same spot? Down on the floor the arrows travel; once it has
  // flown up, there is nowhere to travel to and looking round is the whole
  // point of being up there, so they spin instead.
  lifted(from) {
    if (from == null || from < 0) return false;

    const ex = this.eye[from * 3];
    const ey = this.eye[from * 3 + 1];
    const ez = this.eye[from * 3 + 2];

    for (let i = 0; i < this.count; i++) {
      if (this.eye[i * 3 + 2] >= ez - RISE) continue;
      if (Math.hypot(this.eye[i * 3] - ex, this.eye[i * 3 + 1] - ey) > SAME_SPOT) {
        continue;
      }

      return true;
    }

    return false;
  }

  // Turning on the spot: the pictures taken from this same place, at this
  // same height and the same tilt, in the order the drone swung round.
  spin(from, way) {
    if (from == null || from < 0) return null;

    const ex = this.eye[from * 3];
    const ey = this.eye[from * 3 + 1];
    const ez = this.eye[from * 3 + 2];
    const tilt = this.look[from * 3 + 2];

    const round = [];

    for (let i = 0; i < this.count; i++) {
      if (Math.abs(this.eye[i * 3 + 2] - ez) > RISE) continue;
      if (Math.abs(this.look[i * 3 + 2] - tilt) > 0.15) continue;
      if (Math.hypot(this.eye[i * 3] - ex, this.eye[i * 3 + 1] - ey) > SAME_SPOT) {
        continue;
      }

      round.push([Math.atan2(this.look[i * 3 + 1], this.look[i * 3]), i]);
    }

    if (round.length < 2) return null;

    round.sort((a, b) => a[0] - b[0]);

    const at = round.findIndex(([, i]) => i === from);

    if (at < 0) return null;

    const next = (at + (way === "on" ? 1 : round.length - 1)) % round.length;

    return round[next][1];
  }

  // The next picture one step away from `from`, in one of four directions.
  //
  // "on" and "back" walk the line the drone flew, in the order the pictures
  // were taken, skipping past the other looks it took without moving; at the
  // place it arrives, it keeps the gaze and the height it had, so stepping
  // feels like riding along rather than being spun around. "up" and "down"
  // stay where they are and change only the height. Nothing in a direction
  // means there is nothing there -- the end of the line, or the drone never
  // rose at that spot.
  step(from, way) {
    if (from == null || from < 0 || from >= this.count) return null;

    const ex = this.eye[from * 3];
    const ey = this.eye[from * 3 + 1];
    const ez = this.eye[from * 3 + 2];
    const lx = this.look[from * 3];
    const ly = this.look[from * 3 + 1];
    const lz = this.look[from * 3 + 2];

    const here = (i) => Math.hypot(this.eye[i * 3] - ex, this.eye[i * 3 + 1] - ey);
    const gaze = (i) => lx * this.look[i * 3] + ly * this.look[i * 3 + 1]
                        + lz * this.look[i * 3 + 2];

    if (way === "up" || way === "down") {
      let pick = -1;
      let least = 1e9;

      for (let i = 0; i < this.count; i++) {
        const dz = this.eye[i * 3 + 2] - ez;

        if (way === "up" ? dz <= RISE : dz >= -RISE) continue;
        if (here(i) > SAME_SPOT) continue;

        // The nearest height up or down, and among the pictures taken at
        // that height the one pointing most like the one being left.
        const cost = Math.abs(dz) - 0.25 * gaze(i);

        if (cost < least) { least = cost; pick = i; }
      }

      return pick < 0 ? null : pick;
    }

    const onwards = way === "on" ? 1 : -1;
    let i = from;

    do {
      i += onwards;

      if (i < 0 || i >= this.count) return null;
    } while (here(i) <= SAME_SPOT);

    const nx = this.eye[i * 3];
    const ny = this.eye[i * 3 + 1];
    let pick = i;
    let best = -1e9;

    for (let j = i; j >= 0 && j < this.count; j += onwards) {
      if (Math.hypot(this.eye[j * 3] - nx, this.eye[j * 3 + 1] - ny) > SAME_SPOT) break;

      const worth = gaze(j) - Math.abs(this.eye[j * 3 + 2] - ez);

      if (worth > best) { best = worth; pick = j; }
    }

    return pick;
  }

  // The blue dot under a click, if there is one: the camera place whose
  // dot, as drawn, the click landed on (`dotSize` is the drawn size in
  // device pixels at one metre). Several dots on top of each other: the
  // one nearest the viewer, as that is the one seen.
  dotAt(viewProj, px, py, width, height, dotSize, slack) {
    let pick = -1;
    let least = 1e9;

    for (let i = 0; i < this.count; i++) {
      const x = this.eye[i * 3];
      const y = this.eye[i * 3 + 1];
      const z = this.eye[i * 3 + 2];
      const m = viewProj;
      const w = m[3] * x + m[7] * y + m[11] * z + m[15];

      if (w <= 0.05) continue;

      const sx = ((m[0] * x + m[4] * y + m[8] * z + m[12]) / w * 0.5 + 0.5) * width;
      const sy = (1 - ((m[1] * x + m[5] * y + m[9] * z + m[13]) / w * 0.5 + 0.5)) * height;
      const reach = Math.max(dotSize / w / 2, 0) + slack;
      const off = Math.hypot(sx - px, sy - py);

      if (off > reach) continue;

      // Nearer the click first; among dots the click is on, nearer the eye.
      const cost = off / reach + 0.02 * w;

      if (cost < least) { least = cost; pick = i; }
    }

    return pick;
  }

  // Of the pictures taken at the same place as `index` (the drone stops and
  // looks round), the one pointing most the way `towards` points -- so the
  // picture is what you would see looking that way from the dot.
  facing(index, towards) {
    const ex = this.eye[index * 3];
    const ey = this.eye[index * 3 + 1];
    const ez = this.eye[index * 3 + 2];
    let pick = index;
    let best = -1e9;

    for (let i = 0; i < this.count; i++) {
      if (Math.abs(this.eye[i * 3 + 2] - ez) > RISE) continue;
      if (Math.hypot(this.eye[i * 3] - ex, this.eye[i * 3 + 1] - ey) > SAME_SPOT) continue;

      const along = towards[0] * this.look[i * 3] + towards[1] * this.look[i * 3 + 1]
                    + towards[2] * this.look[i * 3 + 2];

      if (along > best) { best = along; pick = i; }
    }

    return pick;
  }

  // The picture with the best look at `spot`: mostly how squarely it faces
  // the place, less a little for every metre it stood away from it.
  best(spot) {
    let pick = -1;
    let score = -1e9;
    let closest = -1;
    let least = 1e9;

    for (let i = 0; i < this.count; i++) {
      const dx = spot[0] - this.eye[i * 3];
      const dy = spot[1] - this.eye[i * 3 + 1];
      const dz = spot[2] - this.eye[i * 3 + 2];
      const far = Math.hypot(dx, dy, dz);

      if (far < least) { least = far; closest = i; }

      if (far > FURTHEST || far < NEAREST) continue;

      const towards = (dx * this.look[i * 3] + dy * this.look[i * 3 + 1]
                       + dz * this.look[i * 3 + 2]) / far;

      if (towards < FACING) continue;

      const worth = towards - WALK * far;

      if (worth > score) { score = worth; pick = i; }
    }

    if (pick < 0) pick = closest;

    if (pick < 0) return null;

    return this.tell(pick, spot, pick === closest && score < -1e8);
  }
}
