// The Gaussian splat scan: the photographed house, as hundreds of
// thousands of soft blobs.
//
// Every blob is an ellipsoid with a colour and a transparency. Drawing one
// means squashing that ellipsoid onto the screen -- which is an ellipse --
// and shading it with a Gaussian falloff. They must be drawn far to near,
// so the list is re-sorted whenever the camera has moved enough to matter.
// A counting sort over depth does that in a few milliseconds.

import { program, buffer } from "./gl.js";

const VERTEX = `#version 300 es
precision highp float;
precision highp int;

in vec2 corner;
in uint blob;

uniform sampler2D store;
uniform mat4 view;
uniform mat4 proj;
uniform vec2 viewport;
uniform vec2 focal;
uniform float cut;

out vec4 vTint;
out vec2 vOffset;

vec4 grab(uint index, int slot) {
  int at = int(index) * 4 + slot;
  return texelFetch(store, ivec2(at % 2048, at / 2048), 0);
}

void main() {
  vec4 middle = grab(blob, 0);                 // xyz, opacity

  if (middle.z > cut) {                        // the ceiling, taken off
    gl_Position = vec4(0.0, 0.0, 2.0, 1.0);
    return;
  }

  vec4 camera = view * vec4(middle.xyz, 1.0);
  vec4 clip = proj * camera;

  if (clip.w <= 0.2) {
    gl_Position = vec4(0.0, 0.0, 2.0, 1.0);
    return;
  }

  vec4 first = grab(blob, 1);                  // cov xx, xy, xz, yy
  vec4 second = grab(blob, 2);                 // cov yz, zz, -, -
  vec4 tint = grab(blob, 3);

  mat3 spread = mat3(
    first.x, first.y, first.z,
    first.y, first.w, second.x,
    first.z, second.x, second.y);

  // How the ellipsoid lands on the screen: the camera's own turn, then
  // the perspective divide, both as a small linear map.
  float depth = -camera.z;
  mat3 jacobian = mat3(
    focal.x / depth, 0.0, -focal.x * camera.x / (depth * depth),
    0.0, focal.y / depth, -focal.y * camera.y / (depth * depth),
    0.0, 0.0, 0.0);

  mat3 turn = mat3(view);
  mat3 together = transpose(turn) * transpose(jacobian);
  mat3 flat2d = transpose(together) * spread * together;

  float a = flat2d[0][0] + 0.3;
  float b = flat2d[0][1];
  float c = flat2d[1][1] + 0.3;

  float middleValue = 0.5 * (a + c);
  float span = length(vec2((a - c) * 0.5, b));
  float big = middleValue + span;
  float small = max(middleValue - span, 0.1);

  if (big < 0.15) {                            // smaller than a pixel
    gl_Position = vec4(0.0, 0.0, 2.0, 1.0);
    return;
  }

  vec2 along = normalize(vec2(b, big - a));
  vec2 major = min(sqrt(2.0 * big), 512.0) * along;
  vec2 minor = min(sqrt(2.0 * small), 512.0) * vec2(along.y, -along.x);

  vTint = tint;
  vOffset = corner * 2.0;

  vec2 slide = (corner.x * 2.0 * major + corner.y * 2.0 * minor) / viewport * 2.0;

  gl_Position = vec4(clip.xy / clip.w + slide, 0.0, 1.0);
}`;

const FRAGMENT = `#version 300 es
precision highp float;

in vec4 vTint;
in vec2 vOffset;
out vec4 shade;
uniform float grey;

void main() {
  float power = -dot(vOffset, vOffset);

  if (power < -5.0) discard;

  float alpha = exp(power) * vTint.a;

  // Grey: the same blobs, their colour taken out, their light kept.
  vec3 tint = mix(vTint.rgb, vec3(dot(vTint.rgb, vec3(0.299, 0.587, 0.114))), grey);
  shade = vec4(tint * alpha, alpha);      // already multiplied through
}`;

const WIDTH = 2048;

export class Splat {
  constructor(gl) {
    this.gl = gl;
    this.program = program(gl, VERTEX, FRAGMENT);
    this.count = 0;
    this.lastEye = null;
  }

  load(bytes) {
    const gl = this.gl;
    const count = Math.floor(bytes.byteLength / 32);
    const asFloat = new Float32Array(bytes);
    const asByte = new Uint8Array(bytes);

    this.count = count;
    this.centres = new Float32Array(count * 3);

    const store = new Float32Array(count * 16);   // 4 texels a blob

    for (let i = 0; i < count; i++) {
      const f = i * 8;
      const b = i * 32;

      const px = asFloat[f], py = asFloat[f + 1], pz = asFloat[f + 2];
      const sx = asFloat[f + 3], sy = asFloat[f + 4], sz = asFloat[f + 5];

      this.centres[i * 3] = px;
      this.centres[i * 3 + 1] = py;
      this.centres[i * 3 + 2] = pz;

      // The turn, back from the bytes it was packed into.
      const w = (asByte[b + 28] - 128) / 128;
      const x = (asByte[b + 29] - 128) / 128;
      const y = (asByte[b + 30] - 128) / 128;
      const z = (asByte[b + 31] - 128) / 128;

      const rotation = [
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
      ];

      // cov = (R S)(R S)^T, with S the three sizes down the diagonal.
      const m = [
        rotation[0] * sx, rotation[1] * sy, rotation[2] * sz,
        rotation[3] * sx, rotation[4] * sy, rotation[5] * sz,
        rotation[6] * sx, rotation[7] * sy, rotation[8] * sz,
      ];

      const xx = m[0] * m[0] + m[1] * m[1] + m[2] * m[2];
      const xy = m[0] * m[3] + m[1] * m[4] + m[2] * m[5];
      const xz = m[0] * m[6] + m[1] * m[7] + m[2] * m[8];
      const yy = m[3] * m[3] + m[4] * m[4] + m[5] * m[5];
      const yz = m[3] * m[6] + m[4] * m[7] + m[5] * m[8];
      const zz = m[6] * m[6] + m[7] * m[7] + m[8] * m[8];

      const at = i * 16;
      store[at] = px; store[at + 1] = py; store[at + 2] = pz;
      store[at + 3] = asByte[b + 27] / 255;

      store[at + 4] = xx; store[at + 5] = xy; store[at + 6] = xz; store[at + 7] = yy;
      store[at + 8] = yz; store[at + 9] = zz;

      // The house was scanned under its own dim lamps. A gentle lift makes
      // it readable to walk through without touching the geometry.
      store[at + 12] = (asByte[b + 24] / 255) ** (1 / 1.55);
      store[at + 13] = (asByte[b + 25] / 255) ** (1 / 1.55);
      store[at + 14] = (asByte[b + 26] / 255) ** (1 / 1.55);
      store[at + 15] = asByte[b + 27] / 255;
    }

    const rows = Math.ceil((count * 4) / WIDTH);
    const padded = new Float32Array(WIDTH * rows * 4);
    padded.set(store.subarray(0, Math.min(store.length, padded.length)));

    this.texture = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, this.texture);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, WIDTH, rows, 0, gl.RGBA,
                  gl.FLOAT, padded);

    this.holder = gl.createVertexArray();
    gl.bindVertexArray(this.holder);

    buffer(gl, new Float32Array([-0.5, -0.5, 0.5, -0.5, -0.5, 0.5, 0.5, 0.5]));
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);

    this.order = new Uint32Array(count);

    for (let i = 0; i < count; i++) this.order[i] = i;

    this.orderBuffer = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.orderBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, this.order, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribIPointer(1, 1, gl.UNSIGNED_INT, 0, 0);
    gl.vertexAttribDivisor(1, 1);

    gl.bindVertexArray(null);

    this.depths = new Int32Array(count);

    // Where the scan actually is, ignoring the few blobs that wandered.
    const axis = [0, 1, 2].map((k) => {
      const values = Float32Array.from(
        { length: Math.min(count, 20000) },
        (_, i) => this.centres[((i * 7919) % count) * 3 + k]).sort();
      const low = values[Math.floor(values.length * 0.02)];
      const high = values[Math.floor(values.length * 0.98)];

      return [low, high];
    });

    this.middle = axis.map(([low, high]) => (low + high) / 2);
    this.span = Math.max(axis[0][1] - axis[0][0], axis[1][1] - axis[1][0]);

    return count;
  }

  // Far to near, by counting sort: no comparisons, one pass to tally and
  // one to place, which is what makes this quick enough to do while moving.
  sort(view) {
    const count = this.count;
    const centres = this.centres;
    const depths = this.depths;

    let least = Infinity;
    let most = -Infinity;

    for (let i = 0; i < count; i++) {
      const away = view[2] * centres[i * 3] + view[6] * centres[i * 3 + 1]
        + view[10] * centres[i * 3 + 2];
      const whole = away * 4096 | 0;

      depths[i] = whole;

      if (whole < least) least = whole;
      if (whole > most) most = whole;
    }

    const buckets = 65536;
    const spread = Math.max(most - least, 1);
    const tally = new Uint32Array(buckets);

    for (let i = 0; i < count; i++) {
      depths[i] = ((depths[i] - least) / spread * (buckets - 1)) | 0;
      tally[depths[i]]++;
    }

    let running = 0;

    for (let i = 0; i < buckets; i++) {
      const held = tally[i];
      tally[i] = running;
      running += held;
    }

    for (let i = 0; i < count; i++) this.order[tally[depths[i]]++] = i;

    const gl = this.gl;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.orderBuffer);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, this.order);
  }

  draw(view, proj, viewport, focal, cut, eye, grey = 0) {
    if (!this.count) return;

    const gl = this.gl;

    if (!this.lastEye || Math.hypot(eye[0] - this.lastEye[0], eye[1] - this.lastEye[1],
                                    eye[2] - this.lastEye[2]) > 0.08
        || this.turned !== view[2] + view[6] + view[10]) {
      this.sort(view);
      this.lastEye = eye.slice();
      this.turned = view[2] + view[6] + view[10];
    }

    gl.useProgram(this.program);
    gl.bindVertexArray(this.holder);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.texture);
    gl.uniform1i(gl.getUniformLocation(this.program, "store"), 0);

    gl.uniformMatrix4fv(gl.getUniformLocation(this.program, "view"), false, view);
    gl.uniformMatrix4fv(gl.getUniformLocation(this.program, "proj"), false, proj);
    gl.uniform2fv(gl.getUniformLocation(this.program, "viewport"), viewport);
    gl.uniform2fv(gl.getUniformLocation(this.program, "focal"), focal);
    gl.uniform1f(gl.getUniformLocation(this.program, "cut"), cut);
    gl.uniform1f(gl.getUniformLocation(this.program, "grey"), grey);

    gl.disable(gl.DEPTH_TEST);
    gl.enable(gl.BLEND);
    gl.blendFuncSeparate(gl.ONE, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);

    gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, this.count);

    gl.disable(gl.BLEND);
    gl.enable(gl.DEPTH_TEST);
    gl.bindVertexArray(null);
  }
}
