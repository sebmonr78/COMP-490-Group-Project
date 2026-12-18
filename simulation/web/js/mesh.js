// Solid rooms and loose points: both are "positions then colours" in one
// file, so one loader and two small shaders cover every 3D form but the
// splat scan.

import { program, buffer } from "./gl.js";

const SOLID_VERTEX = `#version 300 es
in vec3 place;
in vec3 tint;
uniform mat4 viewProj;
out vec3 vTint;
out vec3 vPlace;

void main() {
  vTint = tint;
  vPlace = place;
  gl_Position = viewProj * vec4(place, 1.0);
}`;

// The normal is read off the triangle itself, with the derivatives the GPU
// already has, so nothing has to store normals or keep them in step.
const SOLID_FRAGMENT = `#version 300 es
precision highp float;
in vec3 vTint;
in vec3 vPlace;
uniform float grey;
uniform float cut;
out vec4 shade;

void main() {
  vec3 normal = normalize(cross(dFdx(vPlace), dFdy(vPlace)));
  float key = max(dot(normal, normalize(vec3(0.35, -0.55, 0.76))), 0.0);
  float fill = max(dot(normal, normalize(vec3(-0.7, 0.45, 0.25))), 0.0);
  float light = 0.45 + 0.42 * key + 0.13 * fill;

  if (vPlace.z > cut) discard;

  float level = dot(vTint, vec3(0.299, 0.587, 0.114));
  vec3 colour = mix(vTint, vec3(0.55 + 0.3 * level), grey);

  // What the meshes carry is REFLECTANCE -- what a surface is, not what it
  // looks like. A real render multiplies that by the light in the room,
  // which is mostly brighter than 1; without the step, a cream wall reads
  // as mud and the whole house looks like porridge. This curve is that
  // missing exposure: black stays black, white stays white, and the middle
  // is lifted the way an eye lifts it.
  shade = vec4(pow(colour * light, vec3(0.72)), 1.0);
}`;

// Glass: a highlighter's see-through colour over what it marks (the changes
// between two scans). Flat colour, a touch of light so a block still reads
// as a block, `alpha` of it over what is behind.
const GLASS_FRAGMENT = `#version 300 es
precision highp float;
in vec3 vTint;
in vec3 vPlace;
uniform float alpha;
uniform float cut;
out vec4 shade;

void main() {
  if (vPlace.z > cut) discard;
  vec3 normal = normalize(cross(dFdx(vPlace), dFdy(vPlace)));
  float up = abs(normal.z);
  shade = vec4(vTint * (0.85 + 0.25 * up), alpha);
}`;

const POINT_VERTEX = `#version 300 es
in vec3 place;
in vec3 tint;
uniform mat4 viewProj;
uniform float size;
out vec3 vTint;
out float vHigh;

void main() {
  vTint = tint;
  vHigh = place.z;
  gl_Position = viewProj * vec4(place, 1.0);
  gl_PointSize = max(size / max(gl_Position.w, 0.1), 1.0);
}`;

const POINT_FRAGMENT = `#version 300 es
precision highp float;
in vec3 vTint;
in float vHigh;
uniform float grey;
uniform float cut;
out vec4 shade;

void main() {
  vec2 off = gl_PointCoord - 0.5;

  if (dot(off, off) > 0.25) discard;          // round points, not squares

  // Taking the roof off has to mean every form, not just the solid ones.
  // A point cloud kept its ceiling whatever the button said, so looking
  // down at the house you saw the underside of the lid and nothing else.
  if (vHigh > cut) discard;

  float level = dot(vTint, vec3(0.299, 0.587, 0.114));
  vec3 colour = mix(vTint, vec3(0.55 + 0.3 * level), grey);

  shade = vec4(pow(colour, vec3(0.85)), 1.0);
}`;

export class Shapes {
  constructor(gl) {
    this.gl = gl;
    this.solid = program(gl, SOLID_VERTEX, SOLID_FRAGMENT);
    this.points = program(gl, POINT_VERTEX, POINT_FRAGMENT);
    this.glass = program(gl, SOLID_VERTEX, GLASS_FRAGMENT);
  }

  // See-through triangles: blended over what is drawn, not hiding each other
  // (no depth written), still hidden behind walls nearer the eye.
  drawGlass(shape, viewProj, { alpha = 0.35, cut = 99 } = {}) {
    const gl = this.gl;
    const blending = gl.isEnabled(gl.BLEND);

    gl.useProgram(this.glass);
    gl.bindVertexArray(shape.holder);
    gl.uniformMatrix4fv(gl.getUniformLocation(this.glass, "viewProj"), false, viewProj);
    gl.uniform1f(gl.getUniformLocation(this.glass, "alpha"), alpha);
    gl.uniform1f(gl.getUniformLocation(this.glass, "cut"), cut);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.depthMask(false);
    gl.drawArrays(gl.TRIANGLES, 0, shape.count);
    gl.depthMask(true);
    if (!blending) gl.disable(gl.BLEND);
    gl.bindVertexArray(null);
  }

  // One file: count * 3 float32 places, then count * 3 uint8 colours.
  load(bytes) {
    const gl = this.gl;
    const count = bytes.byteLength / 15;
    const places = new Float32Array(bytes, 0, count * 3);
    const tints = new Uint8Array(bytes, count * 12, count * 3);

    const holder = gl.createVertexArray();
    gl.bindVertexArray(holder);

    buffer(gl, places);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);

    buffer(gl, tints);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.UNSIGNED_BYTE, true, 0, 0);

    gl.bindVertexArray(null);

    return { holder, count, places };
  }

  draw(shape, viewProj, { grey = 0, asPoints = false, size = 900,
                          cut = 99 } = {}) {
    const gl = this.gl;
    const made = asPoints ? this.points : this.solid;

    gl.useProgram(made);
    gl.bindVertexArray(shape.holder);
    gl.uniformMatrix4fv(gl.getUniformLocation(made, "viewProj"), false, viewProj);
    gl.uniform1f(gl.getUniformLocation(made, "grey"), grey);
    gl.uniform1f(gl.getUniformLocation(made, "cut"), cut);

    if (asPoints) gl.uniform1f(gl.getUniformLocation(made, "size"), size);

    gl.drawArrays(asPoints ? gl.POINTS : gl.TRIANGLES, 0, shape.count);
    gl.bindVertexArray(null);
  }
}

export async function fetchShape(shapes, url) {
  const answer = await fetch(url);

  if (!answer.ok) return null;

  return shapes.load(await answer.arrayBuffer());
}
