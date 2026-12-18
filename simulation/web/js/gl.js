// The small amount of WebGL and matrix work everything else needs.
// No libraries: this page has to keep working on its own.

export function context(canvas) {
  const gl = canvas.getContext("webgl2", {
    antialias: false, alpha: false, premultipliedAlpha: false,
  });

  if (!gl) throw new Error("This browser has no WebGL 2.");

  return gl;
}

export function program(gl, vertexSource, fragmentSource) {
  const build = (kind, source) => {
    const shader = gl.createShader(kind);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);

    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
      throw new Error(gl.getShaderInfoLog(shader));
    }

    return shader;
  };

  const made = gl.createProgram();
  gl.attachShader(made, build(gl.VERTEX_SHADER, vertexSource));
  gl.attachShader(made, build(gl.FRAGMENT_SHADER, fragmentSource));
  gl.linkProgram(made);

  if (!gl.getProgramParameter(made, gl.LINK_STATUS)) {
    throw new Error(gl.getProgramInfoLog(made));
  }

  return made;
}

export function buffer(gl, data, target = gl.ARRAY_BUFFER) {
  const made = gl.createBuffer();
  gl.bindBuffer(target, made);
  gl.bufferData(target, data, gl.STATIC_DRAW);

  return made;
}

// ---------------------------------------------------------------------------
// Matrices, column-major, the way WebGL wants them
// ---------------------------------------------------------------------------

export function multiply(a, b) {
  const out = new Float32Array(16);

  for (let col = 0; col < 4; col++) {
    for (let row = 0; row < 4; row++) {
      let sum = 0;

      for (let k = 0; k < 4; k++) sum += a[k * 4 + row] * b[col * 4 + k];

      out[col * 4 + row] = sum;
    }
  }

  return out;
}

export function perspective(fovY, aspect, near, far) {
  const f = 1 / Math.tan(fovY / 2);

  return new Float32Array([
    f / aspect, 0, 0, 0,
    0, f, 0, 0,
    0, 0, (far + near) / (near - far), -1,
    0, 0, (2 * far * near) / (near - far), 0,
  ]);
}

const subtract = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1],
                         a[2] * b[0] - a[0] * b[2],
                         a[0] * b[1] - a[1] * b[0]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

function unit(v) {
  const length = Math.hypot(v[0], v[1], v[2]) || 1;

  return [v[0] / length, v[1] / length, v[2] / length];
}

export function lookAt(eye, at, up) {
  const back = unit(subtract(eye, at));
  const right = unit(cross(up, back));
  const over = cross(back, right);

  return new Float32Array([
    right[0], over[0], back[0], 0,
    right[1], over[1], back[1], 0,
    right[2], over[2], back[2], 0,
    -dot(right, eye), -dot(over, eye), -dot(back, eye), 1,
  ]);
}
