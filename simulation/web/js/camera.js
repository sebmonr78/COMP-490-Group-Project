// Two ways to look: circling the house from outside, or standing in it.

import { lookAt, perspective } from "./gl.js";

const EYE = 1.55;                 // metres: how tall the walker is
const STEP = 2.6;                 // metres a second
const TURN = 1.7;                 // radians a second, turning on the spot
const RISE = 1.5;                 // metres a second, floating up or down
const LOW = 0.2;                  // how near the floor floating may bring you
const HIGH = 7.0;                 // and how far above it
const SLIDE = 7.0;                // metres across a full drag of the wheel
const UP = [0, 0, 1];

export class Camera {
  constructor(canvas, middle, span) {
    this.canvas = canvas;
    this.middle = [middle[0], middle[1], 1.2];
    this.distance = span * 1.1;
    this.yaw = -2.2;
    this.pitch = 0.95;
    this.mode = "orbit";
    this.walker = [middle[0], middle[1], EYE];
    this.held = new Set();
    this.listen();
  }

  // Point the camera at one part of the house: the scan covers less than
  // the plan does, so framing the whole plan would leave it a speck.
  frameOn(middle, span) {
    this.middle = [middle[0], middle[1], Math.min(middle[2], 1.4)];
    this.distance = Math.max(span * 1.1, 4);
    this.walker = [middle[0], middle[1], EYE];
  }

  eye() {
    if (this.mode === "walk") return this.walker.slice();

    const flat = Math.cos(this.pitch) * this.distance;

    return [
      this.middle[0] + flat * Math.cos(this.yaw),
      this.middle[1] + flat * Math.sin(this.yaw),
      this.middle[2] + Math.sin(this.pitch) * this.distance,
    ];
  }

  ahead() {
    const flat = Math.cos(this.pitch);

    return [flat * Math.cos(this.yaw), flat * Math.sin(this.yaw), Math.sin(this.pitch)];
  }

  view() {
    if (this.mode === "walk") {
      const to = this.ahead();
      const eye = this.walker;

      return lookAt(eye, [eye[0] + to[0], eye[1] + to[1], eye[2] + to[2]], UP);
    }

    return lookAt(this.eye(), this.middle, UP);
  }

  projection(width, height) {
    this.fov = this.mode === "walk" ? 1.15 : 0.8;

    return perspective(this.fov, width / height, 0.05, 200);
  }

  focal(width, height) {
    const f = height / (2 * Math.tan(this.fov / 2));

    return new Float32Array([f, f]);
  }

  // Walking looks forward, so the pitch runs the other way round from the
  // one that circles the house. This keeps both pointing sensibly.
  stand() {
    const eye = this.eye();

    this.mode = "walk";
    // Standing puts you INSIDE, at what you were looking at -- not out
    // where the camera was circling the house from.
    this.walker = [this.middle[0], this.middle[1], EYE];
    this.pitch = -0.15;
    this.yaw = Math.atan2(this.middle[1] - eye[1], this.middle[0] - eye[0]);
  }

  circle() {
    this.mode = "orbit";
    this.pitch = 0.95;
    this.middle = [this.walker[0], this.walker[1], 1.2];
    this.distance = Math.max(this.distance, 6);
  }

  move(seconds) {
    if (this.mode !== "walk") return;

    const keys = this.held;
    const hurry = keys.has("shift") ? 2.5 : 1;

    // Turning on the spot and floating need no ground under them -- a
    // drone does both standing still -- so they come before the walking
    // keys have their say.
    if (keys.has("q")) this.yaw += TURN * seconds * hurry;
    if (keys.has("e")) this.yaw -= TURN * seconds * hurry;

    let lift = 0;

    if (keys.has("1")) lift += 1;
    if (keys.has("0")) lift -= 1;

    if (lift) {
      this.walker[2] = Math.max(LOW, Math.min(HIGH,
        this.walker[2] + lift * RISE * seconds * hurry));
    }

    let forward = 0;
    let side = 0;

    if (keys.has("w") || keys.has("arrowup")) forward += 1;
    if (keys.has("s") || keys.has("arrowdown")) forward -= 1;
    if (keys.has("d") || keys.has("arrowright")) side += 1;
    if (keys.has("a") || keys.has("arrowleft")) side -= 1;

    if (!forward && !side) return;

    const pace = STEP * seconds * hurry;
    const cos = Math.cos(this.yaw);
    const sin = Math.sin(this.yaw);

    this.walker[0] += (cos * forward + sin * side) * pace;
    this.walker[1] += (sin * forward - cos * side) * pace;
  }

  listen() {
    const canvas = this.canvas;
    let dragging = false;
    let lastX = 0;
    let lastY = 0;
    let button = 0;

    canvas.addEventListener("pointerdown", (event) => {
      if (event.button === 1) event.preventDefault();      // no autoscroll

      dragging = true;
      button = event.button;
      lastX = event.clientX;
      lastY = event.clientY;
      canvas.setPointerCapture(event.pointerId);
    });

    canvas.addEventListener("pointerup", (event) => {
      dragging = false;
      canvas.releasePointerCapture(event.pointerId);
    });

    canvas.addEventListener("pointermove", (event) => {
      if (!dragging) return;

      const dx = (event.clientX - lastX) / canvas.clientWidth;
      const dy = (event.clientY - lastY) / canvas.clientHeight;

      lastX = event.clientX;
      lastY = event.clientY;

      const shoving = button === 1 || button === 2;       // wheel or right

      if (shoving) {
        const sin = Math.sin(this.yaw);
        const cos = Math.cos(this.yaw);
        const place = this.mode === "walk" ? this.walker : this.middle;
        const reach = this.mode === "walk" ? SLIDE : this.distance;

        place[0] += (sin * dx - cos * dy * 0.6) * reach;
        place[1] += (-cos * dx - sin * dy * 0.6) * reach;

        return;
      }

      if (this.mode === "walk") {
        this.yaw -= dx * 3.0;
        this.pitch = Math.max(-1.4, Math.min(1.4, this.pitch - dy * 3.0));
      } else {
        this.yaw -= dx * 4.0;
        this.pitch = Math.max(0.05, Math.min(1.5, this.pitch + dy * 3.0));
      }
    });

    canvas.addEventListener("contextmenu", (event) => event.preventDefault());

    canvas.addEventListener("wheel", (event) => {
      event.preventDefault();

      if (this.mode === "walk") {
        const to = this.ahead();
        const pace = -Math.sign(event.deltaY) * 0.5;

        this.walker[0] += to[0] * pace;
        this.walker[1] += to[1] * pace;
      } else {
        this.distance = Math.max(1.5, Math.min(120,
          this.distance * (1 + Math.sign(event.deltaY) * 0.12)));
      }
    }, { passive: false });

    addEventListener("keydown", (event) => {
      this.held.add(event.key.toLowerCase());

      if (["w", "a", "s", "d"].includes(event.key.toLowerCase())
          && this.mode === "walk") event.preventDefault();
    });

    addEventListener("keyup", (event) => this.held.delete(event.key.toLowerCase()));
    addEventListener("blur", () => this.held.clear());
  }
}
