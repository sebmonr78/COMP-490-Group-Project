// The flat maps: a picture you can push around and zoom into.

export class Flat {
  constructor(canvas) {
    this.canvas = canvas;
    this.ink = canvas.getContext("2d");
    this.picture = null;
    this.scale = 1;
    this.at = [0, 0];
    this.listen();
  }

  async show(url) {
    const picture = new Image();

    await new Promise((done, failed) => {
      picture.onload = done;
      picture.onerror = failed;
      picture.src = url;
    });

    this.picture = picture;
    this.fit();
  }

  fit() {
    if (!this.picture) return;

    const canvas = this.canvas;
    this.scale = Math.min(canvas.width / this.picture.width,
                          canvas.height / this.picture.height) * 0.95;
    this.at = [(canvas.width - this.picture.width * this.scale) / 2,
               (canvas.height - this.picture.height * this.scale) / 2];
    this.paint();
  }

  paint() {
    const { ink, canvas } = this;

    ink.setTransform(1, 0, 0, 1, 0, 0);
    ink.fillStyle = "#121318";
    ink.fillRect(0, 0, canvas.width, canvas.height);

    if (!this.picture) return;

    ink.imageSmoothingEnabled = this.scale < 3;
    ink.setTransform(this.scale, 0, 0, this.scale, this.at[0], this.at[1]);
    ink.drawImage(this.picture, 0, 0);

    // Whatever is drawn over the map (things, a room, the ruler), in the
    // picture's own pixels, so it moves and zooms with it.
    if (this.overlay) this.overlay(ink, this);
  }

  // Where a click on the page is, in the picture's own pixels.
  toPicture(clientX, clientY) {
    const box = this.canvas.getBoundingClientRect();
    const ratio = this.canvas.width / box.width;

    return [((clientX - box.left) * ratio - this.at[0]) / this.scale,
            ((clientY - box.top) * ratio - this.at[1]) / this.scale];
  }

  listen() {
    const canvas = this.canvas;
    let dragging = false;
    let lastX = 0;
    let lastY = 0;

    canvas.addEventListener("pointerdown", (event) => {
      dragging = true;
      lastX = event.clientX;
      lastY = event.clientY;
      canvas.setPointerCapture(event.pointerId);
    });

    canvas.addEventListener("pointerup", (event) => {
      dragging = false;
      canvas.releasePointerCapture(event.pointerId);
    });

    canvas.addEventListener("pointermove", (event) => {
      // `still`: the page is drawing on the map (a region), not moving it.
      if (!dragging || this.still) return;

      const ratio = canvas.width / canvas.clientWidth;

      this.at[0] += (event.clientX - lastX) * ratio;
      this.at[1] += (event.clientY - lastY) * ratio;
      lastX = event.clientX;
      lastY = event.clientY;
      this.paint();
    });

    canvas.addEventListener("wheel", (event) => {
      event.preventDefault();

      // Zoom about the pointer, so what is under it stays under it.
      const box = canvas.getBoundingClientRect();
      const ratio = canvas.width / canvas.clientWidth;
      const x = (event.clientX - box.left) * ratio;
      const y = (event.clientY - box.top) * ratio;
      const by = event.deltaY < 0 ? 1.15 : 1 / 1.15;
      const next = Math.max(0.05, Math.min(40, this.scale * by));
      const real = next / this.scale;

      this.at[0] = x - (x - this.at[0]) * real;
      this.at[1] = y - (y - this.at[1]) * real;
      this.scale = next;
      this.paint();
    }, { passive: false });
  }

  zoom(by) {
    const canvas = this.canvas;
    const x = canvas.width / 2;
    const y = canvas.height / 2;
    const next = Math.max(0.05, Math.min(40, this.scale * by));
    const real = next / this.scale;

    this.at[0] = x - (x - this.at[0]) * real;
    this.at[1] = y - (y - this.at[1]) * real;
    this.scale = next;
    this.paint();
  }
}
