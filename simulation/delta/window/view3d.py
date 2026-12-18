"""Draw the brain's replica -- coloured 5 cm cubes -- from an orbiting camera.

Plain NumPy, no OpenGL: every cube's centre is projected into the picture
and drawn as a small square, with a depth buffer, so near things hide far
ones. It needs nothing from the graphics driver, which under WSL is the part
most likely to go wrong. A few hundred thousand cubes take tens of
milliseconds, so they are drawn again only when the cubes or the view
change; the drone's marks go on a copy every frame.

The camera orbits a point (the replica's middle, or the drone): drag to turn
it, scroll to come closer. Coordinates are the brain's: x and y on the
floor, z up from it.
"""

import collections
import copy
import faulthandler
import math
import multiprocessing
import os
import sys
import time
from multiprocessing import shared_memory

import cv2
import numpy as np

FIELD_OF_VIEW = math.radians(60.0)


class OrbitView:
    """Where the replica is looked at from, and the picture of it."""

    def __init__(self):
        self.yaw = math.radians(-60.0)        # around the target, anticlockwise from +x
        self.pitch = math.radians(35.0)       # above the floor
        self.distance = 12.0
        self.target = np.zeros(3, np.float32)
        self.follow = True                    # keep the drone in the middle
        self.follow_step = 0.5                # ...re-centring only every this many metres
        self._cached = None                   # (view, picture of the cubes)

    # -----------------------------------------------------------------
    # Steering
    # -----------------------------------------------------------------

    def drag(self, dx, dy):
        """A mouse drag of (dx, dy) pixels turns the view."""
        self.yaw -= dx * 0.008
        self.pitch = min(math.radians(89.0), max(math.radians(-10.0), self.pitch + dy * 0.008))

    def zoom(self, steps):
        """Scroll: closer (positive) or further."""
        self.distance = min(80.0, max(1.5, self.distance * (0.88 ** steps)))

    def look_at(self, point):
        """Centre on a point -- once it is follow_step away from the
        centre: re-centring on every 5 cm the drone moves meant drawing
        every cube again on every frame."""
        point = np.asarray(point, np.float32)

        if np.linalg.norm(point - self.target) >= self.follow_step:
            self.target = point

    # -----------------------------------------------------------------
    # Drawing
    # -----------------------------------------------------------------

    def render(self, centres, colours, size, voxel=0.05, markers=(), version=None):
        """The picture, (height, width, 3) uint8 RGB.

        `version` names the cubes: the same version, size and view give the
        same picture, so the cubes are drawn only when one of those changed.
        `markers` -- (xyz, rgb, radius px), the drone where it believes it
        is and where it really is -- are drawn on a copy every time.
        """
        view = (version, tuple(size), self.yaw, self.pitch, self.distance, tuple(self.target.tolist()))

        if self._cached is None or self._cached[0] != view:
            self._cached = (view, self._draw_cubes(centres, colours, size, voxel))

        # Without marks, the cached picture itself -- the same object until
        # it is drawn again, which tells the caller nothing changed.
        if not markers:
            return self._cached[1]

        image = self._cached[1].copy()

        for xyz, rgb, radius in markers:
            point = self.project(xyz, size)

            if point is not None:
                cv2.circle(image, point, radius, tuple(int(c) for c in rgb), 2, cv2.LINE_AA)

        return image

    def project(self, xyz, size):
        """Where a point lands in a picture of `size`, or None if it is
        behind the camera."""
        width, height = size
        eye, rotation = self._camera()
        focal = (width / 2.0) / math.tan(FIELD_OF_VIEW / 2.0)
        camera = (np.asarray(xyz, np.float32) - eye) @ rotation.T

        if camera[2] <= 0.2:
            return None

        return (int(focal * camera[0] / camera[2] + width / 2.0),
                int(focal * camera[1] / camera[2] + height / 2.0))

    def _draw_cubes(self, centres, colours, size, voxel):
        width, height = size
        image = np.zeros((height, width, 3), np.uint8)
        image[:] = (18, 20, 26)

        eye, rotation = self._camera()
        focal = (width / 2.0) / math.tan(FIELD_OF_VIEW / 2.0)

        self._floor_grid(image, eye, rotation, focal)

        if not len(centres):
            return image

        camera = (centres - eye) @ rotation.T            # x right, y down, z forward
        ahead = camera[:, 2] > 0.2
        camera, shade = camera[ahead], colours[ahead]

        u = (focal * camera[:, 0] / camera[:, 2] + width / 2.0).astype(np.int32)
        v = (focal * camera[:, 1] / camera[:, 2] + height / 2.0).astype(np.int32)
        depth = camera[:, 2]

        # A cube is about voxel * focal / depth pixels across.
        radius = np.clip(np.round(voxel * focal / depth / 2.0), 0, 3).astype(np.int32)
        inside = (u >= -3) & (u < width + 3) & (v >= -3) & (v < height + 3)
        u, v, depth, radius, shade = u[inside], v[inside], depth[inside], radius[inside], shade[inside]

        if not len(u):
            return image

        # Furthest first -- which also puts the radii in rising order, as a
        # nearer cube is a bigger square: the cubes with a square at least r
        # wide are then simply the ones from first[r] on.
        order = np.argsort(-depth)
        u, v, depth, radius, shade = u[order], v[order], depth[order], radius[order], shade[order]
        first = np.searchsorted(radius, np.arange(4))

        # One pass per pixel of the square, each pixel kept only where it is
        # nearer than what is there already. Within a pass the nearest is
        # written last, so it is the one left.
        zbuffer = np.full(width * height, np.inf, np.float32)
        flat = image.reshape(-1, 3)

        for du in range(-3, 4):
            for dv in range(-3, 4):
                start = first[max(abs(du), abs(dv))]

                if start >= len(u):
                    continue

                x, y = u[start:] + du, v[start:] + dv
                ok = (x >= 0) & (x < width) & (y >= 0) & (y < height)
                pixel = (y * width + x)[ok]
                d = depth[start:][ok]
                nearer = d < zbuffer[pixel]
                pixel, d = pixel[nearer], d[nearer]
                zbuffer[pixel] = d
                flat[pixel] = shade[start:][ok][nearer]

        return image

    def snapshot(self):
        """A copy of the view as it is now, to draw from while this one
        goes on being turned."""
        view = copy.copy(self)
        view.target = self.target.copy()
        view._cached = None
        return view

    def _camera(self):
        """Eye position, and the rotation from world to camera axes."""
        offset = np.array([
            math.cos(self.pitch) * math.cos(self.yaw),
            math.cos(self.pitch) * math.sin(self.yaw),
            math.sin(self.pitch),
        ], np.float32) * self.distance
        eye = self.target + offset

        forward = -offset / np.linalg.norm(offset)
        right = np.cross(forward, [0.0, 0.0, 1.0])
        right /= max(np.linalg.norm(right), 1e-6)
        down = np.cross(forward, right)

        return eye, np.stack([right, down, forward]).astype(np.float32)

    def _floor_grid(self, image, eye, rotation, focal):
        """Faint metre lines on the floor around the target, for scale."""
        height, width = image.shape[:2]
        cx, cy = round(float(self.target[0])), round(float(self.target[1]))

        for n in range(-15, 16):
            for a, b in (((cx + n, cy - 15), (cx + n, cy + 15)), ((cx - 15, cy + n), (cx + 15, cy + n))):
                ends = []

                for x, y in (a, b):
                    camera = (np.array([x, y, 0.0], np.float32) - eye) @ rotation.T
                    ends.append(camera)

                p, q = ends

                # Clip the line to in front of the camera.
                if p[2] < 0.2 and q[2] < 0.2:
                    continue

                if p[2] < 0.2 or q[2] < 0.2:
                    t = (0.2 - p[2]) / (q[2] - p[2])
                    clipped = p + t * (q - p)
                    p, q = (clipped, q) if p[2] < 0.2 else (p, clipped)

                points = [(int(focal * c[0] / c[2] + width / 2.0), int(focal * c[1] / c[2] + height / 2.0)) for c in (p, q)]
                cv2.line(image, points[0], points[1], (38, 42, 52), 1, cv2.LINE_AA)


# A picture taking longer than this is a painter stuck, not a slow one (the
# slowest seen at 4K was under half a second): it is started again, up to
# MAX_RESTARTS times.
STUCK_SECONDS = 10.0
MAX_RESTARTS = 5


class Painter:
    """Draws an OrbitView's pictures in a process of its own.

    A few hundred thousand cubes take 100-450 ms to draw at 4K, and the view
    changes every half metre the drone moves when it follows it: drawn in
    the window's own loop, that took the whole simulation down with it.

    On a thread of the window's it froze everything instead. On 28 Oct the
    painter thread ran at 100% for over ten minutes while the window's loop
    and the thread reading the brain's messages waited on Python's lock and
    never moved: the window would not even close, 15 MB of the brain's news
    piled up unread, and the brain, blocked sending more, stopped too. A
    process has a lock of its own: whatever a picture does in there, the
    window goes on.

    The window asks whenever the cubes or the view changed and always shows
    the newest picture finished. One is drawn at a time; asked again before
    it is done, only the newest request is drawn next. The cubes go over in
    shared memory, and only when they changed; the picture comes back the
    same way. A picture that takes over STUCK_SECONDS gets the process
    started again, and what it was doing written to `stall_log`.
    """

    def __init__(self, stall_log=None):
        self.stall_log = str(stall_log) if stall_log else ""
        # (ms drawing it, ms from asked to ready) per picture, for --profile:
        # the second is what a drag waits for, queueing behind the picture
        # already being drawn included.
        self.timings = collections.deque(maxlen=500)
        self.trouble = collections.deque()     # what went wrong, for the window to say
        self._asked = None             # what the newest request was for
        self._waiting = None           # the newest request, not sent yet
        self._busy = None              # (view, size, asked, sent) of the one being drawn
        self._done = None              # (view it was drawn from, picture)
        self._cubes = None             # shared memory with the cubes the process has...
        self._cubes_version = None     # ...and which cubes they are
        self._picture = None           # shared memory the pictures come back in
        self.restarts = 0
        self._start()

    def _start(self):
        context = multiprocessing.get_context("spawn")
        self._connection, child = context.Pipe()
        self._process = context.Process(target=_paint, args=(child, self.stall_log),
                                        daemon=True, name="delta-painter")

        # Its NumPy on one thread: the cubes times the camera's rotation is
        # a few milliseconds, and twenty idle OpenBLAS workers per process
        # are what made RTAB-Map spin. (Set while it starts, which is when a
        # spawned process takes its environment; the window's own NumPy is
        # loaded already and keeps what it has.)
        saved = {name: os.environ.get(name) for name in ONE_THREAD}
        os.environ.update(ONE_THREAD)

        try:
            self._process.start()
        finally:
            for name, value in saved.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value

        child.close()
        self._ready = False
        self._busy = None
        self._cubes_version = None     # a new process has none

    def ask(self, view, centres, colours, size, voxel=0.05, version=None):
        key = (version, tuple(size), view.yaw, view.pitch, view.distance, tuple(view.target.tolist()))

        if key == self._asked:
            return

        self._asked = key
        self._waiting = (view.snapshot(), centres, colours, tuple(size), voxel, version, time.perf_counter())
        self._pump()

    def latest(self):
        """(the view it was drawn from, the picture), or None before the
        first is done."""
        self._pump()
        return self._done

    def close(self):
        try:
            self._connection.send(None)
            self._process.join(timeout=2)
        except (OSError, EOFError, ValueError):
            pass

        if self._process.is_alive():
            self._process.kill()

        for memory in (self._cubes, self._picture):
            if memory is not None:
                memory.close()
                memory.unlink()

    # -----------------------------------------------------------------

    def _pump(self):
        """Collect a finished picture, and send the newest request if the
        process is free. Never waits."""
        if self.restarts > MAX_RESTARTS:
            return

        try:
            while self._connection.poll():
                message = self._connection.recv()

                if message == "ready":
                    self._ready = True
                elif self._busy is not None:
                    view, (width, height), asked, _ = self._busy
                    picture = np.ndarray((height, width, 3), np.uint8, self._picture.buf).copy()
                    self._done, self._busy = (view, picture), None
                    self.timings.append((message, 1000.0 * (time.perf_counter() - asked)))
        except (EOFError, OSError) as error:
            self._restart(f"the 3D panel's painter stopped ({error!r}); started it again")
            return

        if self._busy is not None and time.perf_counter() - self._busy[3] > STUCK_SECONDS:
            self._restart(f"the 3D panel took over {STUCK_SECONDS:.0f} s on one picture; "
                          f"started its painter again (what it was doing: {self.stall_log or 'stderr'})")
            return

        if self._ready and self._busy is None and self._waiting is not None:
            self._send(*self._waiting)
            self._waiting = None

    def _send(self, view, centres, colours, size, voxel, version, asked):
        width, height = size
        cubes = None

        # The cubes only when they are not the ones it has: 15 bytes a cube,
        # copied in a few milliseconds, every few seconds at most.
        if version is None or version != self._cubes_version:
            count = len(centres)
            self._cubes = _big_enough(self._cubes, max(1, count) * 15)
            np.ndarray((count, 3), np.float32, self._cubes.buf)[:] = centres
            np.ndarray((count, 3), np.uint8, self._cubes.buf, 12 * count)[:] = colours
            cubes = (self._cubes.name, count)
            self._cubes_version = version

        self._picture = _big_enough(self._picture, width * height * 3)
        self._connection.send((view.yaw, view.pitch, view.distance, view.target.tolist(),
                               (width, height), voxel, cubes, self._picture.name))
        self._busy = (view, (width, height), asked, time.perf_counter())

    def _restart(self, why):
        self.restarts += 1

        # One that cannot even start (a broken install) would be started
        # sixty times a second: after a few, the panel just stays as it is.
        if self.restarts > MAX_RESTARTS:
            why = f"{why.split(';')[0]}; given up after {MAX_RESTARTS} restarts, the 3D panel stays as it is"

        self.trouble.append(why)
        print(f"[3D panel] {why}", flush=True)

        if self.stall_log:
            with open(self.stall_log, "a") as log:
                log.write(f"--- {time.strftime('%Y-%m-%d %H:%M:%S')} {why}\n\n")

        if self._process.is_alive():
            self._process.kill()

        self._process.join(timeout=2)
        self._connection.close()
        self._asked = None             # the next ask is sent again, whatever it is

        if self.restarts <= MAX_RESTARTS:
            self._start()


ONE_THREAD = {name: "1" for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}


def _big_enough(memory, size):
    """`memory` if it holds `size` bytes, or else new shared memory half as
    big again (the old one is let go: the process lets go of its own view
    of it when it is told the new one's name)."""
    if memory is not None and memory.size >= size:
        return memory

    if memory is not None:
        memory.close()
        memory.unlink()

    return shared_memory.SharedMemory(create=True, size=int(size * 1.5) + 4096)


def _paint(connection, stall_log):
    """The painter process: a view and the cubes in, the picture out."""
    stalls = open(stall_log, "a") if stall_log else sys.stderr
    view = OrbitView()
    attached = {}                      # "cubes" / "picture" -> its shared memory
    centres = colours = None
    connection.send("ready")

    def attach(role, name):
        memory = attached.get(role)

        if memory is None or memory.name != name:
            attached[role] = shared_memory.SharedMemory(name=name)

            if memory is not None:
                memory.close()

        return attached[role]

    while True:
        try:
            message = connection.recv()
        except (EOFError, OSError):
            break

        if message is None:
            break

        yaw, pitch, distance, target, (width, height), voxel, cubes, picture = message

        if cubes is not None:
            name, count = cubes
            # The old cubes' arrays first: shared memory with a view on it
            # cannot close.
            centres = colours = None
            memory = attach("cubes", name)
            centres = np.ndarray((count, 3), np.float32, memory.buf)
            colours = np.ndarray((count, 3), np.uint8, memory.buf, 12 * count)

        view.yaw, view.pitch, view.distance = yaw, pitch, distance
        view.target = np.asarray(target, np.float32)

        # Stuck for longer than the window will wait: where, to the log,
        # before the window stops this process.
        faulthandler.dump_traceback_later(STUCK_SECONDS * 0.8, file=stalls)
        started = time.perf_counter()
        image = view._draw_cubes(centres, colours, (width, height), voxel)
        drawing = 1000.0 * (time.perf_counter() - started)
        faulthandler.cancel_dump_traceback_later()

        np.ndarray((height, width, 3), np.uint8, attach("picture", picture).buf)[:] = image
        connection.send(drawing)
